import math

from . import ExoError
from .gait import gait_angle, peak_phase
from .model import ExoModel
from .step_tracker import StepTracker

FF_RAMP = 4.0       # [% of the step] the feedforward fades in and out over this


class ExoController:
    """tracking:  F = gain*(F_ff + Kp*e + Ki*int(e))
    pushoff:   F = gain*force pulse at push-off"""

    def __init__(self, cfg, G, M):
        if cfg.mode not in ("tracking", "pushoff"):
            raise ExoError(f"Unknown mode '{cfg.mode}' in exo_config.py")
        self.cfg, self.M = cfg, M
        self.mode = cfg.mode
        self.model = ExoModel(G.params, cfg.act.r_pulley)
        self.Kp, self.Ki = G.Kp, G.Ki
        self.lead = cfg.act.delay + cfg.Ts/2
        self.tracker = StepTracker(cfg.sync, cfg.Ts, peak_phase(M))
        self.gain = 0.0
        self.ref = math.nan
        self.u_ff = 0.0
        self.int_err = 0.0
        self.new_step = False
        self._e = 0.0

    def update(self, t, theta):
        """Ankle angle [deg] -> wire force [N]"""
        c, S, st = self.cfg, self.cfg.sess, self.tracker
        self.new_step = st.update(t, theta)
        if self.new_step:
            self.int_err = 0.0
        if st.ready:
            self.gain = min(1.0, self.gain + c.Ts/S.ramp_time)
            T = st.t_eff
            ahead = st.phase + self.lead/T
            self.ref = gait_angle(st.phase, T, self.M, S.assist, S.offset)[0]
            ref_a, dref, ddref = gait_angle(ahead, T, self.M, S.assist, S.offset)
        else:
            self.gain = max(0.0, self.gain - c.Ts/0.3)
            self.ref, ref_a, dref, ddref = theta, theta, 0.0, 0.0
            self.int_err = 0.0
        self._e = math.radians(self.ref - theta)

        if self.mode == "pushoff":
            self.u_ff = pushoff_force(ahead, c.pushoff) if st.ready else 0.0
            return self.gain*self.u_ff

        self.u_ff = self.model.inverse_dynamics(math.radians(ref_a), math.radians(dref), math.radians(ddref))
        if st.ready:
            self.u_ff *= ff_weight(ahead, c.ff_off)
        return self.gain*(self.u_ff + self.Kp*self._e + self.Ki*self.int_err)

    def applied(self, u, u_sat):
        # anti-windup: only integrate when the force was not clamped
        if u == u_sat and self.gain > 0 and self.mode == "tracking":
            self.int_err += self._e*self.cfg.Ts


def pushoff_force(phase, p):
    """Half-cosine pulse: 0 before p.start, p.peak_force at p.peak, 0 again at p.end."""
    x = 100*(phase % 1)
    if p.start < x < p.peak:
        s = (x - p.start)/(p.peak - p.start)
    elif p.peak <= x < p.end:
        s = (p.end - x)/(p.end - p.peak)
    else:
        return 0.0
    return p.peak_force*0.5*(1 - math.cos(math.pi*s))


def ff_weight(phase, off):
    """0 between off[0] and off[1] (% of the step, may go past 100), else 1, with smooth edges."""
    x = 100*(phase % 1)

    def rise(d):
        s = min(max(d/FF_RAMP + 0.5, 0.0), 1.0)
        return 0.5*(1 - math.cos(math.pi*s))

    def inside(v):
        return rise(v - off[0])*rise(off[1] - v)
    return 1.0 - max(inside(x - 100), inside(x), inside(x + 100))


def force_limits(cfg, G):
    return max(G.Fmin_abs, cfg.act.pretension), min(G.Fmax_abs, cfg.act.max_torque/cfg.act.r_pulley)


def clamp(x, lo, hi):
    return lo if x != x else min(max(x, lo), hi)    # NaN -> lo
