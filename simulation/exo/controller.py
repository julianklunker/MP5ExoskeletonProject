"""The control law:
    F = gain * (F_feedforward + Kp*e + Ki*int(e) - Kd*dtheta_filtered)
Every sample:  u = ctl.update(t, theta_deg);  u_sat = hw.set_force(u);  ctl.applied(u, u_sat)
"""
import math

from . import ExoError
from .files import REDESIGN
from .gait import gait_angle
from .model import ExoModel
from .step_tracker import StepTracker


class ExoController:
    def __init__(self, cfg, G, M):
        check_design(cfg, G)
        self.cfg, self.M = cfg, M
        self.model = ExoModel(G.params, cfg.act.r_pulley)
        self.Kp, self.Kd = G.Kp, G.Kd
        self.Ki = G.Ki*cfg.pid.ki_scale
        self.Tf = max(G.Tf, 2*cfg.Ts)
        self.lead = cfg.act.delay + cfg.Ts/2
        self.tracker = StepTracker(cfg.sync, M, cfg.Ts)
        self.gain = 0.0
        self.ref = math.nan
        self.u_ff = 0.0
        self.int_err = 0.0
        self.new_step = False
        self._d_filt = 0.0
        self._theta_prev = math.nan
        self._e_r = 0.0
        F0 = self.model.inverse_dynamics(G.th0, 0.0, 0.0)
        if abs(F0 - G.F0) > 1e-6*max(1.0, abs(G.F0)):
            raise ExoError(f"The Python model gives F0 = {F0:.6g} N but pid_gains.mat says {G.F0:.6g} N. "
                           "Model and design file do not match: do not run.")

    def update(self, t, theta):
        c, S, st = self.cfg, self.cfg.sess, self.tracker
        if math.isnan(self._theta_prev):
            self._theta_prev = theta

        self.new_step = st.update(t, theta)
        if self.new_step:
            self.int_err = 0.0
        if st.ready:
            self.gain = min(1.0, self.gain + c.Ts/S.ramp_time)
            self.ref = gait_angle(st.phase, st.period, self.M, S.assist, S.offset)[0]
            ref_a, dref, ddref = gait_angle(st.phase + self.lead/st.period, st.period, self.M, S.assist, S.offset)
        else:
            self.gain = max(0.0, self.gain - c.Ts/0.3)
            self.ref, ref_a, dref, ddref = theta, theta, 0.0, 0.0
            self.int_err = 0.0

        self._e_r = math.radians(self.ref - theta)
        a = c.Ts/(self.Tf + c.Ts)
        self._d_filt = (1 - a)*self._d_filt + a*math.radians(theta - self._theta_prev)/c.Ts
        self._theta_prev = theta
        self.u_ff = self.model.inverse_dynamics(math.radians(ref_a), math.radians(dref), math.radians(ddref))
        return self.gain*(self.u_ff + self.Kp*self._e_r + self.Ki*self.int_err - self.Kd*self._d_filt)

    def applied(self, u, u_sat):
        """Anti-windup: only integrate while the force is not clamped."""
        if u == u_sat and self.gain > 0:
            self.int_err = self.int_err + self._e_r*self.cfg.Ts


def force_limits(cfg, G):
    """Wire force range [N]: the cable can only pull, and the motor torque is capped."""
    return (max(G.Fmin_abs, getattr(cfg.act, "pretension", 0.0)),
            min(G.Fmax_abs, cfg.act.max_torque*cfg.act.gear/cfg.act.r_pulley))


def clamp(x, lo, hi):
    """min(max(x, lo), hi) the MATLAB way: NaN -> lo (here: a slack wire)."""
    return lo if x != x else min(max(x, lo), hi)


def check_design(cfg, G):
    """The gains only fit the pulley, loop time and delay they were designed with."""
    if G.r_pulley != cfg.act.r_pulley:
        raise ExoError(f"r_pulley is {cfg.act.r_pulley} m in exo_config.py but {G.r_pulley} m in pid_gains.mat: "
                       f"{REDESIGN}.")
    Td = cfg.act.delay + cfg.Ts/2
    if abs(G.Td - Td) > 1e-9:
        raise ExoError(f"Ts and act.delay give a {1e3*Td:.1f} ms delay, the PID was designed for {1e3*G.Td:.1f} ms: "
                       f"{REDESIGN}.")
