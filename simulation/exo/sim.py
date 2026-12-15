"""Software-in-the-loop simulation: runs the controller without the Arduino, the motor or a foot.

The real exo_control.run(), ExoController, StepTracker, ExoHardware and CyberGear code is used as it is. Only the
far end of the USB cable is replaced by a SimBridge:

    exo_control.run() -> ExoHardware -> CyberGear -> SimBridge
                                                      - potentiometer: foot angle as 12-bit counts, 100 Hz
                                                      - motor: decodes the CAN frames and answers with feedback frames
                                                      - Due watchdog (300 ms)
                                                      - foot and brace, integrated with RK4 at 1 kHz

Time is virtual (SimClock replaces time.perf_counter and time.sleep), so a 60 s run takes a few seconds.

Plant, the same equation as exo/model.py:
    Jt*th'' + b*th' + k*th = tau_spring(th) + F*c(th) + tau_wearer + tau_ext - friction
The plant can differ from the design model in pid_gains.mat (SimOptions.*_scale) to test robustness.

Wearer: the tracker needs someone walking, otherwise it never finds a step. The wearer is a torque that makes the
foot follow the gait curve at a set cadence. Once the motor engages, it fades out over `handover` seconds to
`wearer_final` (0 means the exo does all the work). This is an assumption about the person, not a measurement.
"""
import contextlib
import copy
import io
import math
import struct
import time
from collections import deque
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from . import cybergear as cg
from .gait import gait_angle
from .model import ExoModel, _rotate

H = 0.001                     # [s] internal integration step (1 kHz)


# --- clock
class SimClock:
    """Virtual time. Every perf_counter() call costs `tick` seconds so busy-wait loops (exo.timing.wait_until) end."""

    def __init__(self, tick=10e-6):
        self.t = 0.0
        self.tick = tick

    def perf_counter(self):
        self.t += self.tick
        return self.t

    def sleep(self, s):
        self.t += max(0.0, s)

    @contextlib.contextmanager
    def installed(self):
        old = time.perf_counter, time.sleep
        time.perf_counter, time.sleep = self.perf_counter, self.sleep
        try:
            yield self
        finally:
            time.perf_counter, time.sleep = old


# --- options
@dataclass
class SimOptions:
    seed: int = 1
    # the real plant, as factors on the design model in pid_gains.mat (1.0 = the same)
    J_scale: float = 1.0           # foot inertia
    b_scale: float = 1.0           # damping (b = 1.05, measured)
    k_scale: float = 1.0           # passive ankle stiffness
    ks_scale: float = 1.0          # brace spring constant
    L0_shift_mm: float = 0.0       # error in the spring free length (= preload error)
    J_motor: float | None = None   # motor + pulley inertia [kg m^2], None = as in the design (0, not measured)
    friction: float = 0.0          # Coulomb friction in joint + cable [Nm]
    # actuator: command -> force
    delay: float | None = None     # [s] None = cfg.act.delay (what the PID was designed for)
    delay_jitter: float = 0.0      # [s] uniform +-jitter on the delay (USB / CAN latency)
    torque_lag: float = 0.0        # [s] first-order lag of the motor's current loop
    link_delay: float = 0.002      # [s] feedback frame travel time (USB + CAN)
    torque_noise: float = 0.01     # [Nm] noise on the torque the motor reports
    # sensor
    enc_noise_deg: float = 0.06    # [deg] pot noise, RMS
    enc_latency: float = 0.002     # [s] Due -> PC
    enc_period: float = 0.01       # [s] 100 Hz stream, each value = mean of the readings since the last one
    # wearer
    cadence: tuple = ((0.0, 1.1),)  # (time [s], gait period [s]) breakpoints, linear in between
    wearer_final: float = 0.0      # 0 = wearer relaxes completely once the motor runs; 1 = keeps walking fully
    handover: float | None = None  # [s] fade time; None = cfg.sess.ramp_time
    wearer_idle: float = 1.0       # wearer's share BEFORE the motor starts (hold-angle tests set 0: nobody walks)
    wearer_phase0: float = 0.25
    start: str = "wearer"          # "wearer": foot starts inside the gait; "rest": foot starts at its passive rest angle
    # disturbances: external torque on the foot, ((t_on, t_off, Nm), ...), + = toes up
    disturbances: tuple = ()
    # faults to inject (see FAULTS_DOC), times in program time [s] (t = 0 when the control loop starts)
    faults: dict = field(default_factory=dict)


FAULTS_DOC = {
    "enc_dropout":  "t [s]            no more potentiometer values from t on (wire cut)",
    "enc_stuck":    "(t, count)       the potentiometer value freezes at count",
    "enc_end":      "t [s]            potentiometer reads 2 counts (wiper wire loose / end stop)",
    "enc_offset":   "(t, deg)         the pot slips on its shaft: angle jumps by deg",
    "motor_fault":  "(t, bit)         CyberGear reports fault bit (0 undervoltage, 1 overcurrent, 2 overtemp ...)",
    "motor_silent": "t [s]            CAN dead: motor stops answering (it keeps its last torque)",
    "motor_temp":   "(t, degC)        reported motor temperature jumps",
    "stall":        "(t, duration)    the Python program hangs for `duration` seconds (Linux scheduler, Ctrl+Z ...)",
    "usb_loss":     "t [s]            the USB cable is pulled: no encoder, no replies, commands never arrive",
}


# --- the world
class SimBridge:
    """Drop-in for exo.due_bridge.DueBridge: the same methods ExoHardware / CyberGear use, but simulated."""

    def __init__(self, cfg, G, M, cal, opts, clock):
        self.cfg, self.G, self.M, self.cal, self.o, self.clock = cfg, G, M, cal, opts, clock
        self.rng = np.random.default_rng(opts.seed)
        self.firmware = "ExoBridge v4 SIMULATED"
        self.errors = []
        self.events = []                                   # (t, text) for the analysis
        self.raw = math.nan
        self._raw_new = False
        self._frames = []
        self.enc_q, self.rx_q, self.cmd_q = deque(), deque(), deque()

        # design model (what the controller and the wearer assume) and true model (what the foot really does)
        self.design = ExoModel(G.params, cfg.act.r_pulley)
        p = copy.copy(G.params)
        p.J, p.b, p.k, p.ks = p.J*opts.J_scale, p.b*opts.b_scale, p.k*opts.k_scale, p.ks*opts.ks_scale
        p.L0 = p.L0 + opts.L0_shift_mm
        if opts.J_motor is not None:
            p.J_motor = opts.J_motor
        self.true = ExoModel(p, cfg.act.r_pulley)

        self.delay = cfg.act.delay if opts.delay is None else opts.delay
        self.handover = cfg.sess.ramp_time if opts.handover is None else opts.handover
        self.t = 0.0                                       # simulated time of the plant state (bridge clock)
        self.F = 0.0                                       # wire force on the foot [N]
        self.tau_act = 0.0                                 # motor torque that actually acts [Nm]
        self.tau_cmd = 0.0
        self.enabled = False
        self.mode = 0
        self.fault_bits = 0
        self.temp = 30.0
        self.run_mode = 0
        self.wd_armed, self.wd_s, self.last_rx = False, 0.0, 0.0
        self.t_engaged = None
        self.t_origin = 0.0                                # clock time at which exo_control starts its loop (t = 0 in L)
        self._origin_set = False
        self.angle_zero = 0.0
        self._cable0 = self._cable(0.0)
        self._stalled = False
        self._usb_lost = False

        # wearer and foot start
        self.w_phase = opts.wearer_phase0
        if opts.start == "wearer":
            th, w, _ = gait_angle(self.w_phase, self._period(0.0), M, 1.0, 0.0)
            self.th, self.w = math.radians(th), math.radians(w)
        else:
            self.th, self.w = self.rest_angle(), 0.0

        self.enc_sum, self.enc_n, self.next_enc = 0.0, 0, opts.enc_period
        self.log = {k: [] for k in ("t", "th", "w", "F", "tau_w", "tau_ext", "share", "w_phase", "tau_act")}

    # --- plant
    def rest_angle(self):
        """Passive rest angle of the true foot (no wire force, no wearer): k*th = tau_spring(th)."""
        m = self.true
        lo, hi = math.radians(-30), math.radians(30)

        def f(th):
            return m.k*th - m.spring_torque(th)
        for _ in range(60):
            mid = 0.5*(lo + hi)
            lo, hi = (mid, hi) if f(lo)*f(mid) > 0 else (lo, mid)
        return 0.5*(lo + hi)

    def tp(self, t):
        """Bridge clock -> program time (t = 0 when the control loop starts, like L['t'])."""
        return t - self.t_origin

    def _period(self, t):
        t = self.tp(t)
        pts = self.o.cadence
        if t <= pts[0][0]:
            return pts[0][1]
        for (t0, p0), (t1, p1) in zip(pts, pts[1:]):
            if t <= t1:
                return p0 + (p1 - p0)*(t - t0)/(t1 - t0)
        return pts[-1][1]

    def _wearer_torque(self, t, share):
        if share <= 0:
            return 0.0
        d = self.design
        th, w, a = (math.radians(x) for x in gait_angle(self.w_phase, self._period(t), self.M, 1.0, 0.0))
        return share*(d.Jt*a + d.b*w + d.k*th - d.spring_torque(th))

    def _acc(self, th, w, F, tau_x):
        m = self.true
        fr = self.o.friction*math.tanh(w/0.05)
        return (m.spring_torque(th) + F*m.moment_arm(th) + tau_x - m.b*w - m.k*th - fr)/m.Jt

    def _rk4(self, F, tau_x):
        th, w, h = self.th, self.w, H
        k1t, k1w = w, self._acc(th, w, F, tau_x)
        k2t, k2w = w + 0.5*h*k1w, self._acc(th + 0.5*h*k1t, w + 0.5*h*k1w, F, tau_x)
        k3t, k3w = w + 0.5*h*k2w, self._acc(th + 0.5*h*k2t, w + 0.5*h*k2w, F, tau_x)
        k4t, k4w = w + h*k3w, self._acc(th + h*k3t, w + h*k3w, F, tau_x)
        self.th = th + h/6*(k1t + 2*k2t + 2*k3t + k4t)
        self.w = w + h/6*(k1w + 2*k2w + 2*k3w + k4w)

    def _cable(self, th):
        C = _rotate(th, self.true.CL)
        return math.hypot(self.true.D[0] - C[0], self.true.D[1] - C[1])

    def _share(self, t):
        if self.t_engaged is None:
            return self.o.wearer_idle
        f = min(1.0, (t - self.t_engaged)/max(self.handover, 1e-9))
        return self.o.wearer_idle + (self.o.wearer_final - self.o.wearer_idle)*f

    # --- time stepping
    def _advance(self):
        now = self.clock.t
        while self.t + H <= now + 1e-12:
            self._step()

    def _step(self):
        o, c = self.o, self.cfg
        t0 = self.t
        while self.cmd_q and self.cmd_q[0][0] <= t0:
            self.tau_cmd = self.cmd_q.popleft()[1]
        if o.torque_lag > 0:
            self.tau_act += (self.tau_cmd - self.tau_act)*H/o.torque_lag
        else:
            self.tau_act = self.tau_cmd
        # The Due watchdog lives on the Due, so it also fires when the USB cable is gone.
        if self.wd_armed and t0 - self.last_rx > self.wd_s:
            self._motor_stop()
            self.wd_armed = False
            self.errors.append("watchdog: no command from PC, motor STOPPED")
            self.events.append((t0, "Due watchdog fired: motor stopped"))
            self._reply(t0)
        if not self.enabled:
            self.tau_act = 0.0
        # engaged = the motor pulls harder than the constant pretension it holds while it watches the first steps
        tau_pre = getattr(self.cfg.act, "pretension", 0.0)*self.cfg.act.r_pulley/self.cfg.act.gear
        if self.t_engaged is None and abs(self.tau_act) > tau_pre + 1e-3:
            self.t_engaged = t0

        F = max(0.0, c.cg.dir*self.tau_act*c.act.gear/c.act.r_pulley)       # a wire can only pull
        share = self._share(t0)
        tau_w = self._wearer_torque(t0, share)
        tau_x = sum(nm for a, b, nm in o.disturbances if a <= self.tp(t0) < b)
        self.F = F
        self._rk4(F, tau_w + tau_x)
        self.w_phase += H/self._period(t0)
        self.t = t1 = t0 + H

        lg = self.log
        lg["t"].append(t1)
        lg["th"].append(self.th)
        lg["w"].append(self.w)
        lg["F"].append(F)
        lg["tau_w"].append(tau_w)
        lg["tau_ext"].append(tau_x)
        lg["share"].append(share)
        lg["w_phase"].append(self.w_phase % 1.0)
        lg["tau_act"].append(self.tau_act)

        self.enc_sum += self.th
        self.enc_n += 1
        if t1 + 1e-12 >= self.next_enc:
            self._emit_encoder(t1)
            self.next_enc += o.enc_period

    def _emit_encoder(self, t_bridge):
        o, cal, f = self.o, self.cal, self.o.faults
        t = self.tp(t_bridge)
        deg = math.degrees(self.enc_sum/max(self.enc_n, 1))
        self.enc_sum, self.enc_n = 0.0, 0
        if "enc_offset" in f and t >= f["enc_offset"][0]:
            deg += f["enc_offset"][1]
        deg += self.rng.normal(0.0, o.enc_noise_deg)
        count = cal.zero_count + deg/(cal.sign*cal.deg_per_count)
        count = int(min(max(round(count), 0), self.cfg.enc.max - 1))
        if "enc_stuck" in f and t >= f["enc_stuck"][0]:
            count = int(f["enc_stuck"][1])
        if "enc_end" in f and t >= f["enc_end"]:
            count = 2
        if ("enc_dropout" in f and t >= f["enc_dropout"]) or self._usb_lost:
            return
        self.enc_q.append((t_bridge + o.enc_latency, count))

    # --- fake CyberGear
    def _motor_stop(self):
        self.enabled, self.mode, self.tau_act, self.tau_cmd = False, 0, 0.0, 0.0
        self.cmd_q.clear()

    def _feedback(self, t_vis):
        """A real type-2 feedback frame, built the way the motor does it."""
        o, f, c = self.o, self.o.faults, self.cfg
        tpr = self.tp(self.t)
        if ("motor_silent" in f and tpr >= f["motor_silent"]) or self._usb_lost:
            return
        faults = self.fault_bits
        if "motor_fault" in f and tpr >= f["motor_fault"][0]:
            faults |= 1 << int(f["motor_fault"][1])
        temp = f["motor_temp"][1] if "motor_temp" in f and tpr >= f["motor_temp"][0] else self.temp
        d = c.cg.dir
        angle = d*(self._cable0 - self._cable(self.th))/c.act.r_pulley - self.angle_zero
        speed = d*self.true.moment_arm(self.th)*self.w/c.act.r_pulley
        torque = self.tau_act + self.rng.normal(0.0, o.torque_noise)
        area2 = (self.mode << 14) | (faults << 8) | c.motor.id
        fid = cg.frame_id(2, area2, c.cg.host_id)
        data = struct.pack(">4H", cg.to_uint(angle, cg.P_MIN, cg.P_MAX), cg.to_uint(speed, cg.V_MIN, cg.V_MAX),
                           cg.to_uint(torque, cg.T_MIN, cg.T_MAX), int(round(temp*10)))
        self.rx_q.append((t_vis + o.link_delay, fid, data))

    def _reply(self, t_vis):
        self._feedback(t_vis)

    def _handle_frame(self, fid, data):
        c, o = self.cfg, self.o
        kind, area2, target = cg.split_id(fid)
        if target != c.motor.id:
            return
        t = self.clock.t
        if kind == 3:                                         # enable
            self.enabled, self.mode = True, 2
            self._reply(t)
        elif kind == 4:                                       # stop (+ clear faults)
            self._motor_stop()
            if data[0]:
                self.fault_bits = 0
            self._reply(t)
        elif kind == 6:                                       # set zero
            self.angle_zero = c.cg.dir*(self._cable0 - self._cable(self.th))/c.act.r_pulley
        elif kind == 18:                                      # write parameter
            if struct.unpack("<H", bytes(data[0:2]))[0] == cg.PARAM.run_mode:
                self.run_mode = data[4]
        elif kind == 17:                                      # read parameter -> type-17 reply
            index = struct.unpack("<H", bytes(data[0:2]))[0]
            value = {cg.PARAM.cur_kp: 0.025, cg.PARAM.VBUS: 24.0}.get(index, 0.0)
            reply = struct.pack("<H", index) + bytes(2) + struct.pack("<f", value)
            self.rx_q.append((t + o.link_delay, cg.frame_id(17, c.motor.id, c.cg.host_id), reply))
        elif kind == 1:                                       # MIT operation control: torque in id bits 23..8
            if self.enabled:
                tau = cg.from_uint(area2, cg.T_MIN, cg.T_MAX)
                dly = self.delay + (self.rng.uniform(-1, 1)*o.delay_jitter if o.delay_jitter else 0.0)
                self.cmd_q.append((t + max(dly, 0.0), tau))
                self._reply(t)

    # --- the DueBridge interface
    @property
    def version(self):
        return 4

    def poll(self):
        f = self.o.faults
        if "stall" in f and not self._stalled and self.tp(self.clock.t) >= f["stall"][0]:
            self._stalled = True
            self.events.append((self.clock.t, f"program stalled for {f['stall'][1]:.2f} s"))
            self.clock.t += f["stall"][1]
        if "usb_loss" in f and not self._usb_lost and self.tp(self.clock.t) >= f["usb_loss"]:
            self._usb_lost = True
            self.events.append((self.clock.t, "USB cable pulled"))
        self._advance()
        now = self.clock.t
        while self.enc_q and self.enc_q[0][0] <= now:
            self.raw, self._raw_new = float(self.enc_q.popleft()[1]), True
        while self.rx_q and self.rx_q[0][0] <= now:
            _, fid, data = self.rx_q.popleft()
            self._frames.append((fid, data))

    def take_encoder(self):
        raw, ok = self.raw, self._raw_new
        self._raw_new = False
        return raw, ok

    def take_frames(self):
        frames, self._frames = self._frames, []
        return frames

    def send(self, fid, data):
        self._advance()
        if self._usb_lost:
            return                                          # the command never reaches the Due
        self.last_rx = self.clock.t
        self._handle_frame(fid, bytes(data)[:8].ljust(8, b"\0"))

    def arm_watchdog(self, motor_id, host_id, ms):
        self._advance()
        if self._usb_lost:
            return
        self.wd_armed, self.wd_s, self.last_rx = ms > 0, ms/1000.0, self.clock.t
        if ms > 0 and not self._origin_set:                # first call of the first set_force() = sample k = 0
            self.t_origin, self._origin_set = self.clock.t, True

    def close(self):
        pass

    # --- ground truth for the analysis
    def truth(self):
        """1 kHz ground truth; "t" is program time, the same axis as L['t']."""
        out = {k: np.array(v) for k, v in self.log.items()}
        out["t"] = out["t"] - self.t_origin
        return out


# --- run one test
def default_cal(cfg):
    """Potentiometer calibration used by the simulation: data/encoder_cal.mat if it exists, else the datasheet scale."""
    from .files import load_encoder_cal
    try:
        cal = load_encoder_cal(required=False)
    except Exception:
        cal = None
    if cal is None:
        cal = SimpleNamespace(zero_count=cfg.enc.max/2, sign=1.0, rest_angle=0.0,
                              deg_per_count=cfg.enc.pot_deg/cfg.enc.max, scale_measured=False)
    return cal


class _FixedTracker:
    """For hold-angle tests: pretends the rhythm is known (the gait curve is replaced by a constant, see run_sim)."""
    ready, phase, period, steps = True, 0.0, 1.0, 0

    def __init__(self):
        self.step_times = []

    def update(self, t, theta):
        return False


def run_sim(cfg=None, opts=None, G=None, M=None, setpoint=None, quiet=True, patch=None):
    """Runs the real exo_control.run() loop against the simulated hardware.

    setpoint: None = normal walking mode (step tracker + gait curve).
              [(t, deg), ...] = hold-angle test: constant reference that steps at the given times
              (the control law is the real one, only the reference comes from the list).
    patch:    optional function(ctl) called once before the run, to try a change of the controller
              (used by sim_report.py for "what if" experiments; the real code is not changed).
    Returns a SimRun with .L (the same log as a real run), .truth (1 kHz ground truth) and more."""
    import exo_control
    from . import controller as controller_mod
    from .controller import ExoController
    from .files import load_gains, load_gait_model
    from .hardware import ExoHardware
    from .runlog import RunLog
    from exo_config import exo_config

    cfg = cfg or exo_config()
    G = G or load_gains()
    M = M or load_gait_model()
    opts = opts or SimOptions()
    cal = default_cal(cfg)

    ctl = ExoController(cfg, G, M)
    log = RunLog(cfg, ctl)
    clock = SimClock()
    extra = {"t": [], "u_raw": [], "int_err": []}
    detect = []
    orig_update = ctl.update
    cur_t = [0.0]

    def update(t, theta):
        cur_t[0] = t
        u = orig_update(t, theta)
        extra["t"].append(t)
        extra["u_raw"].append(u)
        extra["int_err"].append(ctl.int_err)
        if ctl.new_step:
            detect.append(t)
        return u

    ctl.update = update
    if patch is not None:
        patch(ctl)
    orig_gait = controller_mod.gait_angle
    if setpoint is not None:
        pts = sorted(setpoint)
        ctl.tracker = _FixedTracker()

        def sp_value(t):
            v = pts[0][1]
            for ts, d in pts:
                if t >= ts:
                    v = d
            return v

        controller_mod.gait_angle = lambda phase, period, M_, assist=1.0, offset=0.0: (sp_value(cur_t[0]), 0.0, 0.0)

    out = contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext()
    try:
        with clock.installed(), out:
            bridge = SimBridge(cfg, G, M, cal, opts, clock)
            hw = ExoHardware(cfg, G, cal, bridge=bridge)
            log.hw = hw
            try:
                exo_control.run(cfg, hw, ctl, log)
            finally:
                hw.close()
            t_end_prog = clock.t - bridge.t_origin
            clock.t += 0.5            # let the world run on for 0.5 s: shows what the motor does after a stop
            bridge.poll()
    finally:
        controller_mod.gait_angle = orig_gait
        ctl.update = orig_update

    n = log.n
    L = {k: v[:n].copy() for k, v in log.L.items()}
    bridge.events = [(t - bridge.t_origin, txt) for t, txt in bridge.events]
    return SimRun(cfg=cfg, G=G, M=M, opts=opts, ctl=ctl, hw=hw, bridge=bridge, L=L, n=n,
                  steps=np.array(ctl.tracker.step_times, dtype=float), detect=np.array(detect),
                  extra={k: np.array(v) for k, v in extra.items()}, truth=bridge.truth(),
                  stop_msg=log.stop_msg, done=log.done, t_prog_end=t_end_prog, setpoint=setpoint)


@dataclass
class SimRun:
    cfg: object
    G: object
    M: object
    opts: SimOptions
    ctl: object
    hw: object
    bridge: object
    L: dict
    n: int
    steps: np.ndarray
    detect: np.ndarray
    extra: dict
    truth: dict
    stop_msg: str
    done: bool
    t_prog_end: float
    setpoint: object = None
