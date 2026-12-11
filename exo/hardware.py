import math
import sys
import time

from . import ExoError
from .controller import clamp, force_limits
from .cybergear import CUR_KP, CyberGear
from .due_bridge import DueBridge, find_port

END_MARGIN = 20     # [counts] this close to 0 or 4095: pot at its end stop or a loose wire


class ExoHardware:
    """Potentiometer in, wire force out:  PC -USB-> Due -CAN-> CyberGear"""

    def __init__(self, cfg, G, cal):
        self.cfg, self.G, self.cal = cfg, G, cal
        self.raw = math.nan
        self.angle = math.nan
        self.at_end = False
        self.running = False
        self.t_run = math.nan
        self.motor = None
        self.bridge = DueBridge.open(find_port(cfg.enc.port), cfg.enc.baud, cfg.enc.max)
        try:
            self._connect_motor()
        except BaseException:
            self.close()
            raise

    def read_angle(self):
        self.motor.update()
        raw, ok = self.bridge.take_encoder()
        if ok:
            self.raw = raw
            self.at_end = pot_at_end(raw, self.cfg.enc.max)
            self.angle = counts_to_deg(raw, self.cal)
        return self.angle, ok

    def set_force(self, F):
        """Sends the wire force [N] as motor torque and returns the force that was sent."""
        c = self.cfg
        F = clamp(F, *force_limits(c, self.G))
        F = F*reel_fade(c.motor.dir*self.motor.fb.speed, c.act.reel_speed)
        self._ensure_running()
        self.motor.set_torque(c.motor.dir*F*c.act.r_pulley)
        self._check_motor()
        return F

    def motor_feedback(self):
        """speed [rad/s], torque [Nm] (+ = pulling the wire), temperature [degC]"""
        d, fb = self.cfg.motor.dir, self.motor.fb
        return d*fb.speed, d*fb.torque, fb.temp

    def stop(self):
        if self.motor is None:
            return
        try:
            self.motor.set_torque(0)
            self.motor.stop()
            if self.running:
                self.bridge.arm_watchdog(self.cfg.motor.id, self.cfg.motor.host_id, 0)
            self.running = False
        except Exception as e:
            print(f"Stopping the motor failed: {e}", file=sys.stderr)

    def close(self):
        self.stop()
        try:
            self.bridge.close()
        except Exception as e:
            print(f"Closing the port failed: {e}", file=sys.stderr)

    def _connect_motor(self):
        c = self.cfg.motor
        m = CyberGear(self.bridge, c.id, c.host_id)
        self.motor = m
        m.stop(clear_faults=True)
        time.sleep(0.05)
        if math.isnan(m.read_param(CUR_KP)):
            raise ExoError(f"No answer from CyberGear {c.id}, check 24 V and the CAN wires")
        if m.fb.faults:
            raise ExoError(f"CyberGear fault: {m.fault_text()}")
        m.set_run_mode(0)

    def _ensure_running(self):
        if self.running:
            return
        c, m = self.cfg.motor, self.motor
        self.bridge.arm_watchdog(c.id, c.host_id, c.watchdog_ms)
        m.enable()
        self.t_run = m.now()
        t = time.perf_counter()
        while time.perf_counter() - t < 0.3:
            m.update()
            if m.fb.t > self.t_run and m.fb.mode == 2:
                break
            time.sleep(0.005)
        if not (m.fb.t > self.t_run and m.fb.mode == 2):
            m.stop()
            raise ExoError(f"CyberGear did not start (faults: {m.fault_text()})")
        self.running = True

    def _check_motor(self):
        c, m = self.cfg.motor, self.motor
        if m.fb.faults:
            raise ExoError(f"CyberGear fault: {m.fault_text()}")
        if m.fb.temp > c.max_temp:
            raise ExoError(f"CyberGear too hot: {m.fb.temp:.1f} degC")
        if m.fb.t > self.t_run and m.fb.mode != 2:
            raise ExoError("CyberGear stopped (watchdog or reset)")
        last = self.t_run if math.isnan(m.last_rx) else max(m.last_rx, self.t_run)
        if m.now() - last > c.fb_timeout:
            raise ExoError(f"No reply from CyberGear for {m.now() - last:.2f} s")


def counts_to_deg(raw, cal):
    return cal.sign*(raw - cal.zero_count)*cal.deg_per_count


def pot_at_end(raw, enc_max=4096):
    return raw < END_MARGIN or raw > enc_max - 1 - END_MARGIN


def reel_fade(speed, reel_speed):
    """1, fading to 0 while the motor reels in faster than reel_speed (slack wire, it would slam when it gets tight)."""
    lo, hi = reel_speed
    if not speed > lo:      # also NaN before the first reply
        return 1.0
    return max(0.0, (hi - speed)/(hi - lo))
