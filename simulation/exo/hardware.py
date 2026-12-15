"""Ankle angle in, wire force out. Real potentiometer + real CyberGear, wire hooked to the brace.
    PC --USB--> Due (ExoBridge.ino) --CAN 1 Mbit/s--> CyberGear;  potentiometer -> Due A1 -> USB
    hw = ExoHardware(cfg, G, cal);  deg, ok = hw.read_angle();  F = hw.set_force(F);  hw.stop();  hw.close()
"""
import csv
import math
import sys
import time
from types import SimpleNamespace

from . import ExoError
from .controller import clamp, force_limits
from .cybergear import CyberGear, PARAM
from .due_bridge import DueBridge, find_port

END_MARGIN = 20     # [counts] a reading this close to 0 or 4095 = pot at its end stop, or a wire loose


class ExoHardware:
    def __init__(self, cfg, G, cal, bridge=None):
        """cal: the pot calibration, None = no angle (motor-only tests).
        bridge: None opens the real Arduino Due. exo/sim.py passes its simulated one instead."""
        self.cfg, self.G, self.cal = cfg, G, cal
        self.raw = math.nan
        self.angle = math.nan
        self.at_end = False
        self.running = False
        self.t_run = math.nan
        self.motor = None
        self.bridge = bridge if bridge is not None else DueBridge.open(find_port(cfg.enc.port), cfg.enc.baud,
                                                                       cfg.enc.max)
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
            if self.cal is not None:
                self.angle = counts_to_deg(raw, self.cal)
        return self.angle, ok

    def set_force(self, F):
        """Wire force [N] -> motor torque. Returns the force actually commanded."""
        c = self.cfg
        F = clamp(F, *force_limits(c, self.G))                 # the wire can only pull
        tau = c.cg.dir*F*c.act.r_pulley/c.act.gear             # [Nm] at the motor output
        self._ensure_running()
        self.motor.set_torque(tau)
        self._check_motor()
        return F

    def motor_feedback(self):
        """+ torque = pulling the wire."""
        m = self.motor
        if m is None or math.isnan(m.fb.t):
            return SimpleNamespace(angle=math.nan, speed=math.nan, torque=math.nan, temp=math.nan, faults=0)
        d = self.cfg.cg.dir
        return SimpleNamespace(angle=d*m.fb.angle, speed=d*m.fb.speed, torque=d*m.fb.torque,
                               temp=m.fb.temp, faults=m.fb.faults)

    def stop(self):
        try:
            if self.motor is not None:
                self.motor.set_torque(0)
                self.motor.stop()
                if self.running:
                    self.bridge.arm_watchdog(self.cfg.motor.id, self.cfg.cg.host_id, 0)
                self.running = False
        except Exception as e:
            print(f"[ExoHardware] stop failed: {e}", file=sys.stderr)

    def close(self):
        self.stop()
        try:
            self.bridge.close()
        except Exception as e:
            print(f"[ExoHardware] closing the port failed: {e}", file=sys.stderr)

    def save_can_logs(self, base):
        if self.motor is not None:
            write_frames(self.motor.tx_log, f"{base}_can.csv")
            write_frames(self.motor.rx_log, f"{base}_canrx.csv")

    def _connect_motor(self):
        c = self.cfg
        m = CyberGear(self.bridge, c.motor.id, c.cg.host_id)
        self.motor = m
        m.clear_faults()
        time.sleep(0.05)
        if math.isnan(m.read_param(PARAM.cur_kp, 0.5)):
            raise ExoError(f"No answer from CyberGear id {c.motor.id}. Check: 24 V on, CAN_H/CAN_L not swapped, "
                           "~60 ohm between CAN_H and CAN_L (power off), cfg.motor.id.")
        vbus = m.read_param(PARAM.VBUS, 0.2)
        if vbus > 5:                                            # old motor firmware answers ~0
            print(f"[CyberGear {c.motor.id}] bus voltage {vbus:.1f} V")
            if vbus < 20:
                print(f"WARNING: bus voltage {vbus:.1f} V is low (rated 24 V).", file=sys.stderr)
        m.set_zero()                                            # the angle report only covers +-4*pi
        time.sleep(0.02)
        if m.fb.faults != 0:
            raise ExoError(f"CyberGear reports fault(s): {m.fault_text()}")
        m.set_run_mode(0)                                       # operation control: pure torque

    def _ensure_running(self):
        if self.running:
            return
        c, m = self.cfg, self.motor
        self.bridge.arm_watchdog(c.motor.id, c.cg.host_id, c.cg.watchdog_ms)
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
            raise ExoError(f"CyberGear did not enter running mode after enable (faults: {m.fault_text()}).")
        self.running = True

    def _check_motor(self):
        c, m = self.cfg, self.motor
        if m.fb.faults != 0:
            raise ExoError(f"CyberGear fault: {m.fault_text()}")
        if m.fb.temp > c.cg.max_temp:
            raise ExoError(f"CyberGear temperature {m.fb.temp:.1f} degC > {c.cg.max_temp:g} degC")
        if m.fb.t > self.t_run and m.fb.mode != 2:
            raise ExoError(f"CyberGear left running mode (mode {m.fb.mode}). Watchdog fired or motor reset.")
        last = self.t_run if math.isnan(m.last_rx) else max(m.last_rx, self.t_run)
        age = m.now() - last
        if age > c.cg.fb_timeout:
            self.bridge.poll()
            due = " | ".join(self.bridge.errors[-3:]) or "none"
            raise ExoError(f"CyberGear silent for {age:.2f} s ({len(m.rx_log)} frames received). "
                           f"Last Due messages: {due}")


def counts_to_deg(raw, cal):
    """Pot counts -> ankle angle [deg]: a straight line, 0 at cal.zero_count, + = toes up."""
    return cal.sign*(raw - cal.zero_count)*cal.deg_per_count


def pot_at_end(raw, enc_max=4096):
    """True if the reading is at the very end of the 0..enc_max-1 range: pot at its end stop, or a wire loose."""
    return raw < END_MARGIN or raw > enc_max - 1 - END_MARGIN


def write_frames(rows, filename):
    if not rows:
        return
    with open(filename, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "id"] + [f"b{i}" for i in range(1, 9)])
        for r in rows:
            w.writerow([f"{r[0]:.6f}"] + list(r[1:]))
