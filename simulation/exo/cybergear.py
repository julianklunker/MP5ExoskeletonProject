"""Xiaomi CyberGear motor over CAN (1 Mbit/s, 29-bit ids). Everything about the protocol is in this file.
    m = CyberGear(bridge, 127, 253);  m.clear_faults();  m.set_run_mode(0);  m.enable();  m.set_torque(0.3)
Every frame sent or received is also kept in tx_log / rx_log: (time [s], id, 8 data bytes).
"""
import math
import struct
import sys
import time
from types import SimpleNamespace

P_MIN, P_MAX = -4*math.pi, 4*math.pi    # [rad]
V_MIN, V_MAX = -30.0, 30.0              # [rad/s]
T_MIN, T_MAX = -12.0, 12.0              # [Nm]
KP_MAX, KD_MAX = 500.0, 5.0

PARAM = SimpleNamespace(run_mode=0x7005, iq_ref=0x7006, spd_ref=0x700A, limit_torque=0x700B,
                        cur_kp=0x7010, cur_ki=0x7011, cur_filt_gain=0x7014, loc_ref=0x7016,
                        limit_spd=0x7017, limit_cur=0x7018, mechPos=0x7019, iqf=0x701A,
                        mechVel=0x701B, VBUS=0x701C, rotation=0x701D, loc_kp=0x701E,
                        spd_kp=0x701F, spd_ki=0x7020)
MODE_NAMES = ("reset", "calibration", "running")
FAULT_NAMES = ("undervoltage", "overcurrent", "overtemperature",
               "magnetic encoder fault", "HALL encoder fault", "not calibrated")    # id bits 16..21


class CyberGear:
    def __init__(self, bridge, motor_id=127, host_id=253):
        self.bridge = bridge
        self.id, self.host = motor_id, host_id
        self.tx_log, self.rx_log = [], []
        self.run_mode = None
        self.enabled = False
        self.fb = SimpleNamespace(t=math.nan, angle=math.nan, speed=math.nan, torque=math.nan,
                                  temp=math.nan, faults=0, mode=math.nan)
        self.last_rx = math.nan
        self._replies = {}
        self._t0 = time.perf_counter()

    def now(self):
        return time.perf_counter() - self._t0

    def enable(self):
        self._send(frame_id(3, self.host, self.id), bytes(8))
        self.enabled = True

    def stop(self, clear_faults=False):
        self._send(frame_id(4, self.host, self.id), bytes([int(bool(clear_faults))]) + bytes(7))
        self.enabled = False

    def clear_faults(self):
        self.stop(True)

    def set_zero(self):
        """The zero is lost at power-off; the motor must be stopped."""
        self._send(frame_id(6, self.host, self.id), bytes([1]) + bytes(7))

    def set_run_mode(self, mode):
        if self.enabled:
            raise RuntimeError("CyberGear: stop the motor before changing run mode.")
        self.write_param(PARAM.run_mode, mode, "uint8")
        self.run_mode = mode

    def set_torque(self, tau):
        self._send(*mit_frame(self.host, self.id, 0, 0, 0, 0, tau))

    def write_param(self, index, value, kind="single"):
        self._send(*param_write_frame(self.host, self.id, index, value, kind))

    def read_param(self, index, timeout=0.5, kind="single"):
        self._replies.pop(index, None)
        self._send(frame_id(17, self.host, self.id), struct.pack("<H", index) + bytes(6))
        t = time.perf_counter()
        while time.perf_counter() - t < timeout:
            self.update()
            if index in self._replies:
                return decode_param(self._replies[index], kind)
            time.sleep(0.005)
        return math.nan

    def update(self):
        self.bridge.poll()
        for fid, data in self.bridge.take_frames():
            self.handle_frame(fid, data)

    def handle_frame(self, fid, data):
        now = self.now()
        self.rx_log.append((now, fid) + tuple(data))
        kind, area2, _ = split_id(fid)
        if (area2 & 0xFF) != self.id:               # replies carry the motor id in id bits 15..8
            return
        self.last_rx = now
        if kind == 2:
            self.fb = decode_feedback(fid, data)
            self.fb.t = now
        elif kind == 17:
            self._replies[data[0] | data[1] << 8] = bytes(data)
        elif kind == 21:
            fv = int.from_bytes(bytes(data[0:4]), "little")
            if fv:
                print(f"[CyberGear {self.id}] fault frame: 0x{fv:08X}", file=sys.stderr)

    def feedback_age(self):
        return self.now() - self.fb.t

    def fault_text(self):
        return describe_faults(self.fb.faults)

    def _send(self, fid, data):
        self.tx_log.append((self.now(), fid) + tuple(data))
        self.bridge.send(fid, data)


def frame_id(kind, area2, target):
    return (int(kind) << 24) | (int(area2) << 8) | int(target)


def split_id(fid):
    return (fid >> 24) & 31, (fid >> 8) & 0xFFFF, fid & 0xFF


def to_uint(x, xmin, xmax):
    x = xmin if x != x else min(max(x, xmin), xmax)         # NaN -> xmin, like MATLAB's max()
    return _round((x - xmin)*65535/(xmax - xmin))


def from_uint(u, xmin, xmax):
    return xmin + u*(xmax - xmin)/65535


def mit_frame(host, motor, pos, vel, kp, kd, tau):
    """Type 1: torque in id bits 23..8 (replaces the host id), pos/vel/kp/kd as big-endian uint16."""
    fid = frame_id(1, to_uint(tau, T_MIN, T_MAX), motor)
    data = struct.pack(">4H", to_uint(pos, P_MIN, P_MAX), to_uint(vel, V_MIN, V_MAX),
                       to_uint(kp, 0, KP_MAX), to_uint(kd, 0, KD_MAX))
    return fid, data


def param_write_frame(host, motor, index, value, kind="single"):
    data = bytearray(8)
    data[0:2] = struct.pack("<H", index)                     # little-endian
    if kind == "uint8":
        data[4] = min(max(_round(value), 0), 255)
    elif kind == "int16":
        data[4:6] = struct.pack("<h", min(max(_round(value), -32768), 32767))
    else:
        data[4:8] = struct.pack("<f", value)
    return frame_id(18, host, motor), bytes(data)


def decode_param(raw, kind="single"):
    if kind == "uint8":
        return float(raw[4])
    if kind == "int16":
        return float(struct.unpack("<h", raw[4:6])[0])
    return float(struct.unpack("<f", raw[4:8])[0])


def decode_feedback(fid, data):
    area2 = split_id(fid)[1]
    angle, speed, torque, temp = struct.unpack(">4H", bytes(data[0:8]))
    return SimpleNamespace(t=math.nan,
                           angle=from_uint(angle, P_MIN, P_MAX),      # [rad] output shaft
                           speed=from_uint(speed, V_MIN, V_MAX),      # [rad/s]
                           torque=from_uint(torque, T_MIN, T_MAX),    # [Nm]
                           temp=temp/10,                              # [degC]
                           faults=(area2 >> 8) & 63,                  # id bits 16..21
                           mode=(area2 >> 14) & 3)                    # id bits 22..23


def describe_faults(f):
    names = [n for i, n in enumerate(FAULT_NAMES) if (int(f) >> i) & 1]
    return ", ".join(names) if names else "none"


def _round(v):
    """MATLAB round(): halves go away from zero (Python's round() goes to even). NaN -> 0 like MATLAB's uint8()."""
    if v != v:
        return 0
    a = abs(v)
    r = math.floor(a)
    if a - r >= 0.5:
        r += 1
    return int(r) if v >= 0 else -int(r)
