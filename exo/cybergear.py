import math
import struct
import time
from types import SimpleNamespace

P_MIN, P_MAX = -4*math.pi, 4*math.pi    # [rad]
V_MIN, V_MAX = -30.0, 30.0              # [rad/s]
T_MIN, T_MAX = -12.0, 12.0              # [Nm]

RUN_MODE = 0x7005
CUR_KP = 0x7010
FAULTS = ("undervoltage", "overcurrent", "overtemperature", "magnetic encoder", "hall encoder", "not calibrated")


class CyberGear:
    """Xiaomi CyberGear over CAN (29-bit ids), through the Due."""

    def __init__(self, bridge, motor_id=127, host_id=253):
        self.bridge = bridge
        self.id, self.host = motor_id, host_id
        self.fb = SimpleNamespace(t=math.nan, speed=math.nan, torque=math.nan, temp=math.nan, faults=0, mode=math.nan)
        self.last_rx = math.nan
        self._replies = {}
        self._t0 = time.perf_counter()

    def now(self):
        return time.perf_counter() - self._t0

    def enable(self):
        self.bridge.send(frame_id(3, self.host, self.id), bytes(8))

    def stop(self, clear_faults=False):
        self.bridge.send(frame_id(4, self.host, self.id), bytes([int(clear_faults)]) + bytes(7))

    def set_run_mode(self, mode):
        # 0 = operation control, used as pure torque control
        data = struct.pack("<H", RUN_MODE) + bytes(2) + bytes([mode]) + bytes(3)
        self.bridge.send(frame_id(18, self.host, self.id), data)

    def set_torque(self, tau):
        # operation control frame: torque in the id, position/speed/kp/kd all 0
        data = struct.pack(">4H", to_uint(0, P_MIN, P_MAX), to_uint(0, V_MIN, V_MAX), 0, 0)
        self.bridge.send(frame_id(1, to_uint(tau, T_MIN, T_MAX), self.id), data)

    def read_param(self, index, timeout=0.5):
        self._replies.pop(index, None)
        self.bridge.send(frame_id(17, self.host, self.id), struct.pack("<H", index) + bytes(6))
        t = time.perf_counter()
        while time.perf_counter() - t < timeout:
            self.update()
            if index in self._replies:
                return struct.unpack("<f", self._replies[index][4:8])[0]
            time.sleep(0.005)
        return math.nan

    def update(self):
        self.bridge.poll()
        for fid, data in self.bridge.take_frames():
            kind, area2 = (fid >> 24) & 31, (fid >> 8) & 0xFFFF
            if area2 & 0xFF != self.id:
                continue
            self.last_rx = self.now()
            if kind == 2:
                self.fb = decode_feedback(area2, data)
                self.fb.t = self.last_rx
            elif kind == 17:
                self._replies[data[0] | data[1] << 8] = bytes(data)

    def fault_text(self):
        return ", ".join(name for i, name in enumerate(FAULTS) if self.fb.faults >> i & 1) or "none"


def frame_id(kind, area2, target):
    return (int(kind) << 24) | (int(area2) << 8) | int(target)


def to_uint(x, lo, hi):
    v = (min(max(x, lo), hi) - lo)*65535/(hi - lo)
    r = math.floor(v)
    return int(r) + 1 if v - r >= 0.5 else int(r)


def from_uint(u, lo, hi):
    return lo + u*(hi - lo)/65535


def decode_feedback(area2, data):
    _, speed, torque, temp = struct.unpack(">4H", bytes(data[0:8]))
    return SimpleNamespace(t=math.nan, speed=from_uint(speed, V_MIN, V_MAX), torque=from_uint(torque, T_MIN, T_MAX),
                           temp=temp/10, faults=(area2 >> 8) & 63, mode=(area2 >> 14) & 3)
