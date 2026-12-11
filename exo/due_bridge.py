import math
import re
import sys
import time

import serial
from serial.tools import list_ports

from . import ExoError

FRAME = re.compile(r"r\s+([0-9A-Fa-f]{1,8})\s+(\d)\s*([0-9A-Fa-f]*)")


class DueBridge:
    """Serial link to the Due running firmware/ExoBridge: pot readings in, CAN frames both ways."""

    def __init__(self, ser, enc_max=4096):
        self.ser = ser
        self.enc_max = enc_max
        self.raw = math.nan
        self.firmware = ""
        self._new = False
        self._frames = []
        self._buf = ""

    @classmethod
    def open(cls, port, baud=115200, enc_max=4096):
        try:
            ser = serial.Serial(port, baud, timeout=0, write_timeout=0.2)
        except serial.SerialException as e:
            raise ExoError(f"Cannot open {port}: {e}") from e
        bridge = cls(ser, enc_max)
        try:
            t = time.perf_counter()
            pinged = False
            while time.perf_counter() - t < 3 and not bridge.firmware:
                bridge.poll()
                if not pinged and time.perf_counter() - t > 1:
                    ser.write(b"p\n")       # no banner if the Due was not reset when the port opened
                    pinged = True
                time.sleep(0.02)
            if not bridge.firmware:
                raise ExoError(f"No answer from the Due on {port}, is ExoBridge uploaded?")
        except BaseException:
            ser.close()
            raise
        return bridge

    def poll(self):
        n = self.ser.in_waiting
        if n:
            self._buf += self.ser.read(n).decode("ascii", errors="replace")
        last = self._buf.rfind("\n")
        if last < 0:
            if len(self._buf) > 500:
                self._buf = ""
            return
        lines, self._buf = self._buf[:last].split("\n"), self._buf[last + 1:]
        for line in lines:
            line = line.strip()
            if line:
                self._handle_line(line)

    def take_encoder(self):
        raw, ok = self.raw, self._new
        self._new = False
        return raw, ok

    def take_frames(self):
        frames, self._frames = self._frames, []
        return frames

    def send(self, fid, data):
        self.ser.write(f"t {fid:08X} {bytes(data).hex().upper()}\n".encode("ascii"))

    def arm_watchdog(self, motor_id, host_id, ms):
        # the Due stops the motor if no line arrives for ms (0 = off)
        self.ser.write(f"w {int(motor_id)} {int(host_id)} {int(round(ms))}\n".encode("ascii"))

    def close(self):
        try:
            self.arm_watchdog(0, 0, 0)
        except Exception:
            pass
        self.ser.close()

    def _handle_line(self, line):
        if line[0] == "r":
            frame = parse_frame(line)
            if frame:
                self._frames.append(frame)
        elif line[0] == "#":
            if "ExoBridge" in line:
                self.firmware = line[1:].strip()
        elif line[0] == "!":
            print(f"Due: {line[1:].strip()}", file=sys.stderr)
        else:
            try:
                v = float(line)
            except ValueError:
                return
            if 0 <= v < self.enc_max:
                self.raw = float(math.floor(v + 0.5))
                self._new = True


def parse_frame(line):
    m = FRAME.fullmatch(line)
    if not m:
        return None
    dlc, hx = int(m.group(2)), m.group(3)
    if dlc > 8 or len(hx) != 2*dlc:
        return None
    return int(m.group(1), 16), bytes.fromhex(hx).ljust(8, b"\0")


def find_port(port="auto"):
    if port != "auto":
        return port
    due = [p for p in list_ports.comports() if p.vid in (0x2341, 0x2A03)]
    prog = [p for p in due if p.pid == 0x003D]      # programming port
    found = prog or due
    if len(found) != 1:
        raise ExoError("Could not find the Due, set enc.port in exo_config.py")
    return found[0].device
