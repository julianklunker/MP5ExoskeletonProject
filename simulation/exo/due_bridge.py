"""Serial link to the Arduino Due running ExoBridge.ino: potentiometer stream and CAN bus on one USB port.
    b = DueBridge.open(port);  b.poll();  raw, ok = b.take_encoder();  frames = b.take_frames()
    b.send(id, data);  b.arm_watchdog(motor_id, host_id, ms)    # the Due stops the motor if the PC goes silent
Lines from the Due: "<count>" pot 0..4095 | "r <id> <dlc> <hex>" CAN frame | "# ..." info | "! ..." error
"""
import math
import re
import sys
import time

from . import ExoError

ARDUINO_VIDS = (0x2341, 0x2A03)
DUE_PROGRAMMING_PORT = 0x003D
FIRMWARE = 4                    # ExoBridge v4 = potentiometer, 12-bit. v3 and older sent the old hall encoder (10-bit)
_FRAME = re.compile(r"r\s+([0-9A-Fa-f]{1,8})\s+(\d)\s*([0-9A-Fa-f]*)", re.ASCII)
_VERSION = re.compile(r"ExoBridge v(\d+)")


class DueBridge:
    def __init__(self, ser, enc_max=4096):
        self.ser = ser
        self.enc_max = enc_max
        self.raw = math.nan
        self.firmware = ""
        self.errors = []
        self._raw_new = False
        self._frames = []
        self._buf = ""

    @classmethod
    def open(cls, port, baud=115200, enc_max=4096):
        """Opening the programming port resets the Due -> "# ExoBridge v4 ready"; else a ping -> "# pong ExoBridge v4".
        Refuses anything but ExoBridge v4 or newer: older firmware sends the old encoder's 10-bit counts."""
        import serial
        try:
            ser = serial.Serial(port, baud, timeout=0, write_timeout=0.2)
        except serial.SerialException as e:
            raise ExoError(f"Cannot open {port}: {e}\n  Is another program (Arduino Serial Monitor, MATLAB) using it? "
                           "On Linux: is your user allowed to use serial ports (group dialout)?") from e
        bridge = cls(ser, enc_max)
        t = time.perf_counter()
        pinged = False
        try:
            while time.perf_counter() - t < 3 and not bridge.firmware:
                bridge.poll()
                if not pinged and time.perf_counter() - t > 1:
                    ser.write(b"p\n")
                    pinged = True
                time.sleep(0.02)
            bridge.check_firmware(port)
        except BaseException:
            ser.close()
            raise
        print(f"[DueBridge] {bridge.firmware} on {port}")
        return bridge

    @property
    def version(self):
        """Firmware version number from the banner or the ping reply, 0 if unknown."""
        m = _VERSION.search(self.firmware)
        return int(m.group(1)) if m else 0

    def check_firmware(self, port=""):
        if not self.firmware:
            raise ExoError(f"No answer from ExoBridge on {port}. Upload firmware/ExoBridge/ExoBridge.ino "
                           '(Arduino IDE, board "Arduino Due (Programming Port)", library due_can).')
        if self.version < FIRMWARE:
            raise ExoError(f"The Due runs {self.firmware}, the firmware for the old hall-effect encoder. "
                           "Upload firmware/ExoBridge/ExoBridge.ino (v4, potentiometer) with the Arduino IDE.")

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
        raw, ok = self.raw, self._raw_new
        self._raw_new = False
        return raw, ok

    def take_frames(self):
        frames, self._frames = self._frames, []
        return frames

    def send(self, fid, data):
        data = bytes(data)[:8].ljust(8, b"\0")
        self.ser.write(f"t {fid:08X} {data.hex().upper()}\n".encode("ascii"))

    def arm_watchdog(self, motor_id, host_id, ms):
        self.ser.write(f"w {int(motor_id)} {int(host_id)} {int(round(ms))}\n".encode("ascii"))

    def close(self):
        try:
            self.arm_watchdog(0, 0, 0)
        except Exception:
            pass
        self.ser.close()

    def _handle_line(self, line):
        kind = line[0]
        if kind == "r":
            frame = parse_frame(line)
            if frame:
                self._frames.append(frame)
        elif kind == "#":
            msg = line[1:].strip()
            if msg.startswith("ExoBridge"):
                self.firmware = msg.replace(" ready", "")
            elif msg.startswith("pong") and not self.firmware:
                self.firmware = msg[4:].strip() or "ExoBridge v3 or older (answered ping)"
        elif kind == "!":
            msg = line[1:].strip()
            self.errors.append(msg)
            print(f"[Due] {msg}", file=sys.stderr)
        else:
            try:
                v = float(line)
            except ValueError:
                return
            if 0 <= v < self.enc_max:
                self.raw = float(math.floor(v + 0.5))
                self._raw_new = True


def parse_frame(line):
    """'r 0200FD7F 8 7FFF...' -> (id, 8 data bytes), or None if the line is damaged."""
    m = _FRAME.fullmatch(line)
    if not m:
        return None
    dlc, hx = int(m.group(2)), m.group(3)
    if dlc > 8 or len(hx) != 2*dlc:
        return None
    return int(m.group(1), 16), bytes.fromhex(hx).ljust(8, b"\0")


def find_port(port="auto"):
    """'auto' -> the Arduino Due's serial port (Linux: /dev/ttyACM0, Windows: COMx); anything else is used as given."""
    if port != "auto":
        return port
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    due = [p for p in ports if p.vid in ARDUINO_VIDS]
    prog = [p for p in due if p.pid == DUE_PROGRAMMING_PORT]
    found = prog or due
    if len(found) == 1:
        return found[0].device
    listing = ", ".join(f"{p.device} ({p.description})" for p in ports) or "none"
    if not found:
        raise ExoError(f"No Arduino Due found. Serial ports: {listing}. Plug the Due's PROGRAMMING port into this "
                       "computer, or set cfg.enc.port in exo_config.py.")
    raise ExoError(f"Several Arduinos found: {listing}. Set cfg.enc.port in exo_config.py.")
