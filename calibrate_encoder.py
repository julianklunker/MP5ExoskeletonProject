import statistics
import sys
import time

from exo import ExoError
from exo.due_bridge import DueBridge, find_port
from exo.files import save_encoder_cal
from exo_config import exo_config


def main():
    cfg = exo_config()
    bridge = DueBridge.open(find_port(cfg.enc.port), cfg.enc.baud, cfg.enc.max)
    try:
        input("Shin vertical and foot flat (0 deg), press Enter")
        zero = median_reading(bridge, 2.0)
        input("Lift the toes and hold, press Enter")
        up = median_reading(bridge, 1.5)
    finally:
        bridge.close()
    if abs(up - zero) < 20:
        raise ExoError("The potentiometer hardly moved")
    deg = ask_angle("Angle on the phone [deg]: ")
    if abs(deg) < 5:
        raise ExoError("Lift the toes at least 5 deg")

    sign = 1 if up > zero else -1
    dpc = abs(deg)/abs(up - zero)
    save_encoder_cal(zero, sign, dpc)
    print(f"Saved: zero {zero:.0f}, sign {sign:+d}, {dpc:.4f} deg/count")


def median_reading(bridge, duration):
    bridge.poll()
    bridge.take_encoder()
    values = []
    t = time.perf_counter()
    while time.perf_counter() - t < duration:
        time.sleep(0.002)
        bridge.poll()
        raw, ok = bridge.take_encoder()
        if ok:
            values.append(raw)
    if not values:
        raise ExoError("No readings from the potentiometer")
    return statistics.median(values)


def ask_angle(prompt):
    while True:
        try:
            return float(input(prompt).replace(",", "."))
        except ValueError:
            print("Not a number")


if __name__ == "__main__":
    try:
        main()
    except ExoError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nCancelled")
        sys.exit(130)
