import argparse
import csv
import datetime
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from exo import ExoError
from exo.due_bridge import DueBridge, find_port
from exo.files import load_encoder_cal, load_gait_model, new_run_base, save_gait_model
from exo.gait import gait_angle
from exo.hardware import counts_to_deg
from exo.plotting import pyplot, save_and_show
from exo.step_tracker import StepTracker
from exo_config import exo_config

MIN_STEPS = 8
N = 200         # points per gait cycle
K = 5           # harmonics in the fit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=60, help="recording time [s]")
    ap.add_argument("--from", dest="src", help="use a saved recording (.csv) instead")
    args = ap.parse_args()
    cfg = exo_config()
    cal = load_encoder_cal()
    if args.src:
        t, raw = read_recording(args.src)
        base = Path(args.src).with_suffix("")
    else:
        t, raw, base = record(cfg, cal, args.duration)

    G = build_gait(t, counts_to_deg(raw, cal), cfg.sync, cfg.Ts)
    print(f"{G.keep.sum()} of {len(G.cycles)} gait cycles used, cycle time {G.period:.2f} s, "
          f"angle {G.mean.min():+.1f} to {G.mean.max():+.1f} deg")
    plot(G, f"{base}.png")
    if input("Use as the new gait reference? [y/n] ").strip().lower() == "y":
        save_gait_model(G.c, K, period=G.period, n_steps=float(G.keep.sum()), source=base.name,
                        recorded=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                        cal_zero_count=cal.zero_count, cal_sign=cal.sign, cal_deg_per_count=cal.deg_per_count)
        print("Saved data/gait_model.mat")


def record(cfg, cal, duration):
    input(f"Unhook the wire, press Enter and walk normally for {duration:.0f} s (Ctrl+C stops early)")
    bridge = DueBridge.open(find_port(cfg.enc.port), cfg.enc.baud, cfg.enc.max)
    rows = []
    t0 = time.perf_counter()
    try:
        while time.perf_counter() - t0 < duration:
            time.sleep(0.002)
            bridge.poll()
            raw, ok = bridge.take_encoder()
            if ok:
                rows.append((time.perf_counter() - t0, raw, counts_to_deg(raw, cal)))
    except KeyboardInterrupt:
        pass
    finally:
        bridge.close()
    if len(rows) < 2:
        raise ExoError("Nothing was recorded")

    base = new_run_base("gait")
    with open(f"{base}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "raw", "angle"])
        w.writerows(rows)
    print(f"Saved {base}.csv")
    R = np.array(rows)
    return R[:, 0], R[:, 1], base


def read_recording(path):
    with open(path, newline="") as f:
        R = np.array([(float(d["t"]), float(d["raw"])) for d in csv.DictReader(f)])
    return R[:, 0], R[:, 1]


def build_gait(t, angle, sync, Ts):
    """Cuts the recording into gait cycles at the steps the exo itself would find, averages them and fits a
    Fourier series (same form as gait_angle)."""
    st = StepTracker(sync, Ts)
    tk = np.arange(t[0], t[-1], Ts)
    for a, b in zip(tk, np.interp(tk, t, angle)):
        st.update(float(a), float(b))
    steps = st.step_times
    x = np.arange(N)/N
    cycles, periods = [], []
    for a, b in zip(steps[:-1], steps[1:]):
        if sync.min_period <= b - a <= sync.max_period:
            cycles.append(np.interp(a + x*(b - a), t, angle))
            periods.append(b - a)
    if len(cycles) < MIN_STEPS:
        raise ExoError(f"Only {len(cycles)} gait cycles found, walk longer")

    Y, P = np.array(cycles), np.array(periods)
    keep = np.abs(P/np.median(P) - 1) <= 0.2       # leave out starting, stopping and odd steps
    if keep.sum() >= MIN_STEPS:
        med = np.median(Y[keep], axis=0)
        dist = np.sqrt(np.mean((Y - med)**2, axis=1))
        keep &= dist <= max(3*np.median(dist[keep]), 1.5)
    if keep.sum() < MIN_STEPS:
        raise ExoError(f"Only {keep.sum()} regular gait cycles, walk more evenly")

    mean = Y[keep].mean(axis=0)
    cols = [np.ones_like(x)]
    for k in range(1, K + 1):
        cols += [np.cos(2*np.pi*k*x), np.sin(2*np.pi*k*x)]
    B = np.column_stack(cols)
    c = np.linalg.lstsq(B, mean, rcond=None)[0]
    return SimpleNamespace(x=x, cycles=Y, keep=keep, mean=mean, c=c, fit=B @ c, period=float(np.median(P[keep])))


def plot(G, png):
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(10, 5))
    for y in G.cycles[G.keep]:
        ax.plot(100*G.x, y, color="0.8", lw=0.8)
    ax.plot(100*G.x, G.mean, "b-", lw=2, label="Average")
    ax.plot(100*G.x, G.fit, "k--", label="Fit")
    old = load_gait_model()
    ax.plot(100*G.x, [gait_angle(x, 1, old)[0] for x in G.x], "r-", label=f"Current reference ({old.recorded})")
    ax.set_xlabel("Gait cycle [%]")
    ax.set_ylabel("Ankle angle [deg]")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    print("Close the plot to continue")
    save_and_show(fig, png)


if __name__ == "__main__":
    try:
        main()
    except ExoError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nCancelled")
        sys.exit(130)
