"""One exo_control run: the log, and finish() = stop the motor, save the files, print the results, plot.
exo_control.py calls finish() in a `finally`, so it also runs after an error or Ctrl+C.
Files in runs/: run_<date>_<time>.mat (same layout as the MATLAB runs: L, steps, settings), .csv, .png,
_can.csv (frames sent to the motor), _canrx.csv (frames received).
"""
import contextlib
import csv
import math
import signal
import sys

import numpy as np

from .files import new_run_base, save_mat
from .plotting import pyplot, save_and_show

FIELDS = ("t", "ref", "meas", "err", "u", "u_ff", "gain", "phase", "period",
          "t_real", "m_torque", "m_speed", "m_temp")


class RunLog:
    def __init__(self, cfg, ctl):
        self.cfg, self.ctl = cfg, ctl
        self.hw = None
        N = math.ceil(cfg.sess.run_time/cfg.Ts)
        self.L = {f: np.full(N, np.nan) for f in FIELDS}
        self.n = 0
        self.stop_msg = ""
        self.done = False
        self._finished = False

    def finish(self):
        if self._finished:
            return
        self._finished = True
        with _uninterrupted():
            if self.hw is not None:
                self.hw.close()
            if not self.done and not self.stop_msg and self.n > 0:
                self.stop_msg = "stopped manually (Ctrl+C)"
            c, n = self.cfg, self.n
            L = {k: v[:n] for k, v in self.L.items()}
            if self.stop_msg:
                print(f"\nSTOPPED after {n*c.Ts:.1f} s: {self.stop_msg}", file=sys.stderr)
            if n < 2:
                return
            st = self.ctl.tracker
            base = self._save(L, st)

        print_summary(L, st.steps, c)
        try:
            plot_run(L, st.step_times, c, png=f"{base}.png" if base else None)
        except Exception as e:
            print(f"Plot failed: {e}", file=sys.stderr)

    def _save(self, L, st):
        try:
            base = new_run_base("run")
            save_mat(f"{base}.mat", {"L": L, "steps": np.array(st.step_times, dtype=float),
                                     "settings": self._settings()})
            write_csv(L, f"{base}.csv")
            if self.hw is not None:
                self.hw.save_can_logs(base)
            print(f"Saved {base}.mat / .csv")
            return base
        except Exception as e:
            print(f"Saving failed: {e}", file=sys.stderr)
            return None

    def _settings(self):
        c, ctl = self.cfg, self.ctl
        s = {"sess": _numbers(vars(c.sess)), "sync": _numbers(vars(c.sync)),
             "Kp": ctl.Kp, "Ki": ctl.Ki, "Kd": ctl.Kd, "Tf": ctl.Tf, "lead": ctl.lead,
             "stop_msg": self.stop_msg}
        if self.hw is not None and self.hw.cal is not None:
            s["enc"] = _numbers(vars(self.hw.cal))          # pot calibration: raw = zero + angle/(sign*deg_per_count)
        return s


def print_summary(L, steps, c):
    n = len(L["t"])
    on = L["gain"] >= 1
    line = f"Steps detected: {steps}"
    if np.any(~np.isnan(L["period"])):
        line += f",  cycle {np.nanmedian(L['period']):.2f} s (median)"
    print(line)
    print(f"Motor fully on: {np.count_nonzero(on)*c.Ts:.1f} of {n*c.Ts:.1f} s")
    if np.count_nonzero(on) > 10:
        e, u = L["err"][on], L["u"][on]
        print(f"Peak error {np.max(np.abs(e)):.2f} deg, RMS {np.sqrt(np.mean(e**2)):.2f} deg  (requirement <= 2)")
        print(f"Force: mean {np.mean(u):.1f} N, min {np.min(u):.1f} N, max {np.max(u):.1f} N")
    dt = np.diff(L["t_real"])
    print(f"Loop period: mean {1e3*np.mean(dt):.1f} ms, worst {1e3*np.max(dt):.1f} ms (target {1e3*c.Ts:.0f} ms)")


def plot_run(L, step_times, cfg, png=None, show=True):
    plt = pyplot()
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, sharex=True, figsize=(10, 8), num="Exo run")
    t = L["t"]
    ax1.plot(t, L["ref"], "r-", lw=1.2, label="Reference (your rhythm)")
    ax1.plot(t, L["meas"], "b-", lw=1.2, label="Measured")
    for ts in step_times:
        ax1.axvline(ts, color="k", ls=":", lw=0.8)
    ax1.set_ylabel("Angle [deg]")

    ax2.plot(t, L["u"], "b-", label="Force sent")
    ax2.plot(t, L["u_ff"], "g--", label="Feedforward part")
    if "m_torque" in L and np.any(~np.isnan(L["m_torque"])):
        ax2.plot(t, L["m_torque"]*cfg.act.gear/cfg.act.r_pulley, "k-", label="Measured (motor torque)")
    ax2.set_ylabel("Wire force [N]")

    ax3.plot(t, L["phase"], "m-", label="Gait phase")
    ax3.plot(t, L["gain"], "k-", label="Motor gain")
    ax3.set_ylim(-0.05, 1.05)
    ax3.set_ylabel("0..1")
    ax3.set_xlabel("Time [s]")
    for ax in (ax1, ax2, ax3):
        ax.grid(True)
        ax.legend(loc="lower left")
    fig.tight_layout()
    save_and_show(fig, png, show)


def write_csv(L, filename):
    with open(filename, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for row in zip(*(L[k] for k in FIELDS)):
            w.writerow(["NaN" if x != x else f"{x:.10g}" for x in row])


def _numbers(d):
    return {k: float(v) if isinstance(v, (bool, int, float)) else v for k, v in d.items()}


@contextlib.contextmanager
def _uninterrupted():
    """A second Ctrl+C (or a lost SSH connection) must not cut the motor stop or the saving short."""
    names = [s for s in ("SIGINT", "SIGTERM", "SIGHUP") if hasattr(signal, s)]
    try:
        old = {s: signal.signal(getattr(signal, s), signal.SIG_IGN) for s in names}
    except ValueError:                      # not the main thread: signals can't be changed here
        old = {}
    try:
        yield
    finally:
        for s, handler in old.items():
            signal.signal(getattr(signal, s), handler)
