import contextlib
import csv
import math
import signal
import sys

import numpy as np

from .files import new_run_base, save_mat
from .plotting import pyplot, save_and_show

FIELDS = ("t", "ref", "meas", "err", "u", "u_ff", "gain", "phase", "period", "t_real", "m_torque", "m_speed",
          "m_temp")


class RunLog:
    def __init__(self, cfg, ctl):
        self.cfg, self.ctl = cfg, ctl
        self.hw = None
        n = math.ceil(cfg.sess.run_time/cfg.Ts)
        self.L = {f: np.full(n, np.nan) for f in FIELDS}
        self.n = 0
        self.stop_msg = ""
        self.done = False

    def finish(self):
        """Stops the motor, saves the run, prints a summary and plots it. Also runs after an error or Ctrl+C."""
        with no_interrupts():
            if self.hw is not None:
                self.hw.close()
            if not self.done and not self.stop_msg and self.n > 0:
                self.stop_msg = "stopped with Ctrl+C"
            if self.stop_msg:
                print(f"\nStopped after {self.n*self.cfg.Ts:.1f} s: {self.stop_msg}", file=sys.stderr)
            if self.n < 2:
                return
            L = {k: v[:self.n] for k, v in self.L.items()}
            base = self.save(L)
        steps = self.ctl.tracker.step_times
        print_summary(L, steps, self.cfg)
        try:
            plot_run(L, steps, self.cfg, f"{base}.png")
        except Exception as e:
            print(f"Plot failed: {e}", file=sys.stderr)

    def save(self, L):
        c, ctl = self.cfg, self.ctl
        settings = {"mode": c.mode, "sess": floats(vars(c.sess)), "sync": floats(vars(c.sync)),
                    "act": floats(vars(c.act)), "pushoff": floats(vars(c.pushoff)), "ff_off": np.array(c.ff_off, float),
                    "dir": float(c.motor.dir), "Kp": ctl.Kp, "Ki": ctl.Ki, "lead": ctl.lead,
                    "f_peak": ctl.tracker.f_peak, "stop_msg": self.stop_msg,
                    "gait": {"c": np.array(ctl.M.c), "K": float(ctl.M.K), "recorded": ctl.M.recorded}}
        if self.hw is not None:
            settings["enc"] = vars(self.hw.cal)
        base = new_run_base("run")
        save_mat(f"{base}.mat", {"L": L, "steps": np.array(ctl.tracker.step_times, float),
                                 "peaks": np.array(ctl.tracker.peak_times, float), "settings": settings})
        write_csv(L, f"{base}.csv")
        print(f"Saved {base}.mat")
        return base


def print_summary(L, step_times, cfg):
    on = L["gain"] >= 1
    line = f"Steps: {len(step_times)}"
    if not np.isnan(L["period"]).all():
        line += f", cycle {np.nanmedian(L['period']):.2f} s"
    print(line)
    print(f"Motor fully on for {np.count_nonzero(on)*cfg.Ts:.1f} of {len(L['t'])*cfg.Ts:.1f} s")
    if np.count_nonzero(on) > 10:
        e, u = L["err"][on], L["u"][on]
        if cfg.mode == "tracking":
            print(f"Angle error: RMS {np.sqrt(np.mean(e**2)):.2f} deg, peak {np.max(np.abs(e)):.2f} deg")
        print(f"Force: mean {np.mean(u):.1f} N, max {np.max(u):.1f} N")
    dt = np.diff(L["t_real"])
    print(f"Loop time: mean {1e3*np.mean(dt):.1f} ms, worst {1e3*np.max(dt):.1f} ms")


def plot_run(L, step_times, cfg, png):
    plt = pyplot()
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, sharex=True, figsize=(10, 8))
    t = L["t"]
    ax1.plot(t, L["ref"], "r-", label="Reference")
    ax1.plot(t, L["meas"], "b-", label="Measured")
    for ts in step_times:
        ax1.axvline(ts, color="k", ls=":", lw=0.8)
    ax1.set_ylabel("Ankle angle [deg]")

    # each motor reply belongs to the command one sample earlier
    f_motor = np.r_[L["m_torque"][1:], np.nan]/cfg.act.r_pulley
    ax2.plot(t, L["u"], "b-", label="Sent")
    ax2.plot(t, f_motor, "k-", lw=0.8, label="Measured at the motor")
    ax2.set_ylabel("Wire force [N]")

    ax3.plot(t, L["phase"], "m-", label="Gait phase")
    ax3.plot(t, L["gain"], "k-", label="Gain")
    ax3.set_ylim(-0.05, 1.05)
    ax3.set_xlabel("Time [s]")
    for ax in (ax1, ax2, ax3):
        ax.grid(True)
        ax.legend(loc="upper left")
    fig.tight_layout()
    save_and_show(fig, png)


def write_csv(L, filename):
    with open(filename, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for row in zip(*(L[k] for k in FIELDS)):
            w.writerow(["NaN" if x != x else f"{x:.10g}" for x in row])


def floats(d):
    return {k: float(v) if isinstance(v, (bool, int, float)) else v for k, v in d.items()}


@contextlib.contextmanager
def no_interrupts():
    # a second Ctrl+C must not stop the motor shutdown or the saving halfway
    names = [s for s in ("SIGINT", "SIGTERM", "SIGHUP") if hasattr(signal, s)]
    old = {s: signal.signal(getattr(signal, s), signal.SIG_IGN) for s in names}
    try:
        yield
    finally:
        for s, handler in old.items():
            signal.signal(getattr(signal, s), handler)
