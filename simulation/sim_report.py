"""Simulation report: runs the scenarios and writes figures and numbers to sim_report/.

    python3 sim_report.py --only linear gait assist sens     simulations 1, 2 and 5
    python3 sim_report.py                                    all nine parts, 1-2 minutes

The controller, step tracker, CAN frames and hardware layer are the real code. Only the Arduino, the motor
and the foot are simulated (exo/sim.py). The wearer model, the noise levels and the plant perturbations are
assumptions, not measurements.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from exo.controller import force_limits
from exo.files import load_gait_model, load_gains
from exo.gait import gait_angle
from exo.model import ExoModel
from exo.sim import SimOptions, run_sim
from exo_config import exo_config

OUT = Path(__file__).resolve().parent/"sim_report"
REQ_RMS = 2.0                       # [deg] tracking requirement (RMS)
RES = {}                            # everything that goes to results.json
LINES = []                          # everything that goes to results.txt

ASSUMPTIONS = """ASSUMPTIONS (models, not measurements)
  - Foot + brace: the model of exo/model.py, integrated at 1 kHz. Parameters from data/pid_gains.mat
    (b = 1.05 is measured, J_motor = 0 is not).
  - Wearer: a torque that makes the foot follow the normal gait curve (data/gait_model.mat) at 1.1 s per step. When the motor
    starts, it fades out over ramp_time (3 s) to 0 (the exo does all the work), unless a scenario says otherwise.
  - Potentiometer: the true foot angle averaged over 10 ms, + 0.06 deg RMS noise, 12-bit rounding, 2 ms latency, 100 Hz.
  - Motor: the real CAN frames are decoded; the commanded torque acts after cfg.act.delay (20 ms); the motor answers with real
    feedback frames (torque + 0.01 Nm noise, speed, temperature 30 degC, 2 ms latency).
  - Time: virtual. The control loop sees an ideal 20 ms period (the real Linux loop has jitter: check 'Loop period' on the exo)."""


def say(s=""):
    print(s)
    LINES.append(s)


def cfg_with(**kw):
    cfg = exo_config()
    for k, v in kw.items():
        grp, name = k.split("__")
        setattr(getattr(cfg, grp), name, v)
    return cfg


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if (o != o or o in (math.inf, -math.inf)) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


# --- metrics
def settled_mask(r, skip_cycles=2):
    """Samples where the motor is fully on, after skip_cycles gait cycles at gain 1."""
    L = r.L
    on = (L["gain"] >= 1) & ~np.isnan(L["err"])
    idx = np.flatnonzero(on)
    if len(idx) == 0:
        return on
    t0 = L["t"][idx[0]] + skip_cycles*np.nanmedian(L["period"][on])
    return on & (L["t"] >= t0)


def gait_metrics(r):
    L, cfg = r.L, r.cfg
    m = settled_mask(r)
    out = {"steps": int(len(r.steps)), "stop": r.stop_msg, "t_on_s": float(np.count_nonzero(L["gain"] >= 1)*cfg.Ts)}
    if np.count_nonzero(m) < 25:
        out.update(rms=math.nan, peak=math.nan, mean_err=math.nan, Fmax=float(np.nanmax(L["u"])), sat_hi=math.nan,
                   sat_lo=math.nan, drift_ms=math.nan, cycle_first_s=math.nan, cycle_last_s=math.nan)
        return out
    e, u = L["err"][m], L["u"][m]
    lo, hi = force_limits(cfg, r.G)
    out.update(rms=float(np.sqrt(np.mean(e**2))), peak=float(np.max(np.abs(e))), mean_err=float(np.mean(e)),
               Fmax=float(u.max()), Fmean=float(u.mean()),
               sat_hi=float(np.mean(r.extra["u_raw"][np.flatnonzero(m)] > hi + 1e-9)),
               sat_lo=float(np.mean(r.extra["u_raw"][np.flatnonzero(m)] < lo - 1e-9)))
    gaps = np.diff(r.steps)
    k = len(gaps)
    out["drift_ms"] = float(np.polyfit(np.arange(k), gaps*1e3, 1)[0]) if k > 12 else math.nan
    out["cycle_first_s"] = float(gaps[min(6, k - 1)]) if k else math.nan
    out["cycle_last_s"] = float(gaps[-1]) if k else math.nan
    return out


def startup_peak(r):
    """Largest |error| from the moment the motor starts until 1.5 s after it is fully on."""
    L = r.L
    g = np.flatnonzero(L["gain"] > 0)
    if len(g) == 0:
        return math.nan
    t0 = L["t"][g[0]]
    m = (L["t"] >= t0) & (L["t"] < t0 + r.cfg.sess.ramp_time + 1.5)
    return float(np.nanmax(np.abs(L["err"][m])))


def phase_bins(r, nb=50, signals=("ref", "meas", "err", "u", "u_ff")):
    L = r.L
    m = settled_mask(r)
    ph = L["phase"][m]
    b = np.minimum((ph*nb).astype(int), nb - 1)
    out = {"x": (np.arange(nb) + 0.5)/nb}
    for s in signals:
        v = L[s][m]
        mean = np.array([v[b == i].mean() if np.any(b == i) else np.nan for i in range(nb)])
        sd = np.array([v[b == i].std() if np.any(b == i) else np.nan for i in range(nb)])
        out[s] = (mean, sd)
    return out


def step_metrics(t, y, y0, y1, t_step, t_end):
    """Rise time 10-90 %, overshoot, settling time (inside +-max(2 % of step, 0.3 deg) for good; the angle is smoothed
    over 0.1 s so that sensor noise does not count), steady-state error = mean over the last 1 s."""
    m = (t >= t_step) & (t < t_end)
    tt, yy = t[m] - t_step, y[m]
    d = y1 - y0
    res = {"step_deg": d}
    if abs(d) < 1e-9 or len(tt) < 10:
        return res
    ys = np.convolve(yy, np.ones(5)/5, mode="same")
    ys[:2], ys[-2:] = yy[:2], yy[-2:]
    frac = (ys - y0)/d
    res["rise_s"] = float(tt[np.argmax(frac >= 0.9)] - tt[np.argmax(frac >= 0.1)]) if np.any(frac >= 0.9) else math.nan
    res["overshoot_pct"] = float(max(0.0, (frac.max() - 1)*100))
    res["overshoot_deg"] = float(max(0.0, (frac.max() - 1)*abs(d)))
    band = max(0.02*abs(d), 0.3)
    out_of = np.flatnonzero(np.abs(ys - y1) > band)
    if len(out_of) == 0:
        res["settle_s"] = 0.0
    elif out_of[-1] >= len(tt) - 3:
        res["settle_s"] = math.nan
    else:
        res["settle_s"] = float(tt[out_of[-1] + 1])
    res["sse_deg"] = float(np.mean(y1 - yy[tt >= tt[-1] - 1.0]))
    return res


def estimate_delay(t, u_cmd, u_meas, max_lag=0.12):
    """Delay between a commanded and a measured force [s]: the lag with the best correlation of the two signals."""
    ok = ~np.isnan(u_cmd) & ~np.isnan(u_meas)
    dt = float(np.median(np.diff(t)))
    a, b = u_cmd[ok] - np.mean(u_cmd[ok]), u_meas[ok] - np.mean(u_meas[ok])
    best, lag = -2, 0
    for k in range(0, int(max_lag/dt) + 1):
        c = np.corrcoef(a[:len(a) - k], b[k:])[0, 1] if k else np.corrcoef(a, b)[0, 1]
        if c > best:
            best, lag = c, k
    return lag*dt


# --- the parts
def part_linear(plt):
    """Theory: static force map, feedforward force needed vs actuator limits, loop transfer function."""
    cfg, G, M = exo_config(), load_gains(), load_gait_model()
    m = ExoModel(G.params, cfg.act.r_pulley)
    lo, hi = force_limits(cfg, G)
    deg = np.linspace(-25, 15, 161)
    Fst = np.array([m.inverse_dynamics(math.radians(d), 0, 0) for d in deg])
    th_rest = float(np.interp(0, Fst[::-1], deg[::-1]))
    th_hi = float(np.interp(hi, Fst[::-1], deg[::-1]))
    RES["static"] = {"F_limits": [lo, hi], "rest_angle_deg": th_rest, "min_angle_deg_at_Fmax": th_hi}
    say(f"STATIC: with the wire slack the foot rests at {th_rest:+.1f} deg; at the force limit ({hi:.1f} N, "
        f"max_torque {cfg.act.max_torque:g} Nm) it can only be held down to {th_hi:+.1f} deg. "
        f"Holdable range {th_hi:+.1f} .. {th_rest:+.1f} deg.")

    ph = np.linspace(0, 1, 400, endpoint=False)
    ff = {}
    for T in (1.1, 0.9):
        for a in (0.3, 0.4, 0.6, 1.0):
            ff[(T, a)] = np.array([m.inverse_dynamics(*(math.radians(x) for x in gait_angle(p, T, M, a, 0))) for p in ph])
    rows = []
    for (T, a), F in ff.items():
        rows.append({"period_s": T, "assist": a, "Fff_min": float(F.min()), "Fff_max": float(F.max()),
                     "pct_above_limit": float(100*np.mean(F > hi)), "pct_below_zero": float(100*np.mean(F < 0))})
    RES["ff_requirement"] = rows
    a_max = None
    for a in np.arange(0.05, 1.001, 0.01):
        F = np.array([m.inverse_dynamics(*(math.radians(x) for x in gait_angle(p, 1.1, M, a, 0))) for p in ph[::4]])
        if F.max() > hi or F.min() < 0:
            a_max = float(a)
            break
    RES["max_assist_no_saturation_T1.1"] = a_max
    say(f"FEEDFORWARD: at a 1.1 s cycle the model-based force first leaves 0..{hi:.1f} N at assist = {a_max:.2f}.")
    for r_ in rows:
        say(f"   T={r_['period_s']:.1f}s assist={r_['assist']:.1f}: Fff {r_['Fff_min']:+6.1f} .. {r_['Fff_max']:5.1f} N, "
            f"{r_['pct_above_limit']:4.1f} % of cycle above limit, {r_['pct_below_zero']:4.1f} % below 0")

    Kp, Ki, Kd, Tf, Td = G.Kp, G.Ki, G.Kd, G.Tf, G.Td
    Jt = m.Jt
    w = np.logspace(-1, 3, 4000)
    s = 1j*w

    def L_of(Jt_=Jt, b=m.b, Keff=G.Keff, c0=G.c0, Td_=Td):
        C = Kp + Ki/s + Kd*s/(Tf*s + 1)
        return C*c0/(Jt_*s**2 + b*s + Keff)*np.exp(-s*Td_)

    def margins(Lw):
        mag, ph_ = np.abs(Lw), np.unwrap(np.angle(Lw))
        i = np.flatnonzero((mag[:-1] > 1) & (mag[1:] <= 1))
        wc = float(np.interp(1, mag[i[0]:i[0] + 2][::-1], w[i[0]:i[0] + 2][::-1])) if len(i) else math.nan
        pm = float(180 + math.degrees(np.interp(wc, w, ph_))) if len(i) else math.nan
        j = np.flatnonzero((ph_[:-1] > -math.pi) & (ph_[1:] <= -math.pi))
        gm = float(-20*math.log10(np.interp(-math.pi, ph_[j[0]:j[0] + 2][::-1], mag[j[0]:j[0] + 2][::-1]))) if len(j) else math.inf
        S = 1/(1 + Lw)
        return {"wc": wc, "PM": pm, "GM_dB": gm, "Ms": float(np.max(np.abs(S))),
                "delay_margin_ms": 1e3*math.radians(pm)/wc if wc == wc else math.nan}

    base = margins(L_of())
    RES["loop_margins"] = base
    say(f"LOOP (linearised at {G.th0:g} deg, design values): crossover {base['wc']:.1f} rad/s (design {G.params.wc:g}), "
        f"phase margin {base['PM']:.0f} deg (design {G.params.PM:g}), gain margin {base['GM_dB']:.1f} dB, "
        f"peak sensitivity Ms {base['Ms']:.2f}, delay margin {base['delay_margin_ms']:.0f} ms (the design assumes {1e3*Td:.0f} ms).")
    variants = {"design": L_of(), "delay +30 ms": L_of(Td_=Td + 0.03), "delay +60 ms": L_of(Td_=Td + 0.06),
                "J x1.3": L_of(Jt_=Jt*1.3), "b x0.4": L_of(b=m.b*0.4), "stiffness x1.5": L_of(Keff=G.Keff*1.5)}
    RES["loop_variants"] = {k: margins(v) for k, v in variants.items()}
    for k, v in RES["loop_variants"].items():
        say(f"   {k:16s} wc {v['wc']:5.1f} rad/s   PM {v['PM']:5.1f} deg   Ms {v['Ms']:.2f}")

    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    ax[0, 0].plot(deg, Fst, "b-", label="force needed to hold the angle")
    ax[0, 0].axhline(hi, color="r", ls="--", label=f"limit {hi:.1f} N (max_torque {cfg.act.max_torque:g} Nm)")
    ax[0, 0].axhline(0, color="k", ls="--", label="0 N (a wire cannot push)")
    ax[0, 0].axvspan(th_hi, th_rest, color="g", alpha=0.12, label="holdable range")
    ax[0, 0].set_xlabel("Ankle angle [deg]  (+ = toes up)")
    ax[0, 0].set_ylabel("Wire force [N]")
    ax[0, 0].set_title("Static force map: which angles can the exo hold?")
    ax[0, 0].legend(fontsize=8)
    ax[0, 0].set_ylim(-30, 70)
    for (T, a), F in ff.items():
        if T == 1.1:
            ax[0, 1].plot(ph, F, label=f"assist {a:.1f}")
    ax[0, 1].axhline(hi, color="r", ls="--")
    ax[0, 1].axhline(0, color="k", ls="--")
    ax[0, 1].set_xlabel("Gait phase")
    ax[0, 1].set_ylabel("Feedforward force [N]")
    ax[0, 1].set_title("Force the model asks for during one 1.1 s step")
    ax[0, 1].legend(fontsize=8)
    for k, v in variants.items():
        ax[1, 0].semilogx(w, 20*np.log10(np.abs(v)), label=k)
        ax[1, 1].semilogx(w, np.degrees(np.unwrap(np.angle(v))), label=k)
    ax[1, 0].axhline(0, color="k", lw=0.8)
    ax[1, 1].axhline(-180, color="k", lw=0.8)
    ax[1, 0].set_ylabel("|L| [dB]")
    ax[1, 1].set_ylabel("Phase [deg]")
    for a_ in ax[1]:
        a_.set_xlabel("Frequency [rad/s]")
        a_.axvline(G.params.wc, color="gray", ls=":")
        a_.legend(fontsize=7)
    ax[1, 0].set_title("Open loop L = C*P*e^(-s*Td)")
    ax[1, 1].set_title(f"Phase margin {base['PM']:.0f} deg at {base['wc']:.1f} rad/s")
    for a_ in ax.flat:
        a_.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT/"fig1_theory_static_ff_loop.png", dpi=140)
    plt.close(fig)


def run_gait(assist=0.6, run_time=60, ki_scale=1.0, patch=None, sync=None, **opt):
    cfg = cfg_with(sess__assist=assist, sess__run_time=run_time, pid__ki_scale=ki_scale)
    for k, v in (sync or {}).items():
        setattr(cfg.sync, k, v)
    return run_sim(cfg, SimOptions(**opt), patch=patch)


def part_gait(plt):
    r = run_gait(0.6)
    L, cfg = r.L, r.cfg
    g = gait_metrics(r)
    g["startup_peak_deg"] = startup_peak(r)
    RES["gait_nominal"] = g
    say("\nGAIT, nominal (assist 0.6 = exo_config default, design-model plant, wearer relaxes after the motor starts)")
    say(f"   steps {g['steps']}, motor fully on {g['t_on_s']:.0f} s, RMS error {g['rms']:.2f} deg (requirement <= {REQ_RMS:g}), "
        f"peak {g['peak']:.2f} deg, mean error {g['mean_err']:+.2f} deg, force max {g['Fmax']:.1f} N, "
        f"time at the upper force limit {100*g['sat_hi']:.1f} %, at 0 N {100*g['sat_lo']:.1f} %")
    say(f"   start-up (motor fades in): largest error {g['startup_peak_deg']:.1f} deg")
    est_log = estimate_delay(L["t"], L["u"], L["m_torque"]*cfg.act.gear/cfg.act.r_pulley)
    tg = np.arange(10.0, 50.0, 0.001)
    u_zoh = L["u"][np.minimum((tg/cfg.Ts).astype(int), len(L["u"]) - 1)]
    est_true = estimate_delay(tg, u_zoh, np.interp(tg, r.truth["t"], r.truth["F"]))
    RES["delay_ms"] = {"set_in_sim": 1e3*cfg.act.delay, "command_to_true_wire_force": 1e3*est_true,
                       "command_to_logged_motor_torque": 1e3*est_log}
    say(f"   delay, commanded force -> force really acting on the foot: {1e3*est_true:.0f} ms (set in sim: {1e3*cfg.act.delay:.0f} ms)")
    say(f"   delay, commanded force -> motor torque as LOGGED in L['m_torque']: {1e3*est_log:.0f} ms (the log reads the reply to "
        "the previous command, so a delay measured from the log is about 40 ms too long)")

    t = L["t"]
    lo, hi = force_limits(cfg, r.G)
    fig, ax = plt.subplots(4, 1, sharex=True, figsize=(12, 10))
    ax[0].plot(t, L["ref"], "r-", lw=1.2, label="Reference (gait curve x assist)")
    ax[0].plot(t, L["meas"], "b-", lw=1.0, label="Measured (fake potentiometer)")
    ax[0].plot(r.truth["t"], np.degrees(r.truth["th"]), "g-", lw=0.6, alpha=0.6, label="True foot angle (sim ground truth)")
    for ts in r.steps:
        ax[0].axvline(ts, color="k", ls=":", lw=0.5)
    ax[0].set_ylabel("Angle [deg]")
    ax[0].legend(loc="lower right", fontsize=8)
    ax[1].plot(t, L["err"], "k-", lw=0.9)
    ax[1].axhline(REQ_RMS, color="r", ls="--", lw=0.8)
    ax[1].axhline(-REQ_RMS, color="r", ls="--", lw=0.8)
    ax[1].set_ylabel("Error ref - meas [deg]")
    ax[1].set_title("dashed = +-2 deg requirement", fontsize=8)
    ax[2].plot(t, L["u"], "b-", lw=1, label="Force sent")
    ax[2].plot(t, L["u_ff"], "g--", lw=1, label="Feedforward part")
    ax[2].plot(t, L["m_torque"]*cfg.act.gear/cfg.act.r_pulley, "k-", lw=0.6, label="Motor-reported torque / r")
    ax[2].axhline(hi, color="r", ls="--", lw=0.8)
    ax[2].axhline(lo, color="r", ls="--", lw=0.8)
    ax[2].set_ylabel("Wire force [N]")
    ax[2].legend(loc="upper right", fontsize=8)
    ax[3].plot(t, L["phase"], "m-", label="Gait phase (tracker)")
    ax[3].plot(t, L["gain"], "k-", label="Motor gain")
    ax[3].plot(r.truth["t"], r.truth["share"], "c-", label="Wearer share (sim)")
    ax[3].set_ylabel("0..1")
    ax[3].set_xlabel("Time [s]")
    ax[3].legend(loc="lower right", fontsize=8)
    for a_ in ax:
        a_.grid(True, alpha=0.3)
    ax[0].set_title("Nominal run: real exo_control loop against the simulated Due / motor / foot")
    fig.tight_layout()
    fig.savefig(OUT/"fig2_gait_overview.png", dpi=140)
    plt.close(fig)

    pb = phase_bins(r)
    x = pb["x"]
    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 9))
    for s_, c_, lab in (("ref", "r", "Reference"), ("meas", "b", "Measured")):
        mean, sd = pb[s_]
        ax[0].plot(x, mean, c_, label=lab)
        ax[0].fill_between(x, mean - sd, mean + sd, color=c_, alpha=0.2)
    ax[0].set_ylabel("Angle [deg]")
    ax[0].legend()
    mean, sd = pb["err"]
    ax[1].plot(x, mean, "k")
    ax[1].fill_between(x, mean - sd, mean + sd, color="k", alpha=0.2)
    ax[1].axhline(0, color="gray", lw=0.8)
    ax[1].set_ylabel("Error ref - meas [deg]")
    ax[1].set_title("Error by gait phase (mean +- SD over all cycles): where is the tracking worst?", fontsize=9)
    for s_, c_, lab in (("u", "b", "Force sent"), ("u_ff", "g", "Feedforward")):
        mean, sd = pb[s_]
        ax[2].plot(x, mean, c_, label=lab)
        ax[2].fill_between(x, mean - sd, mean + sd, color=c_, alpha=0.2)
    ax[2].axhline(hi, color="r", ls="--")
    ax[2].axhline(lo, color="r", ls="--")
    ax[2].set_ylabel("Wire force [N]")
    ax[2].set_xlabel("Gait phase (0 = heel strike)")
    ax[2].legend()
    for a_ in ax:
        a_.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT/"fig3_gait_by_phase.png", dpi=140)
    plt.close(fig)
    j = int(np.nanargmax(np.abs(pb["err"][0])))
    RES["gait_worst_phase"] = {"phase": float(x[j]), "mean_err_deg": float(pb["err"][0][j])}
    say(f"   worst phase: {x[j]:.2f} of the cycle, mean error {pb['err'][0][j]:+.2f} deg")
    u_raw = r.extra["u_raw"]
    jumps = [u_raw[int(round(td/cfg.Ts))] - u_raw[int(round(td/cfg.Ts)) - 1] for td in r.detect[8:]
             if 2 < int(round(td/cfg.Ts)) < len(u_raw) - 2]
    if jumps:
        normal = float(np.mean(np.abs(np.diff(u_raw[200:2000]))))
        RES["integrator_reset_force_jump_N"] = {"mean_abs": float(np.mean(np.abs(jumps))), "max_abs": float(np.max(np.abs(jumps))),
                                                "normal_sample_change": normal}
        say(f"   force jump in the sample where a new step is detected (integrator reset): mean |dF| {np.mean(np.abs(jumps)):.1f} N, "
            f"max {np.max(np.abs(jumps)):.1f} N (normal sample-to-sample change {normal:.1f} N)")
    return r


def part_assist(plt):
    rows = []
    say("\nASSIST SWEEP (60 s each)")
    for a in (0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
        r = run_gait(a)
        g = gait_metrics(r)
        g["assist"] = a
        rows.append(g)
        say(f"   assist {a:.2f}: RMS {g['rms']:.2f}  peak {g['peak']:.2f} deg  Fmax {g['Fmax']:.1f} N  at-limit {100*g['sat_hi']:.1f} %  "
            f"at-zero {100*g['sat_lo']:.1f} %  cycle {g['cycle_first_s']:.2f}->{g['cycle_last_s']:.2f} s")
    RES["assist_sweep"] = rows
    A = [g["assist"] for g in rows]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    ax[0].plot(A, [g["rms"] for g in rows], "o-", label="RMS")
    ax[0].plot(A, [g["peak"] for g in rows], "s-", label="peak")
    ax[0].axhline(REQ_RMS, color="r", ls="--", label="requirement 2 deg")
    ax[0].set_xlabel("assist")
    ax[0].set_ylabel("Tracking error [deg]")
    ax[0].legend()
    ax[1].plot(A, [100*g["sat_hi"] for g in rows], "o-", label="force at upper limit")
    ax[1].plot(A, [100*g["sat_lo"] for g in rows], "s-", label="force clamped at 0 N")
    ax[1].set_xlabel("assist")
    ax[1].set_ylabel("% of the time")
    ax[1].legend()
    ax[1].set_title("Actuator saturation")
    ax[2].plot(A, [g["cycle_last_s"] for g in rows], "o-", label="last detected cycle")
    ax[2].axhline(1.1, color="k", ls=":", label="true wearer cycle 1.1 s")
    ax[2].set_xlabel("assist")
    ax[2].set_ylabel("Cycle time after 60 s [s]")
    ax[2].legend()
    ax[2].set_title("Step tracker (wearer relaxed after start)")
    for a_ in ax:
        a_.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT/"fig4_assist_sweep.png", dpi=140)
    plt.close(fig)


HOLD = [(0, 0.0), (6, -5.0), (11, 3.0), (16, -10.0), (21, -3.0)]


def hold_run(ki_scale=1.0, **opt):
    cfg = cfg_with(sess__run_time=32, pid__ki_scale=ki_scale)
    return run_sim(cfg, SimOptions(start="rest", wearer_idle=0.0, **opt), setpoint=HOLD)


def part_hold(plt):
    say("\nHOLD-ANGLE TESTS (constant reference; foot starts at its rest angle; steps at 6, 11, 16, 21 s; torque disturbance 26-29 s)")
    r = hold_run(disturbances=((26.0, 29.0, -0.6),))
    L, cfg = r.L, r.cfg
    t = L["t"]
    lo, hi = force_limits(cfg, r.G)
    model = ExoModel(r.G.params, cfg.act.r_pulley)
    # start-up
    m0 = t < 6
    ys = L["meas"][m0]
    out0 = np.flatnonzero(np.abs(L["err"][m0]) > 0.3)
    RES["hold_startup"] = {"start_angle_deg": float(ys[0]), "peak_abs_err_deg": float(np.max(np.abs(L["err"][m0]))),
                           "settled_s": float(t[out0[-1]] + cfg.Ts) if len(out0) else 0.0}
    say(f"   start-up: foot at {ys[0]:+.1f} deg, reference 0, motor fades in over {cfg.sess.ramp_time:g} s: peak error "
        f"{RES['hold_startup']['peak_abs_err_deg']:.1f} deg, inside +-0.3 deg after {RES['hold_startup']['settled_s']:.1f} s")
    segs = [(6, -5.0, 11), (11, 3.0, 16), (16, -10.0, 21), (21, -3.0, 26)]
    rows = []
    for ts, y1, tend in segs:
        y0m = float(np.mean(L["meas"][(t >= ts - 0.5) & (t < ts)]))
        res = step_metrics(t, L["meas"], y0m, y1, ts, tend)
        res["to_deg"] = y1
        res["F_needed_static_N"] = float(model.inverse_dynamics(math.radians(y1), 0, 0))
        rows.append(res)
        flag = "  <- needs more force than the limit" if res["F_needed_static_N"] > hi else ""
        say(f"   step to {y1:+5.1f} deg (from {y0m:+.1f}): rise {res.get('rise_s', math.nan):.2f} s, overshoot {res.get('overshoot_deg', math.nan):.2f} deg "
            f"({res.get('overshoot_pct', math.nan):.0f} %), settling {res.get('settle_s', math.nan):.2f} s, steady-state error "
            f"{res.get('sse_deg', math.nan):+.2f} deg (static force needed {res['F_needed_static_N']:.1f} N){flag}")
    RES["hold_steps"] = rows
    ed = L["err"][(t >= 26) & (t < 29)]
    e_late = L["err"][(t >= 28) & (t < 29)]
    e_back = L["err"][(t >= 31) & (t < 32)]
    ts_ = (t >= 26) & (t < 29)
    k_rec = np.flatnonzero(np.abs(L["err"][ts_]) > 0.3)
    RES["disturbance"] = {"peak_err_deg": float(np.max(np.abs(ed))), "err_after_2s": float(np.mean(e_late)),
                          "err_after_removed": float(np.mean(e_back)),
                          "recovery_s": float(t[ts_][k_rec[-1]] - 26) if len(k_rec) else 0.0}
    say(f"   -0.6 Nm toes-down torque step: peak error {np.max(np.abs(ed)):.2f} deg, back inside +-0.3 deg after "
        f"{RES['disturbance']['recovery_s']:.2f} s, error after 2 s {np.mean(e_late):+.3f} deg, after it is removed {np.mean(e_back):+.3f} deg")
    RES["antiwindup_max_int_err"] = float(np.max(np.abs(r.extra["int_err"])))
    say(f"   during the infeasible -10 deg hold the integrator stays bounded: max |int_err| = {RES['antiwindup_max_int_err']:.3f} rad s (anti-windup)")

    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(12, 9))
    ax[0].plot(t, L["ref"], "r-", label="Reference")
    ax[0].plot(t, L["meas"], "b-", label="Measured")
    ax[0].set_ylabel("Angle [deg]")
    ax[0].legend(loc="lower left")
    ax[1].plot(t, L["u"], "b-", label="Force sent")
    ax[1].plot(t, L["u_ff"], "g--", label="Feedforward part")
    ax[1].axhline(hi, color="r", ls="--", lw=0.8, label=f"limit {hi:.1f} N")
    ax[1].axhline(lo, color="r", ls="--", lw=0.8)
    ax[1].set_ylabel("Wire force [N]")
    ax[1].legend(loc="upper left", fontsize=8)
    ax[2].plot(t, L["err"], "k-")
    ax[2].axhline(0, color="gray", lw=0.8)
    ax[2].set_ylabel("Error [deg]")
    ax[2].set_xlabel("Time [s]")
    ax[2].axvspan(26, 29, color="orange", alpha=0.2, label="external torque -0.6 Nm")
    ax[2].legend(loc="lower left", fontsize=8)
    ax[0].axvspan(16, 21, color="r", alpha=0.07)
    ax[0].text(18.5, 2, "-10 deg needs more\nforce than the limit", ha="center", fontsize=8, color="r")
    for a_ in ax:
        a_.grid(True, alpha=0.3)
    ax[0].set_title("Hold-angle tests: step response, steady-state error, saturation and disturbance rejection")
    fig.tight_layout()
    fig.savefig(OUT/"fig5_hold_tests.png", dpi=140)
    plt.close(fig)

    say("\nSTEADY-STATE ERROR vs. integrator (reference held at -3 deg, mean over 22-26 s)")
    cases = {"model exact": {}, "spring preload +3 mm": {"L0_shift_mm": 3.0}, "spring preload -3 mm": {"L0_shift_mm": -3.0},
             "stiffness x1.3": {"k_scale": 1.3}, "friction 0.3 Nm": {"friction": 0.3}}
    tab = {}
    for name, kw in cases.items():
        row = {}
        for ks in (1.0, 0.0):
            rr = hold_run(ki_scale=ks, **kw)
            tt = rr.L["t"]
            row[f"ki_scale={ks:g}"] = float(np.mean(rr.L["err"][(tt >= 22) & (tt < 26)]))
        tab[name] = row
        say(f"   {name:22s} with integrator: {row['ki_scale=1']:+.3f} deg    without integrator (Ki=0): {row['ki_scale=0']:+.3f} deg")
    RES["sse_integrator"] = tab
    fig, ax = plt.subplots(figsize=(9, 4.5))
    names = list(tab)
    xx = np.arange(len(names))
    ax.bar(xx - 0.2, [tab[n]["ki_scale=1"] for n in names], 0.4, label="PI (as designed)")
    ax.bar(xx + 0.2, [tab[n]["ki_scale=0"] for n in names], 0.4, label="Ki = 0 (P + feedforward only)")
    ax.set_xticks(xx)
    ax.set_xticklabels(names, rotation=15, fontsize=8)
    ax.set_ylabel("Steady-state error at -3 deg [deg]")
    ax.axhline(0, color="k", lw=0.8)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_title("What the integrator buys: steady-state error when the model is wrong")
    fig.tight_layout()
    fig.savefig(OUT/"fig6_steady_state_error.png", dpi=140)
    plt.close(fig)


def part_sens(plt):
    say("\nSENSITIVITY: true plant differs from the design model (gait, assist 0.4 so that saturation does not dominate; 40 s)")
    cases = [("baseline", {}),
             ("J x0.7", {"J_scale": 0.7}), ("J x1.3", {"J_scale": 1.3}),
             ("b x0.4", {"b_scale": 0.4}), ("b x2", {"b_scale": 2.0}),
             ("k x0.7", {"k_scale": 0.7}), ("k x1.3", {"k_scale": 1.3}),
             ("spring ks x0.9", {"ks_scale": 0.9}), ("spring ks x1.1", {"ks_scale": 1.1}),
             ("preload -3 mm", {"L0_shift_mm": -3.0}), ("preload +3 mm", {"L0_shift_mm": 3.0}),
             ("J_motor 0.002", {"J_motor": 0.002}), ("friction 0.3 Nm", {"friction": 0.3}),
             ("motor torque lag 20 ms", {"torque_lag": 0.02}),
             ("pot noise 0.3 deg", {"enc_noise_deg": 0.3}), ("delay jitter +-10 ms", {"delay_jitter": 0.01})]
    rows = []
    for name, kw in cases:
        r = run_gait(0.4, run_time=40, **kw)
        g = gait_metrics(r)
        g["name"] = name
        rows.append(g)
        say(f"   {name:24s} RMS {g['rms']:.2f}  peak {g['peak']:.2f} deg  mean err {g['mean_err']:+.2f}  Fmax {g['Fmax']:.1f} N")
    RES["sensitivity"] = rows
    fig, ax = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    y = np.arange(len(rows))[::-1]
    ax[0].barh(y, [g["rms"] for g in rows])
    ax[0].axvline(REQ_RMS, color="r", ls="--", label="requirement 2 deg")
    ax[0].axvline(rows[0]["rms"], color="k", lw=0.8)
    ax[0].set_yticks(y)
    ax[0].set_yticklabels([g["name"] for g in rows])
    ax[0].set_xlabel("RMS error [deg]")
    ax[0].legend()
    ax[1].barh(y, [g["peak"] for g in rows], color="C1")
    ax[1].axvline(rows[0]["peak"], color="k", lw=0.8)
    ax[1].set_xlabel("Peak error [deg]")
    for a_ in ax:
        a_.grid(True, axis="x", alpha=0.3)
    fig.suptitle("Robustness: tracking error when the real foot differs from the model (b measured = 1.05; placeholders: J_motor, xpre)")
    fig.tight_layout()
    fig.savefig(OUT/"fig7_sensitivity.png", dpi=140)
    plt.close(fig)


def part_delay(plt):
    say("\nDELAY SWEEP: true command-to-force delay vs. oscillation while holding -3 deg (design delay 20 ms)")
    rows = []
    for d_ms in (20, 40, 60, 80, 100, 120, 150, 200):
        r = hold_run(delay=d_ms/1e3)
        t = r.L["t"]
        seg = (t >= 22) & (t < 26)
        osc = float(np.std(r.L["meas"][seg] - np.mean(r.L["meas"][seg])))
        rows.append({"delay_ms": d_ms, "osc_sd_deg": osc})
        say(f"   delay {d_ms:3d} ms: angle oscillation (SD) while holding {osc:.3f} deg" + ("   (sensor noise only is ~0.07)" if d_ms == 20 else ""))
    RES["delay_sweep"] = rows
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.semilogy([r["delay_ms"] for r in rows], [max(r["osc_sd_deg"], 1e-3) for r in rows], "o-")
    ax.axvline(20, color="g", ls=":", label="design delay")
    ax.set_xlabel("Actual command-to-force delay [ms]")
    ax.set_ylabel("Angle oscillation while holding [deg SD]")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    ax.set_title("When does the loop start to oscillate?")
    fig.tight_layout()
    fig.savefig(OUT/"fig8_delay_sweep.png", dpi=140)
    plt.close(fig)


def part_cadence(plt):
    say("\nCADENCE TRACKING: the wearer keeps walking (full strength) and slows from 1.1 s to 1.4 s per step between 15 and 25 s; assist 0.6")
    cad = ((0.0, 1.1), (15.0, 1.1), (25.0, 1.4), (60.0, 1.4))
    cad_fast = ((0.0, 0.9), (60.0, 0.9))
    cases = [("min_period 0.6 (exo_config), slowing", cad, 0.6), ("min_period 0.8, slowing", cad, 0.8),
             ("min_period 0.6, fast 0.9 s", cad_fast, 0.6), ("min_period 0.8, fast 0.9 s", cad_fast, 0.8),
             ("min_period 0.6, steady 1.1 s", ((0.0, 1.1), (60.0, 1.1)), 0.6), ("min_period 0.8, steady 1.1 s", ((0.0, 1.1), (60.0, 1.1)), 0.8)]
    res = {}
    fig, ax = plt.subplots(2, 1, figsize=(11, 7))
    for name, cd, mp in cases:
        r = run_gait(0.6, run_time=60, wearer_final=1.0, cadence=cd, sync={"min_period": mp})
        g = np.diff(r.steps)
        mid = r.steps[1:]
        T = np.interp(mid, [p[0] for p in cd], [p[1] for p in cd])
        ok = np.abs(g - T) < 0.15*T
        late = mid > 35
        res[name] = {"steps": int(len(r.steps)), "gaps_within_15pct": float(100*ok.mean()),
                     "gaps_within_15pct_after_35s": float(100*ok[late].mean()) if late.any() else math.nan,
                     }
        say(f"   {name:42s} steps {len(r.steps):3d}, detected cycle times within 15 % of the wearer's: {100*ok.mean():3.0f} % (after 35 s: "
            f"{100*ok[late].mean() if late.any() else float('nan'):3.0f} %)")
        if cd is cad:
            ax[0].plot(mid, g, "o-", ms=3, label=name)
    ax[0].plot([p[0] for p in cad], [p[1] for p in cad], "k--", label="true wearer cycle")
    ax[0].set_xlabel("Time [s]")
    ax[0].set_ylabel("Time between detected steps [s]")
    ax[0].legend(fontsize=8)
    ax[0].grid(True, alpha=0.3)
    ax[0].set_title("Does the step detector follow the wearer when they slow down?  (gap of 0.6-0.8 s = false step)")
    names = list(res)
    ax[1].barh(range(len(names))[::-1], [res[n]["gaps_within_15pct"] for n in names])
    ax[1].set_yticks(range(len(names))[::-1])
    ax[1].set_yticklabels(names, fontsize=8)
    ax[1].set_xlabel("Detected cycle times within 15 % of the true wearer cycle [%]")
    ax[1].grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT/"fig9_cadence_tracking.png", dpi=140)
    plt.close(fig)
    RES["cadence"] = res


def part_faults(plt):
    say("\nFAULT INJECTION (do the safety stops fire?)  fault at 20 s, motor fully on, assist 0.4")
    cases = [("pot wire cut (no values)", {"enc_dropout": 20.0}),
             ("pot wiper loose / at end stop", {"enc_end": 20.0}),
             ("pot slips on shaft by +70 deg", {"enc_offset": (20.0, 70.0)}),
             ("pot freezes (stuck value)", {"enc_stuck": (20.0, 2048)}),
             ("motor reports overcurrent fault", {"motor_fault": (20.0, 1)}),
             ("motor overtemperature 75 degC", {"motor_temp": (20.0, 75.0)}),
             ("CAN dead (no motor replies)", {"motor_silent": 20.0}),
             ("program stalls for 0.6 s", {"stall": (20.0, 0.6)}),
             ("USB cable pulled", {"usb_loss": 20.0})]
    rows = []
    fig, axs = plt.subplots(3, 3, figsize=(15, 10))
    for (name, f), ax in zip(cases, axs.flat):
        r = run_sim(cfg_with(sess__assist=0.4, sess__run_time=40), SimOptions(faults=f))
        L, tr = r.L, r.truth
        stopped = r.stop_msg != ""
        t_fault = 20.0
        post = tr["t"] > t_fault
        on_idx = np.flatnonzero(post & (tr["F"] >= 0.5))
        t_off = None
        if len(on_idx) and tr["t"][on_idx[-1]] < tr["t"][-1] - 0.05:
            t_off = float(tr["t"][on_idx[-1]])
        row = {"fault": name, "program_stopped": stopped, "stop_msg": r.stop_msg,
               "program_stop_ms_after_fault": 1e3*(r.t_prog_end - t_fault) if stopped else None,
               "force_off_ms_after_fault": 1e3*(t_off - t_fault) if t_off is not None else None,
               "events": [e[1] for e in r.bridge.events]}
        rows.append(row)
        ps = f"{row['program_stop_ms_after_fault']:4.0f} ms" if stopped else "  never"
        fo = f"{row['force_off_ms_after_fault']:4.0f} ms" if t_off is not None else "  never"
        say(f"   {name:32s} program stops: {ps}   wire force permanently off: {fo}   [{r.stop_msg[:70]}{' | ' + '; '.join(row['events']) if row['events'] else ''}]")
        ax.plot(tr["t"], np.degrees(tr["th"]), "g-", lw=0.7, label="true foot angle")
        ax.plot(L["t"], L["meas"], "b-", lw=0.7, label="measured")
        ax2 = ax.twinx()
        ax2.plot(tr["t"], tr["F"], "r-", lw=0.8)
        ax2.set_ylim(-2, 40)
        ax.axvline(t_fault, color="k", ls="--", lw=0.8)
        if stopped:
            ax.axvline(r.t_prog_end, color="orange", lw=1.2)
        ax.set_xlim(17, 23.5)
        ax.set_ylim(-30, 30)
        ax.set_title(name, fontsize=9)
        ax.grid(True, alpha=0.3)
    axs[0, 0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Fault injection: black dashed = fault, orange = program stops the motor, red = real force on the foot (right axis)")
    fig.tight_layout()
    fig.savefig(OUT/"fig10_fault_injection.png", dpi=140)
    plt.close(fig)
    RES["faults"] = rows


def part_drift(plt):
    """Cadence drift when the exo drives the foot, and a 'what if' with compensated detection lag."""
    say("\nSTEP-TRACKER DRIFT (the wearer relaxes after the motor starts, so the exo's own motion is what the detector sees)")

    def comp(ms):
        def f(ctl):
            orig = ctl.tracker._on_step
            ctl.tracker._on_step = lambda tv: orig(tv - ms/1e3)
        return f
    fig, ax = plt.subplots(figsize=(9, 4.5))
    out = {}
    for a in (0.3, 0.4, 0.6):
        r = run_gait(a)
        ax.plot(np.diff(r.steps), "o-", ms=3, label=f"assist {a}")
        out[f"assist {a}"] = gait_metrics(r)["drift_ms"]
    r = run_gait(0.6, wearer_final=1.0)
    ax.plot(np.diff(r.steps), "k--", label="assist 0.6, wearer keeps walking")
    out["assist 0.6, wearer keeps walking"] = gait_metrics(r)["drift_ms"]
    for ms in (20, 40):
        r = run_gait(0.4, patch=comp(ms))
        ax.plot(np.diff(r.steps), "s-", ms=3, label=f"what-if: assist 0.4 + {ms} ms detection-lag compensation")
        out[f"what-if comp {ms} ms"] = gait_metrics(r)["drift_ms"]
    ax.axhline(1.1, color="gray", ls=":", label="true wearer cycle 1.1 s")
    ax.set_xlabel("Step number")
    ax.set_ylabel("Time between detected steps [s]")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_title("The exo's own motion is what the step detector sees")
    fig.tight_layout()
    fig.savefig(OUT/"fig11_tracker_drift.png", dpi=140)
    plt.close(fig)
    RES["tracker_drift_ms_per_step"] = out
    for k, v in out.items():
        say(f"   {k:42s} cycle time drift {v:+5.1f} ms per step")


PARTS = {"linear": part_linear, "gait": part_gait, "assist": part_assist, "hold": part_hold, "sens": part_sens,
         "delay": part_delay, "cadence": part_cadence, "faults": part_faults, "drift": part_drift}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(PARTS), help="only these parts")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    say(ASSUMPTIONS + "\n")
    for name, fn in PARTS.items():
        if a.only is None or name in a.only:
            fn(plt)
    (OUT/"results.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
    (OUT/"results.json").write_text(json.dumps(clean(RES), indent=1))
    print(f"\nWritten to {OUT}")


if __name__ == "__main__":
    main()
