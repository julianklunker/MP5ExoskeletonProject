"""One simulated run of the exo, without any hardware (no Arduino, motor or foot):   python3 exo_sim.py

The control program (exo_control.run, controller, step tracker, CAN frames) runs against a simulated
potentiometer, CyberGear and foot (exo/sim.py). A 60 s run takes about a second. The result is saved in
runs/sim_<date>_<time>.mat / .csv / .png, in the same format as a real run.

Examples
    python3 exo_sim.py                                  walking, settings from exo_config.py
    python3 exo_sim.py --assist 0.4 --time 40
    python3 exo_sim.py --wearer 0.5                     the wearer keeps walking at half strength (more realistic)
    python3 exo_sim.py --hold 0:0 5:-5 10:3             hold-angle test: angle [deg] changes at the given times [s]
    python3 exo_sim.py --b-scale 0.4 --delay 0.06       the real foot differs from the model (damping x0.4, 60 ms delay)
    python3 exo_sim.py --fault enc_dropout=20           potentiometer wire cut at 20 s  (see --list-faults)
    python3 exo_sim.py --no-show                        do not open the plot window

All the plots for the report:   python3 sim_report.py
"""
import argparse
import sys

import numpy as np

from exo import ExoError
from exo.files import new_run_base, save_mat
from exo.runlog import print_summary, plot_run, write_csv
from exo.sim import FAULTS_DOC, SimOptions, run_sim
from exo_config import exo_config


def parse_fault(text):
    name, _, val = text.partition("=")
    if name not in FAULTS_DOC:
        raise SystemExit(f"Unknown fault '{name}'. Choose from: {', '.join(FAULTS_DOC)}")
    nums = [float(v) for v in val.split(",")] if val else []
    if not nums:
        raise SystemExit(f"fault {name} needs a value, e.g. {name}=20  (see --list-faults)")
    return name, nums[0] if len(nums) == 1 else tuple(nums)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--time", type=float, help="run time [s] (default: cfg.sess.run_time)")
    ap.add_argument("--assist", type=float, help="assist 0..1 (default: exo_config.py)")
    ap.add_argument("--seed", type=int, default=1, help="random seed for the noise")
    ap.add_argument("--wearer", type=float, default=0.0, help="share of the walking torque the wearer keeps after the "
                    "motor has started: 0 = the exo does all the work (default), 1 = full")
    ap.add_argument("--cadence", type=float, default=1.1, help="wearer's gait cycle [s]")
    ap.add_argument("--hold", nargs="+", metavar="T:DEG", help="hold-angle test instead of walking, e.g. 0:0 5:-5 10:3")
    ap.add_argument("--J-scale", type=float, default=1.0)
    ap.add_argument("--b-scale", type=float, default=1.0, help="true damping / model damping")
    ap.add_argument("--k-scale", type=float, default=1.0)
    ap.add_argument("--ks-scale", type=float, default=1.0)
    ap.add_argument("--preload-mm", type=float, default=0.0, help="spring free-length error [mm]")
    ap.add_argument("--friction", type=float, default=0.0, help="Coulomb friction [Nm]")
    ap.add_argument("--delay", type=float, help="true command-to-force delay [s] (design: cfg.act.delay)")
    ap.add_argument("--noise", type=float, default=0.06, help="potentiometer noise [deg RMS]")
    ap.add_argument("--fault", action="append", default=[], metavar="NAME=T[,V]", help="inject a fault (--list-faults)")
    ap.add_argument("--list-faults", action="store_true")
    ap.add_argument("--no-show", action="store_true", help="only save the png, do not open a window")
    a = ap.parse_args()

    if a.list_faults:
        for k, v in FAULTS_DOC.items():
            print(f"  {k:13s} {v}")
        return

    cfg = exo_config()
    if a.time:
        cfg.sess.run_time = a.time
    if a.assist is not None:
        cfg.sess.assist = a.assist
    setpoint = None
    if a.hold:
        setpoint = sorted((float(p.split(":")[0]), float(p.split(":")[1])) for p in a.hold)
    o = SimOptions(seed=a.seed, wearer_final=a.wearer, cadence=((0.0, a.cadence),), J_scale=a.J_scale, b_scale=a.b_scale,
                   k_scale=a.k_scale, ks_scale=a.ks_scale, L0_shift_mm=a.preload_mm, friction=a.friction, delay=a.delay,
                   enc_noise_deg=a.noise, faults=dict(parse_fault(f) for f in a.fault),
                   start="rest" if setpoint else "wearer", wearer_idle=0.0 if setpoint else 1.0)

    print(f"Simulating {cfg.sess.run_time:g} s ({'hold-angle test' if setpoint else 'walking'}, assist {cfg.sess.assist:g}) ...")
    r = run_sim(cfg, o, setpoint=setpoint, quiet=False)
    if r.stop_msg:
        print(f"\nSTOPPED after {r.n*cfg.Ts:.1f} s: {r.stop_msg}")
    if r.bridge.events:
        for t, txt in r.bridge.events:
            print(f"  [{t:6.2f} s] {txt}")
    if r.n < 2:
        raise ExoError("The run was too short to save.")
    print_summary(r.L, len(r.steps), cfg)

    base = new_run_base("sim")
    tr = r.truth
    save_mat(f"{base}.mat", {"L": r.L, "steps": r.steps, "truth_t": tr["t"], "truth_theta_deg": np.degrees(tr["th"]),
                             "truth_force": tr["F"], "settings": {"assist": cfg.sess.assist, "stop_msg": r.stop_msg,
                                                                  "Kp": r.ctl.Kp, "Ki": r.ctl.Ki, "Kd": r.ctl.Kd}})
    write_csv(r.L, f"{base}.csv")
    print(f"Saved {base}.mat / .csv")
    plot_run(r.L, r.steps, cfg, png=f"{base}.png", show=not a.no_show)


if __name__ == "__main__":
    try:
        main()
    except ExoError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
