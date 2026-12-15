"""The main loop of the exo, in the version the simulation was made with. exo/sim.py calls run() with
simulated hardware. To run the exo itself, use exo_control.py in the main folder.
    F = gain*(F_feedforward + Kp*e + Ki*int(e) - Kd*dtheta)
"""
import gc
import math
import signal
import sys
import time
import traceback

from exo import ExoError
from exo.controller import ExoController
from exo.files import load_encoder_cal, load_gait_model, load_gains
from exo.hardware import ExoHardware
from exo.runlog import RunLog
from exo.timing import wait_until
from exo_config import exo_config


def main():
    cfg = exo_config()
    G = load_gains()
    ctl = ExoController(cfg, G, load_gait_model())
    cal = load_encoder_cal()
    print(f"[pid] Kp = {ctl.Kp:.4g} N/rad, Ki = {ctl.Ki:.4g}, Kd = {ctl.Kd:.4g}, F0 = {G.F0:.3g} N")
    if not cal.scale_measured:
        print("WARNING: the angle scale of the potentiometer is not measured, it comes from pot_deg in "
              "exo_config.py. Calibrate with the phone angle in step 2 of calibrate_encoder.py.", file=sys.stderr)

    log = RunLog(cfg, ctl)
    try:
        log.hw = ExoHardware(cfg, G, cal)
        run(cfg, log.hw, ctl, log)
    finally:
        log.finish()


def run(cfg, hw, ctl, log):
    st = ctl.tracker
    t0 = time.perf_counter()
    theta, ok = hw.read_angle()
    while not ok:
        if time.perf_counter() - t0 > 2:
            raise ExoError("No potentiometer data within 2 s")
        time.sleep(0.01)
        theta, ok = hw.read_angle()
    print(f"Start angle {theta:+.1f} deg. Running {cfg.sess.run_time:.0f} s "
          "(Ctrl+C stops early, results are still saved).")
    print(f"Start walking. The motor stays slack until it has seen {cfg.sync.learn_steps} steps.")

    L = log.L
    t_start = time.perf_counter()
    t_last = 0.0
    gc.disable()                                    # no garbage-collector pauses inside the 20 ms loop
    try:
        for k in range(len(L["t"])):
            t = k*cfg.Ts
            wait_until(t_start, t)
            t_real = time.perf_counter() - t_start

            theta, ok = hw.read_angle()
            if ok:
                t_last = time.perf_counter() - t_start
            elif time.perf_counter() - t_start - t_last > cfg.max_silent_time:
                raise ExoError(f"Potentiometer silent for {time.perf_counter() - t_start - t_last:.2f} s")
            if hw.at_end:
                raise ExoError(f"Potentiometer at the end of its range (reads {hw.raw:.0f} of 0..{cfg.enc.max - 1}): "
                               "a wire loose, or the pot turned past its end stop?")
            if theta < cfg.angle_min or theta > cfg.angle_max:
                raise ExoError(f"Ankle angle {theta:+.1f} deg: potentiometer slipped or broken?")

            u = ctl.update(t, theta)
            u_sat = hw.set_force(u)
            ctl.applied(u, u_sat)
            if ctl.new_step:
                print(f"step {st.steps}  (cycle {st.period:.2f} s)")

            fb = hw.motor_feedback()
            L["t"][k] = t
            L["ref"][k] = ctl.ref if st.ready else math.nan
            L["meas"][k] = theta
            L["err"][k] = ctl.ref - theta if st.ready else math.nan
            L["u"][k] = u_sat
            L["u_ff"][k] = ctl.gain*ctl.u_ff
            L["gain"][k] = ctl.gain
            L["phase"][k] = st.phase
            L["period"][k] = st.period
            L["t_real"][k] = t_real
            L["m_torque"][k] = fb.torque
            L["m_speed"][k] = fb.speed
            L["m_temp"][k] = fb.temp
            log.n = k + 1
    except ExoError as e:
        log.stop_msg = str(e)
    except Exception as e:
        traceback.print_exc()
        log.stop_msg = f"{type(e).__name__}: {e}"
    finally:
        gc.enable()
    log.done = True


def _stop_on_signal(signum, frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _stop_on_signal)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, _stop_on_signal)      # SSH connection lost: stop cleanly and save
    try:
        main()
    except ExoError as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
