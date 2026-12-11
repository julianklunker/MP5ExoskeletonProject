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
from exo_config import exo_config


def main():
    cfg = exo_config()
    G = load_gains()
    M = load_gait_model()
    cal = load_encoder_cal()
    ctl = ExoController(cfg, G, M)
    print(f"Mode: {cfg.mode}, gait recorded {M.recorded}")
    zero, sign, dpc = M.cal
    if abs(zero - cal.zero_count) > 1 or sign != cal.sign or abs(dpc/cal.deg_per_count - 1) > 0.01:
        print("Warning: the gait was recorded with an old calibration, record it again", file=sys.stderr)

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
            raise ExoError("No data from the potentiometer")
        time.sleep(0.01)
        theta, ok = hw.read_angle()
    print(f"Angle {theta:+.1f} deg. Running for {cfg.sess.run_time} s, start walking")

    L = log.L
    t_start = time.perf_counter()
    t_last = 0.0
    gc.disable()        # no garbage collector pauses in the loop
    try:
        for k in range(len(L["t"])):
            t = k*cfg.Ts
            wait_until(t_start, t)
            t_real = time.perf_counter() - t_start

            theta, ok = hw.read_angle()
            if ok:
                t_last = time.perf_counter() - t_start
            elif time.perf_counter() - t_start - t_last > cfg.max_silent_time:
                raise ExoError("Potentiometer stopped sending")
            if hw.at_end:
                raise ExoError(f"Potentiometer at its end ({hw.raw:.0f}), loose wire?")
            if theta < cfg.angle_min or theta > cfg.angle_max:
                raise ExoError(f"Ankle angle {theta:+.1f} deg, potentiometer slipped?")

            u = ctl.update(t, theta)
            u_sat = hw.set_force(u)
            ctl.applied(u, u_sat)
            if ctl.new_step:
                print(f"step {len(st.step_times)}  ({st.period:.2f} s)")

            speed, torque, temp = hw.motor_feedback()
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
            L["m_torque"][k] = torque
            L["m_speed"][k] = speed
            L["m_temp"][k] = temp
            log.n = k + 1
    except ExoError as e:
        log.stop_msg = str(e)
    except Exception as e:
        traceback.print_exc()
        log.stop_msg = f"{type(e).__name__}: {e}"
    finally:
        gc.enable()
    log.done = True


def wait_until(t_start, t):
    # sleep, then busy-wait the last 2 ms
    dt = t - (time.perf_counter() - t_start)
    if dt > 0.003:
        time.sleep(dt - 0.002)
    while time.perf_counter() - t_start < t:
        pass


def interrupt(signum, frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, interrupt)     # ssh connection lost
    try:
        main()
    except ExoError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
