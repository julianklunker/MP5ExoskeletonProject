from types import SimpleNamespace as Group


def exo_config():
    cfg = Group()

    cfg.mode = "tracking"           # "tracking" (gait training) or "pushoff" (walking assistance)
    cfg.Ts = 0.02                   # [s]

    cfg.sess = Group(
        run_time=20,                # [s]
        assist=1,                   # scales the gait curve
        offset=0,                   # [deg] shifts the gait curve
        ramp_time=3,                # [s] fade in after the first steps
    )

    # pushoff mode: force pulse, times in % of the step
    cfg.pushoff = Group(peak_force=60, start=30, peak=47, end=57)

    # tracking mode: feedforward off from toe-off until just after landing [% of the step]
    cfg.ff_off = (56, 110)

    cfg.sync = Group(
        learn_steps=3,
        min_swing=6,                # [deg]
        hyst=3,                     # [deg]
        min_period=0.6,             # [s]
        max_period=3.0,             # [s]
        lost_after=1.8,             # [periods] without a step
    )

    cfg.enc = Group(port="auto", baud=115200, max=4096)

    cfg.motor = Group(
        id=127,
        host_id=253,
        dir=-1,                     # positive torque pulls the wire
        watchdog_ms=300,
        fb_timeout=0.25,            # [s]
        max_temp=70,                # [degC]
    )

    cfg.act = Group(
        r_pulley=0.065,             # [m]
        max_torque=10,              # [Nm]
        delay=0.04,                 # [s] command to force
        pretension=3.0,             # [N]
        reel_speed=(10, 15),        # [rad/s] force fades out when reeling in this fast (slack wire)
    )

    cfg.angle_min = -60             # [deg]
    cfg.angle_max = 60
    cfg.max_silent_time = 0.25      # [s]
    return cfg
