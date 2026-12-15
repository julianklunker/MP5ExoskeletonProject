"""Settings for the simulation: the exo settings the simulations were run with."""
from types import SimpleNamespace as Group


def exo_config():
    cfg = Group()

    cfg.sess = Group(
        run_time=60,        # [s]
        assist=0.6,         # 0..1, scales the gait curve
        offset=0,           # [deg] shifts the gait curve
        ramp_time=3,        # [s] the motor fades in over this time once the rhythm is found
    )

    # step detection: the motor waits until it has found the walking rhythm
    cfg.sync = Group(
        learn_steps=3,      # steps to watch (wire slack) before the motor starts
        min_swing=6,        # [deg] smallest angle swing that counts as a step
        hyst=3,             # [deg] how far the angle must turn back to count as a turning point
        min_period=0.6,     # [s] shortest and longest gait cycle we accept
        max_period=3.0,
        lost_after=1.8,     # no step for this many cycles -> wire slack, find the rhythm again
    )

    # the gains come from MATLAB (pid_design_exo.m -> data/pid_gains.mat)
    cfg.pid = Group(
        ki_scale=1,         # share of the designed Ki (1 = as designed). The integral is reset at every step
    )

    # potentiometer on pin A1 of the Due, 12 bit
    cfg.enc = Group(
        port="auto",        # "auto" finds the Due, or e.g. "/dev/ttyACM0" or "COM12"
        baud=115200,
        max=4096,           # counts
        pot_deg=300,        # [deg] turning range of the pot, only used when there is no calibration file
    )

    cfg.motor = Group(id=127)
    cfg.cg = Group(
        host_id=253,
        dir=1,              # +1 or -1, so that positive torque pulls the wire
        watchdog_ms=300,    # the Due stops the motor if the PC is quiet this long
        fb_timeout=0.25,    # [s]
        max_temp=70,        # [degC] the motor itself trips at 80
    )

    # wire: motor torque = F*r_pulley/gear
    cfg.act = Group(
        r_pulley=0.065,     # [m]
        gear=1,
        max_torque=2.0,     # [Nm] -> 30.8 N in the wire
        delay=0.02,         # [s] from command to force, used as look-ahead
        pretension=1.0,     # [N] the motor always pulls at least this much
    )

    # emergency limits only, they catch a slipped or broken pot
    cfg.angle_min = -60         # [deg]
    cfg.angle_max = 60
    cfg.max_silent_time = 0.25  # [s] without pot data

    cfg.Ts = 0.02               # [s] 50 Hz loop
    return cfg
