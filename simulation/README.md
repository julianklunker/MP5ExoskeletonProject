# Controller simulation

Software-in-the-loop simulation of the exo controller. The control loop, controller, step tracker and CAN code
run as they are, but the Arduino, the motor and the foot are simulated (`exo/sim.py`). This way the controller
can be tested without any hardware.

The simulation uses the controller code from early December, before push-off mode and the later step tracker
changes, with the PID gains from 8 December. The figures in the report were made with this version, so it is
kept here as a separate copy. To run the exo itself, use the code in the main folder.

The report uses three of the simulations:

1. **Loop and feedforward.** Static force map, the force the gait model asks for, and the open-loop
   margins (crossover, phase and gain margin, sensitivity peak, delay margin).
2. **Walking.** A 60 s walk at assist 0.6, and a sweep of the assist from 0.25 to 1.0.
3. **Sensitivity.** The plant is changed one parameter at a time (damping, stiffness, inertia, friction,
   noise, delay jitter ...) while the controller keeps the nominal model.

## Run

Python 3.10 or newer. From this folder:

```
pip install -r requirements.txt
python sim_report.py --only linear gait assist sens
```

This takes under a minute and writes the figures, `results.txt` and `results.json` to `sim_report/`.
Without `--only` it runs all nine parts (also hold-angle tests, delay sweep, cadence, fault injection and
step tracker drift), which takes 1-2 minutes.

`python exo_sim.py --help` runs a single walk and lists the options (assist, wearer, plant changes, faults).
The tests are run with `python -m unittest tests.test_sim`.

## Values

| | |
|---|---|
| Gains | `data/pid_gains.mat` (K_p = -80.6, K_i = -1100, K_d = 0), designed from the model |
| Damping | b = 1.05, measured from one recording |
| Gait | own recorded walk, `data/gait_model.mat`, 1.1 s per step |
| Actuator | 2 Nm (30.8 N wire force), 1 N pretension |
| Potentiometer | 0.06 deg noise, 12 bit, 100 Hz, 2 ms latency (simulated) |
| Delay, command to force | 20 ms (simulated) |
| Wearer | torque that follows the gait curve and fades out over 3 s when the motor engages (simulated) |

The wearer is the largest assumption. With a wearer that relaxes completely the walking error is about 1 deg
RMS, while real tracking runs gave 7-14 deg. Treat the walking results as a best case.

Only tracking mode is simulated, not push-off mode.

## Layout

```
sim_report.py     runs the scenarios, writes figures and numbers
exo_sim.py        a single simulated run
exo_control.py    control loop
exo_config.py     settings
exo/              controller, step tracker, model, CAN frames, hardware layer and sim.py
data/             controller gains and gait model
tests/            tests of the simulator
results/          the figures and numbers used in the report
```
