# MP5 Ankle Exoskeleton

Code for our 5th semester mechanical engineering project at Aalborg University: an active ankle exoskeleton.
A motor pulls a wire that turns the toes down (plantarflexion), and springs on the brace lift them up again.

A Python program on the exo's Linux computer reads the ankle angle from a potentiometer and controls a Xiaomi
CyberGear motor. Both go through an Arduino Due, which is connected to the computer by USB and to the motor by CAN.

## Folders

```
exo_control.py         main program
exo_config.py          settings (mode, run time, forces, motor)
calibrate_encoder.py   calibrates the potentiometer (zero and degrees per count)
record_gait.py         records your own walk and saves it as the gait reference
exo/                   controller, step tracker, model, motor and Due communication, logging
data/                  PID gains (designed in MATLAB), gait model and potentiometer calibration
firmware/ExoBridge/    Arduino Due firmware (USB to CAN bridge + potentiometer)
simulation/            simulation of the controller without hardware, see simulation/README.md
```

## Modes

Set `cfg.mode` in `exo_config.py`:

- `tracking` (gait training): the ankle follows the recorded gait curve, with feedforward + PI control.
- `pushoff` (walking assistance): a force pulse around push-off in every step.

## Running it on the exo

Needs Python 3.8 or newer with numpy, scipy, matplotlib and pyserial.

1. Upload `firmware/ExoBridge/ExoBridge.ino` to the Due with the Arduino IDE (library `due_can`).
2. `python3 calibrate_encoder.py`
3. `python3 record_gait.py` (wire unhooked)
4. `python3 exo_control.py`

Each run is saved in `runs/` as .mat and .csv with a plot.
