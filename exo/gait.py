import math

import numpy as np


def gait_angle(phase, period, M, assist=1.0, offset=0.0):
    """Reference angle [deg] and its first and second derivative at a phase (0..1) of the gait cycle."""
    w = 2*math.pi/period
    ph = 2*math.pi*phase
    c = M.c
    y, dy, ddy = c[0], 0.0, 0.0
    for k in range(1, M.K + 1):
        a, b = c[2*k - 1], c[2*k]
        ck, sk = math.cos(k*ph), math.sin(k*ph)
        y = y + a*ck + b*sk
        dy += k*w*(-a*sk + b*ck)
        ddy -= (k*w)**2*(a*ck + b*sk)
    return assist*y + offset, assist*dy, assist*ddy


def peak_phase(M):
    """Phase of the highest angle in the gait curve (heel-off)."""
    ph = np.linspace(0, 1, 1000)
    y = [gait_angle(float(x), 1, M)[0] for x in ph]
    return float(ph[int(np.argmax(y))]) % 1
