"""Desired ankle angle at a point in the gait cycle, from the fitted normal-walking curve (gait_model.mat)."""
import math


def gait_angle(phase, period, M, assist=1.0, offset=0.0):
    """phase 0..1 (0 = heel strike), period [s] -> theta [deg], dtheta [deg/s], ddtheta [deg/s^2]"""
    w = 2*math.pi/period
    ph = 2*math.pi*phase
    c = M.c
    y, dy, ddy = c[0], 0.0, 0.0
    for k in range(1, M.K + 1):
        ak, bk = c[2*k - 1], c[2*k]
        ck, sk = math.cos(k*ph), math.sin(k*ph)
        y = y + ak*ck + bk*sk
        dy = dy + k*w*(-ak*sk + bk*ck)
        ddy = ddy - (k*w)**2*(ak*ck + bk*sk)
    return assist*y + offset, assist*dy, assist*ddy
