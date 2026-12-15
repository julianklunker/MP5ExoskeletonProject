"""Finds the steps in the ankle angle and keeps track of where in the gait cycle the walker is.
A step = the lowest point of the angle, once per gait cycle.
    st = StepTracker(cfg.sync, M, cfg.Ts);  st.update(t, theta) every sample -> st.ready, st.phase, st.period, st.steps
"""
import math
import statistics

import numpy as np

from .gait import gait_angle


class StepTracker:
    def __init__(self, sync, M, Ts):
        self.c = sync
        self.a = Ts/(0.03 + Ts)
        self.ready = False
        self.phase = math.nan
        self.period = math.nan
        self.steps = 0
        self.step_times = []
        ph = np.linspace(0, 1, 1000)
        angles = [gait_angle(float(x), 1, M, 1, 0)[0] for x in ph]
        self.phase_event = float(ph[int(np.argmin(angles))])

        self._th_f = math.nan
        self._seek_min = False
        self._ext = math.nan
        self._t_ext = math.nan
        self._last_max = math.nan
        self._t_event = math.nan
        self._gaps = []

    def update(self, t, theta):
        new_step = False
        c = self.c
        if math.isnan(self._th_f):
            self._th_f, self._ext, self._t_ext = theta, theta, t
        self._th_f = self._th_f + self.a*(theta - self._th_f)
        th = self._th_f

        if self._seek_min:
            if th < self._ext:
                self._ext, self._t_ext = th, t
            elif th > self._ext + c.hyst:
                if self._last_max - self._ext >= c.min_swing:
                    new_step = self._on_step(self._t_ext)
                self._seek_min, self._ext = False, th
        else:
            if th > self._ext:
                self._ext = th
            elif th < self._ext - c.hyst:
                self._last_max = self._ext
                self._seek_min, self._ext, self._t_ext = True, th, t

        if self.ready and t - self._t_event > c.lost_after*self.period:
            self.ready, self._gaps = False, []
        if self.ready:
            self.phase = (self.phase_event + (t - self._t_event)/self.period) % 1
        else:
            self.phase = math.nan
        return new_step

    def _on_step(self, tv):
        c = self.c
        if not math.isnan(self._t_event):
            gap = tv - self._t_event
            if gap < c.min_period:
                return False
            if gap > c.max_period:
                self._gaps = []
            else:
                self._gaps = self._gaps[-3:] + [gap]
        self._t_event = tv
        self.steps += 1
        self.step_times.append(tv)
        if self._gaps and len(self._gaps) >= c.learn_steps - 1:
            self.period = statistics.median(self._gaps)
            self.ready = True
        return True
