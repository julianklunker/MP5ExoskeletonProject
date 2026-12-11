import math
import statistics

LP_LAG = 0.03       # [s] delay of the low-pass filter on the angle


class StepTracker:
    """Finds the steps (lowest ankle angle once per cycle) and the gait phase in between.
    If f_peak (phase of heel-off in the gait curve) is given, the phase is re-timed at heel-off too."""

    def __init__(self, sync, Ts, f_peak=math.nan):
        self.c = sync
        self.a = Ts/(LP_LAG + Ts)
        self.f_peak = f_peak
        self.ready = False
        self.phase = math.nan
        self.period = math.nan
        self.t_eff = math.nan
        self.step_times = []
        self.peak_times = []

        self._th_f = math.nan
        self._seek_min = False
        self._ext = math.nan
        self._t_ext = math.nan
        self._last_max = math.nan
        self._t_event = math.nan
        self._step_min = math.nan
        self._gaps = []
        self._pk, self._t_pk = -math.inf, math.nan
        self._t_peak = math.nan
        self._T1, self._T2 = [], []         # step -> heel-off, heel-off -> next step [s]
        self._added = (False, False)

    def update(self, t, theta):
        """Returns True when a new step was found."""
        c = self.c
        new_step = False
        if math.isnan(self._th_f):
            self._th_f, self._ext, self._t_ext = theta, theta, t
        self._th_f += self.a*(theta - self._th_f)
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
        if not math.isnan(self.f_peak):
            self._find_peak(t, th)

        if self.ready and t - self._t_event > c.lost_after*self.period:
            self.ready, self._gaps, self._T1, self._T2 = False, [], [], []
        if self.ready:
            self.phase, self.t_eff = self._phase(t)
        else:
            self.phase, self.t_eff = math.nan, math.nan
        return new_step

    def _phase(self, t):
        f, T = self.f_peak, self.period
        if math.isnan(f) or not self._T1:
            return ((t - self._t_event)/T) % 1, T
        if math.isnan(self._t_peak):
            T1 = statistics.median(self._T1)/f
            return ((t - self._t_event)/T1) % 1, T1
        T2 = statistics.median(self._T2)/(1 - f) if self._T2 else T
        return (f + (t - self._t_peak)/T2) % 1, T2

    def _find_peak(self, t, th):
        # heel-off = highest angle after the step
        if not self.ready or not math.isnan(self._t_peak) or self._pk == math.inf:
            return
        if th > self._pk:
            self._pk, self._t_pk = th, t
        elif th < self._pk - self.c.hyst and self._pk - self._step_min >= self.c.min_swing:
            d = self._t_pk - LP_LAG - self._t_event
            expect = self.f_peak*self.period
            if 0.5*expect <= d <= 1.5*expect:
                self._t_peak = self._t_pk - LP_LAG
                self.peak_times.append(self._t_peak)
                self._T1 = self._T1[-3:] + [d]
            elif d < 0.5*expect:
                self._pk, self._t_pk = th, t
            else:
                self._pk = math.inf

    def _on_step(self, tv):
        c = self.c
        gap_added = t2_added = False
        if not math.isnan(self._t_event):
            gap = tv - self._t_event
            if gap < self._soon():
                if self._ext < self._step_min:
                    return self._replace_last(tv)
                if self._ext > self._step_min + 0.3*(self._last_max - self._step_min):
                    return False            # toe-off dip, not a step
            if gap < c.min_period:
                return False
            if gap > c.max_period:
                self._gaps = []
            else:
                self._gaps, gap_added = self._gaps[-3:] + [gap], True
        if not math.isnan(self._t_peak) and 0 < tv - self._t_peak < c.max_period:
            self._T2, t2_added = self._T2[-3:] + [tv - self._t_peak], True
        self._added = (gap_added, t2_added)
        self._step_min = self._ext
        self._pk, self._t_pk, self._t_peak = -math.inf, math.nan, math.nan
        self._t_event = tv
        self.step_times.append(tv)
        if self._gaps and len(self._gaps) >= c.learn_steps - 1:
            self.period = statistics.median(self._gaps)
            self.ready = True
        return True

    def _soon(self):
        T = self.period if not math.isnan(self.period) else (statistics.median(self._gaps) if self._gaps else math.nan)
        return max(self.c.min_period, 0.75*T) if not math.isnan(T) else self.c.min_period

    def _replace_last(self, tv):
        # a deeper low point shortly after the last step: that one was a dip, move the step here
        d = tv - self._t_event
        gap_added, t2_added = self._added
        if gap_added and self._gaps:
            self._gaps[-1] += d
        if t2_added and self._T2:
            self._T2[-1] += d
        self._step_min = self._ext
        self._pk, self._t_pk, self._t_peak = -math.inf, math.nan, math.nan
        self._t_event = tv
        self.step_times[-1] = tv
        if self._gaps and len(self._gaps) >= self.c.learn_steps - 1:
            self.period = statistics.median(self._gaps)
            self.ready = True
        return True
