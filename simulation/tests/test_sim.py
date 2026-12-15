"""Tests of the simulator (no hardware). From the simulation folder:   python3 -m unittest discover -s tests -t . -v

1. The real loop runs against the simulated hardware and tracks the gait.
2. The simulated CyberGear really decodes the frames the real code sends (command -> force, delay as set).
3. The safety layers of the real code fire for the injected faults.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from exo.sim import SimOptions, run_sim
from exo_config import exo_config


def cfg_with(assist=0.4, run_time=25):
    cfg = exo_config()
    cfg.sess.assist, cfg.sess.run_time = assist, run_time
    return cfg


class SimulatedRun(unittest.TestCase):
    def test_walking_is_tracked(self):
        r = run_sim(cfg_with(0.4, 30))
        self.assertEqual(r.stop_msg, "")
        self.assertGreater(len(r.steps), 15)
        on = r.L["gain"] >= 1
        self.assertGreater(np.count_nonzero(on), 500)
        rms = np.sqrt(np.mean(r.L["err"][on]**2))
        self.assertLess(rms, 2.0)

    def test_force_follows_command_with_the_set_delay(self):
        r = run_sim(cfg_with(0.4, 30))
        tr, L = r.truth, r.L
        tg = np.arange(10.0, 27.0, 0.001)
        u = L["u"][np.minimum((tg/0.02).astype(int), len(L["u"]) - 1)]
        F = np.interp(tg, tr["t"], tr["F"])
        best = max(range(0, 80), key=lambda d: np.corrcoef(u[:len(u) - d], F[d:])[0, 1])
        self.assertAlmostEqual(best/1000, 0.02, delta=0.003)

    def test_force_never_exceeds_limit_or_goes_negative(self):
        r = run_sim(cfg_with(1.0, 20))
        lim = r.cfg.act.max_torque/r.cfg.act.r_pulley
        self.assertLessEqual(np.max(r.truth["F"]), lim + 0.2)
        self.assertGreaterEqual(np.min(r.truth["F"]), 0.0)

    def test_every_detectable_fault_stops_the_motor(self):
        faults = {"enc_dropout": 12.0, "enc_end": 12.0, "enc_offset": (12.0, 70.0), "motor_fault": (12.0, 1),
                  "motor_temp": (12.0, 75.0), "motor_silent": 12.0, "usb_loss": 12.0}
        for name, val in faults.items():
            r = run_sim(cfg_with(0.4, 20), SimOptions(faults={name: val}))
            self.assertNotEqual(r.stop_msg, "", name)
            t = r.truth["t"]
            self.assertLess(r.t_prog_end, 12.0 + 0.5, name)                  # reacts within 0.5 s
            self.assertLess(np.max(r.truth["F"][t > r.t_prog_end + 0.4]), 0.5, name)   # and the wire is slack

    def test_stall_is_caught_by_the_due_watchdog(self):
        r = run_sim(cfg_with(0.4, 20), SimOptions(faults={"stall": (12.0, 0.6)}))
        self.assertTrue(any("watchdog" in e[1] for e in r.bridge.events))

    def test_deterministic_with_the_same_seed(self):
        a = run_sim(cfg_with(0.4, 15), SimOptions(seed=3))
        b = run_sim(cfg_with(0.4, 15), SimOptions(seed=3))
        np.testing.assert_array_equal(a.L["meas"], b.L["meas"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
