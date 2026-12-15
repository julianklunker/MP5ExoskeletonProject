"""Paths to the data files, and reading/writing .mat files (so MATLAB can open them too)."""
import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.io

from . import ExoError

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RUNS = ROOT / "runs"
GAINS_FILE = DATA / "pid_gains.mat"
GAIT_FILE = DATA / "gait_model.mat"
CAL_FILE = DATA / "encoder_cal.mat"

REDESIGN = "run pid_design_exo.m in MATLAB and copy the new pid_gains.mat into data/"


def load_mat(path):
    """MATLAB structs -> SimpleNamespace, numbers -> float / numpy array. MATLAB datetime/string objects are skipped."""
    raw = scipy.io.loadmat(str(path), squeeze_me=True, struct_as_record=False)
    return SimpleNamespace(**{k: _clean(v) for k, v in raw.items()
                              if isinstance(k, str) and not k.startswith("__") and not _opaque(v)})


def save_mat(path, data):
    scipy.io.savemat(str(path), data, oned_as="column")


def load_gains():
    if not GAINS_FILE.is_file():
        raise ExoError(f"{GAINS_FILE} is missing: {REDESIGN}.")
    G = load_mat(GAINS_FILE).PIDG
    if not hasattr(G, "params"):
        raise ExoError(f"pid_gains.mat has no copy of exo_params: {REDESIGN}.")
    return G


def load_gait_model():
    M = load_mat(GAIT_FILE).M
    return SimpleNamespace(c=tuple(float(v) for v in np.atleast_1d(M.c)), K=int(M.K))


def load_encoder_cal(required=True):
    """The potentiometer calibration. A missing file, or one from the old hall encoder (no deg_per_count), gives
    an error, or None if not required."""
    C = load_mat(CAL_FILE) if CAL_FILE.is_file() else None
    if C is None or not hasattr(C, "deg_per_count"):
        if required:
            what = "is missing" if C is None else "is from the old hall-effect encoder"
            raise ExoError(f"data/encoder_cal.mat {what}. Calibrate the potentiometer first: "
                           "python3 calibrate_encoder.py")
        return None
    return SimpleNamespace(zero_count=float(C.zero_count), sign=float(C.sign), rest_angle=float(C.rest_angle),
                           deg_per_count=float(C.deg_per_count), scale_measured=bool(C.scale_measured))


def save_encoder_cal(zero_count, sign, rest_angle, deg_per_count, scale_measured):
    DATA.mkdir(exist_ok=True)
    save_mat(CAL_FILE, {"zero_count": float(zero_count), "sign": float(sign), "rest_angle": float(rest_angle),
                        "deg_per_count": float(deg_per_count), "scale_measured": float(bool(scale_measured)),
                        "cal_date": datetime.datetime.now().isoformat(sep=" ", timespec="seconds")})


def new_run_base(prefix):
    """runs/<prefix>_<date>_<time>, never the name of an existing run (the clock can be wrong after a power cut)."""
    RUNS.mkdir(exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base, i = RUNS / f"{prefix}_{stamp}", 1
    while any((RUNS / (base.name + ext)).exists() for ext in (".mat", ".csv")):
        base, i = RUNS / f"{prefix}_{stamp}_{i}", i + 1
    return base


def _opaque(x):
    return type(x).__name__ == "MatlabOpaque"


def _clean(x):
    if hasattr(x, "_fieldnames"):
        return SimpleNamespace(**{f: _clean(getattr(x, f)) for f in x._fieldnames if not _opaque(getattr(x, f))})
    if isinstance(x, np.ndarray) and x.dtype.kind in "biuf":
        return x.astype(float)
    if isinstance(x, (bool, int, float, np.number)):
        return float(x)
    return x
