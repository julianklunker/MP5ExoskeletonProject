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


def load_mat(path):
    raw = scipy.io.loadmat(str(path), squeeze_me=True, struct_as_record=False)
    return SimpleNamespace(**{k: _clean(v) for k, v in raw.items() if not k.startswith("__") and not _opaque(v)})


def save_mat(path, data):
    scipy.io.savemat(str(path), data, oned_as="column")


def load_gains():
    return load_mat(GAINS_FILE).PIDG


def load_gait_model():
    M = load_mat(GAIT_FILE).M
    return SimpleNamespace(c=tuple(float(v) for v in M.c), K=int(M.K), recorded=str(M.recorded),
                           cal=(M.cal_zero_count, M.cal_sign, M.cal_deg_per_count))


def save_gait_model(c, K, **info):
    save_mat(GAIT_FILE, {"M": {"c": np.asarray(c, dtype=float), "K": float(K), **info}})


def load_encoder_cal():
    if not CAL_FILE.is_file():
        raise ExoError("No calibration found, run calibrate_encoder.py first")
    C = load_mat(CAL_FILE)
    return SimpleNamespace(zero_count=C.zero_count, sign=C.sign, deg_per_count=C.deg_per_count)


def save_encoder_cal(zero_count, sign, deg_per_count):
    DATA.mkdir(exist_ok=True)
    save_mat(CAL_FILE, {"zero_count": float(zero_count), "sign": float(sign), "deg_per_count": float(deg_per_count),
                        "cal_date": datetime.datetime.now().isoformat(sep=" ", timespec="seconds")})


def new_run_base(prefix):
    RUNS.mkdir(exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base, i = RUNS / f"{prefix}_{stamp}", 1
    while any((RUNS / (base.name + ext)).exists() for ext in (".mat", ".csv")):
        base, i = RUNS / f"{prefix}_{stamp}_{i}", i + 1
    return base


def _opaque(x):
    # MATLAB datetime/string objects in a .mat file
    return type(x).__name__ == "MatlabOpaque"


def _clean(x):
    if hasattr(x, "_fieldnames"):
        return SimpleNamespace(**{f: _clean(getattr(x, f)) for f in x._fieldnames if not _opaque(getattr(x, f))})
    if isinstance(x, np.ndarray) and x.dtype.kind in "biuf":
        return x.astype(float)
    if isinstance(x, (bool, int, float, np.number)):
        return float(x)
    return x
