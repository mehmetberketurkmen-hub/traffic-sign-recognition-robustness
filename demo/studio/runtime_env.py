"""CPU-only process setup. Import this before numpy, torch or imagecorruptions."""
import os
import sys

from . import config

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = str(config.CPU_THREADS)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

_PROJECT = os.path.normcase(str(config.PROJECT_DIR)) + os.sep
_DATA = os.path.join(_PROJECT, "data") + os.sep
_STUDIO = os.path.normcase(str(config.STUDIO_DIR)) + os.sep
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
_WRITE_EVENTS = {"os.mkdir", "os.remove", "os.rename", "os.rmdir", "os.truncate"}


def _guard(event, args):
    """Blocks Python-level access to the project's datasets and test outputs, and any write to the project."""
    if event not in ("open", "os.listdir", "os.scandir") and event not in _WRITE_EVENTS:
        return
    for raw in args[:2] if event == "os.rename" else args[:1]:
        if not isinstance(raw, (str, bytes, os.PathLike)):
            continue
        path = os.path.normcase(os.path.abspath(os.fsdecode(raw)))
        if not path.startswith(_PROJECT) or path.startswith(_STUDIO):
            continue
        if path.startswith(_DATA) or "final_test" in path or "official_test" in path:
            raise PermissionError(f"The datasets and official test outputs are locked in the demo: {path}")
        flags = args[2] if event == "open" and len(args) > 2 and isinstance(args[2], int) else 0
        if event in _WRITE_EVENTS or flags & _WRITE_FLAGS:
            raise PermissionError(f"The project folder is read-only for the demo: {path}")


if not getattr(sys, "_traffic_sign_guard", False):  # Streamlit may re-import this module
    sys.addaudithook(_guard)
    sys._traffic_sign_guard = True

import numpy as np

# imagecorruptions 1.1.2 uses these removed NumPy names.
if not hasattr(np, "float_"):
    np.float_ = np.float64
if not hasattr(np, "int_"):
    np.int_ = np.int64

import cv2
import torch

cv2.setNumThreads(config.CPU_THREADS)
torch.set_num_threads(config.CPU_THREADS)
if torch.cuda.is_available():
    raise RuntimeError("CUDA is visible; the demo must run on the CPU")
