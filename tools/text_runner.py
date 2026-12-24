"""Run the CLI in a process without optional audio, vision and SciPy backends."""

import runpy
import sys
from pathlib import Path

# Keep optional computer-vision and scientific dependencies out of text-only jobs.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import transformers

if transformers.__version__ != "4.57.3" or np.__version__ != "1.26.4":
    raise RuntimeError(
        f"Unexpected project dependencies: transformers {transformers.__version__}, numpy {np.__version__}"
    )
from transformers.utils import import_utils as iu

for feature in (
    "sklearn",
    "scipy",
    "torchvision",
    "torchaudio",
    "librosa",
    "soundfile",
    "cv2",
    "pandas",
    "accelerate",
):
    attr = "_" + feature + "_available"
    if hasattr(iu, attr):
        setattr(iu, attr, False)
assert not iu.is_sklearn_available() and not iu.is_scipy_available()
print(
    "[TEXT_OK]",
    "residualrepair",
    "torch",
    torch.__version__,
    "transformers",
    transformers.__version__,
    "numpy",
    np.__version__,
    "sklearn/scipy disabled",
    flush=True,
)
runpy.run_module("residualrepair", run_name="__main__")
