import importlib.util
from pathlib import Path

import numpy as np
import pytest


def _load_export_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "export_trajectory_video.py"
    spec = importlib.util.spec_from_file_location("export_trajectory_video", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_frame_indices_adapt_large_trajectory_to_fixed_duration():
    mod = _load_export_module()
    indices = mod.frame_indices(10000, duration=10.0, fps=30.0)
    assert len(indices) == 300
    assert indices[0] == 0
    assert indices[-1] == 9999
    assert np.all(np.diff(indices) >= 0)


def test_frame_indices_repeat_short_trajectory_to_fixed_duration():
    mod = _load_export_module()
    indices = mod.frame_indices(3, duration=10.0, fps=30.0)
    assert len(indices) == 300
    assert set(indices.tolist()) == {0, 1, 2}


def test_frame_indices_reject_empty_trajectory():
    mod = _load_export_module()
    with pytest.raises(ValueError, match="no saved trajectory"):
        mod.frame_indices(0, duration=10.0, fps=30.0)
