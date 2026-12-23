"""Helpers in scripts/subcortex_test.py that decide which regions are cortical."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location(
        "subcortex_test", ROOT / "scripts" / "subcortex_test.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _info(tmp_path):
    """Two scales, cortex and subcortex interleaved, so a naive 'last N' rule would fail."""
    rows = [
        {"id": 1, "structure": "cortex", "scale": "scale033"},
        {"id": 2, "structure": "subcortex", "scale": "scale033"},
        {"id": 3, "structure": "cortex", "scale": "scale033"},
        {"id": 4, "structure": "subcortex", "scale": "scale033"},
        {"id": 1, "structure": "cortex", "scale": "scale060"},
        {"id": 2, "structure": "cortex", "scale": "scale060"},
    ]
    path = tmp_path / "info.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_cortical_index_picks_the_right_rows_of_the_right_scale(tmp_path):
    mod = _mod()
    np.testing.assert_array_equal(mod.cortical_index(_info(tmp_path)), [0, 2])
    np.testing.assert_array_equal(
        mod.cortical_index(_info(tmp_path), scale="scale060"), [0, 1])


def test_cortical_index_is_zero_based_and_positional_not_an_id(tmp_path):
    """The index is used to slice atlas rows, so it must be positional, not the `id` column."""
    mod = _mod()
    idx = mod.cortical_index(_info(tmp_path))
    atlas = pd.DataFrame({"x": [10.0, 20.0, 30.0, 40.0]})
    np.testing.assert_array_equal(atlas.iloc[idx]["x"].to_numpy(), [10.0, 30.0])


def test_usable_drops_profiles_with_too_few_measured_receptors():
    mod = _mod()
    keys = ["a", "b", "c", "d"]
    profiles = {
        "keep": {"a": 1.0, "b": 2.0, "c": 3.0},
        "drop_short": {"a": 1.0, "b": 2.0},
        "drop_nan": {"a": 1.0, "b": float("nan"), "c": float("nan")},
        "drop_unknown_keys": {"a": 1.0, "zz": 2.0, "yy": 3.0},
    }
    out = mod.usable(profiles, keys)
    assert set(out) == {"keep"}
    assert out["keep"] == {"a": 1.0, "b": 2.0, "c": 3.0}


def test_real_cammoun_info_splits_68_cortical_from_15_subcortical(tmp_path):
    """Guards the actual split used in the report: 83 = 68 + 15, striatum in the subcortex."""
    mod = _mod()
    rows = (
        [{"id": i, "label": f"ctx{i}", "structure": "cortex", "scale": "scale033"}
         for i in range(1, 35)]
        + [{"id": i, "label": lab, "structure": "subcortex", "scale": "scale033"}
           for i, lab in zip(range(35, 42),
                             ["thalamusproper", "caudate", "putamen", "pallidum",
                              "accumbensarea", "hippocampus", "amygdala"])]
        + [{"id": i, "label": f"ctx{i}", "structure": "cortex", "scale": "scale033"}
           for i in range(42, 76)]
        + [{"id": i, "label": lab, "structure": "subcortex", "scale": "scale033"}
           for i, lab in zip(range(76, 84),
                             ["thalamusproper", "caudate", "putamen", "pallidum",
                              "accumbensarea", "hippocampus", "amygdala", "brainstem"])]
    )
    path = tmp_path / "cammoun.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    idx = mod.cortical_index(path)
    assert len(rows) == 83 and len(idx) == 68
    subcortical = sorted(set(range(83)) - set(idx.tolist()))
    assert len(subcortical) == 15
    labels = pd.DataFrame(rows).iloc[subcortical]["label"].tolist()
    assert {"caudate", "putamen", "pallidum", "accumbensarea"} <= set(labels)


def test_script_refuses_when_required_inputs_are_missing(tmp_path):
    import subprocess
    import sys

    done = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "subcortex_test.py"),
         "--info", str(tmp_path / "nope.csv"), "--atlas", str(tmp_path / "nope2.csv")],
        cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode != 0
    assert "refusing DEMO MODE" in (done.stdout + done.stderr)
