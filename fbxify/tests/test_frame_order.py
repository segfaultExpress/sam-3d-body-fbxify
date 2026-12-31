"""Tests for frame order in FbxDataPrepManager.prepare_from_estimation.

Run with:  python -m pytest fbxify/tests/test_frame_order.py -v
"""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest

try:
    import mathutils  # noqa: F401
except ImportError:
    # Not needed by these tests.
    sys.modules["mathutils"] = types.SimpleNamespace(Vector=None, Matrix=None)

from fbxify import utils
from fbxify.fbx_data_prep_manager import FbxDataPrepManager
from fbxify.metadata import JOINT_NAMES_TO_INDEX

# Toe names for installs without torch.
for _toe in ("left_big_toe", "left_small_toe", "right_big_toe", "right_small_toe"):
    if _toe not in utils.MHR_EXTENDED_KEYPOINT_INDEX:
        utils.MHR_EXTENDED_KEYPOINT_INDEX[_toe] = utils.MHR_EXTENDED_KEYPOINT_INDEX[_toe + "_tip"]

FRAMES = 12
JOINTS = max(JOINT_NAMES_TO_INDEX.values()) + 1


def _person(frame: int) -> dict:
    """Made-up numbers, different for every frame."""
    return {
        "pred_joint_coords": np.full((JOINTS, 3), float(frame)).tolist(),
        "pred_global_rots": np.full((JOINTS, 3, 3), float(frame)).tolist(),
        "pred_keypoints_3d": (np.arange(70 * 3).reshape(70, 3) * 0.01 * float(frame + 1) / 3).tolist(),
        "global_rot": [float(frame)] * 3,
        "pred_cam_t": [float(frame)] * 3,
    }


def _prepare(order):
    results = {str(f): {"0": _person(f)} for f in order}
    return FbxDataPrepManager().prepare_from_estimation(results, "mixamo")


def _lists(bone):
    """Every per-frame list of every bone."""
    for values in (bone.get("data") or {}).values():
        if isinstance(values, list):
            yield bone["name"], values
    for child in bone.get("children", []):
        yield from _lists(child)


@pytest.mark.parametrize("order", [
    [0, 1, 2, 4, 5, 6, 7, 3, 8, 9, 10, 11],
    [0, 1, 4, 5, 6, 7, 2, 3, 8, 9, 10, 11],
    list(reversed(range(FRAMES))),
])
def test_frame_order_does_not_change_the_result(order):
    want, got = _prepare(range(FRAMES)), _prepare(order)
    assert got["joint_to_bone_mappings"] == want["joint_to_bone_mappings"]
    assert got["root_motions"] == want["root_motions"]


def test_every_list_has_one_entry_per_frame():
    lists = list(_lists(_prepare([0, 1, 3, 4, 5, 2, 6, 7, 8, 9, 10, 11])["joint_to_bone_mappings"]["0"]))
    assert lists
    assert {len(values) for _, values in lists} == {FRAMES}


def test_a_missing_frame_stays_empty():
    order = [f for f in range(FRAMES) if f != 5]
    for _, values in _lists(_prepare(order)["joint_to_bone_mappings"]["0"]):
        assert values[5] is None and values[6] is not None and len(values) == FRAMES
