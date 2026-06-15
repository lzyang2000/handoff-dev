"""Tests for the GR00T decoupled-WBC locomotion teacher (rl/gr00t_loco_teacher).

The g1_gear_wbc MJCF's 29 joints are in HANDOFF's canonical MuJoCo order, so the
obs/action need no DOF remap. The Walk/Balance models are ONNX-only (no std), so
this teacher is deterministic and is paired with match_student_std=True.

Fast tests are pure (no ONNX). ``test_wrapper_*`` build the real actor and are
skipped when the GR00T policy ONNX is absent.
"""

from __future__ import annotations

import os

import pytest
import torch

from wbc_mjlab.rl import gr00t_loco_teacher as gl

_POLICY = os.path.join(gl._DEFAULT_GR00T_REPO, gl._POLICY_SUBDIR, "GR00T-WholeBodyControl-Walk.onnx")
_HAS_ONNX = os.path.exists(_POLICY)

MUJ = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint",
    "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
    "left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]


def test_single_obs_shape_and_layout():
    B = 4
    default29 = torch.zeros(29)
    default29[:15] = torch.tensor(gl.DEFAULT_LOWER_BODY_ANGLES)
    cmd_scale = torch.tensor(gl.CMD_SCALE)
    cmd = torch.randn(B, 3)
    h = torch.full((B,), gl.DEFAULT_HEIGHT_CMD)
    av = torch.randn(B, 3)
    grav = torch.randn(B, 3)
    q = torch.randn(B, 29)
    dq = torch.randn(B, 29)
    la = torch.randn(B, 15)
    s = gl.gr00t_loco_single_obs(cmd, h, av, grav, q, dq, la, default_pose_29=default29, cmd_scale=cmd_scale)
    assert s.shape == (B, gl.SINGLE_OBS_DIM) == (B, 86)
    torch.testing.assert_close(s[:, 0:3], cmd * cmd_scale)
    torch.testing.assert_close(s[:, 3], h)
    torch.testing.assert_close(s[:, 4:7], torch.zeros(B, 3))
    torch.testing.assert_close(s[:, 7:10], av * gl.ANG_VEL_SCALE)
    torch.testing.assert_close(s[:, 10:13], grav)
    torch.testing.assert_close(s[:, 13:42], q - default29)
    torch.testing.assert_close(s[:, 42:71], dq * gl.DOF_VEL_SCALE)
    torch.testing.assert_close(s[:, 71:86], la)


def test_obs_dims_constants():
    assert gl.OBS_DIM == gl.SINGLE_OBS_DIM * gl.OBS_HISTORY_LEN == 516
    assert gl.NUM_ACTIONS == 15 and len(gl.DEFAULT_LOWER_BODY_ANGLES) == 15


@pytest.mark.skipif(not _HAS_ONNX, reason="GR00T Walk/Balance ONNX not present")
def test_wrapper_forward_maps_to_handoff_action_space():
    # HANDOFF loco action term coords (default + scale) deliberately != GR00T's.
    hdef = [0.0] * 29
    hscl = [0.5] * 29
    actor = gl.Gr00tLocoTeacherActor(
        {"gr00t_loco_obs": torch.zeros(1, gl.OBS_DIM)}, {"actor": ("gr00t_loco_obs",)}, "actor",
        gl.NUM_ACTIONS, handoff_joint_names=MUJ, handoff_default=hdef, handoff_scale=hscl, device="cpu",
    )
    # obs_groups stored as an indexable tuple (so _wrap_slot_obs works for the
    # single-group loco slot).
    assert actor.obs_groups == ("gr00t_loco_obs",)
    B = 4
    obs = {"gr00t_loco_obs": torch.randn(B, gl.OBS_DIM) * 0.05}
    mean = actor(obs)
    mu_t, sig_t = actor.output_distribution_params
    assert mean.shape == (B, 15) and torch.isfinite(mean).all() and torch.isfinite(sig_t).all()
    # With handoff_default=0, scale=0.5: mean_h = q_target / 0.5, so q_target = mean*0.5
    # = default_lower + 0.25*action. Verify it's a sensible joint target, not exploding.
    q_target = mean * 0.5
    assert q_target.abs().max() < 5.0  # joint targets are O(1) rad


@pytest.mark.skipif(not _HAS_ONNX, reason="GR00T Walk/Balance ONNX not present")
def test_walk_balance_switch_by_command():
    actor = gl.Gr00tLocoTeacherActor(
        {"gr00t_loco_obs": torch.zeros(1, gl.OBS_DIM)}, {"actor": ("gr00t_loco_obs",)}, "actor",
        gl.NUM_ACTIONS, handoff_joint_names=MUJ, handoff_default=[0.0]*29, handoff_scale=[1.0]*29, device="cpu",
    )
    cmd_scale = torch.tensor(gl.CMD_SCALE)
    # Build a 6-frame obs whose newest frame has zero vs large command.
    def obs_with_cmd(vx):
        frame = torch.zeros(gl.SINGLE_OBS_DIM)
        frame[0:3] = torch.tensor([vx, 0.0, 0.0]) * cmd_scale
        return torch.cat([torch.zeros(5 * gl.SINGLE_OBS_DIM), frame])[None]
    out_stand = actor({"gr00t_loco_obs": obs_with_cmd(0.0)})       # |vel|<=0.05 -> balance
    out_walk = actor({"gr00t_loco_obs": obs_with_cmd(0.8)})        # -> walk
    # different policies selected -> outputs differ
    assert not torch.allclose(out_stand, out_walk)
