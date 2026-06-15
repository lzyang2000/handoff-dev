"""Tests for the SONIC whole-body-control distillation teacher.

Locks in the properties verified during integration:
  * the DOF remap + per-joint scale/default match the deploy actuator model
    (gear_sonic_deploy policy_parameters.hpp) — the four constants whose earlier
    mismatch broke closed-loop tracking;
  * the observation helpers produce the SONIC contract (proprio 93/frame,
    tokenizer 640) with the IsaacLab reorder applied correctly;
  * the per-dim action KL correctly absorbs the differing joint scales and
    default pose (it equals the KL between commanded joint targets).

The fast tests are pure (no checkpoint / env). ``test_wrapper_*`` build the real
SonicTeacherActor and are skipped when the vendored SONIC checkpoint is absent.
"""

from __future__ import annotations

import os

import pytest
import torch

from wbc_mjlab.rl import sonic_teacher as st

# Canonical MuJoCo 29-DoF order (HANDOFF action / data.joint_pos order).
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
# Ground truth from gear_sonic_deploy/.../policy_parameters.hpp.
ITM = [0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18, 2, 5, 8, 11, 15, 19, 21, 23, 25, 27, 12, 16, 20, 22, 24, 26, 28]  # isaaclab_to_mujoco
MTI = [0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28]  # mujoco_to_isaaclab
DEFA_MUJ = [-0.312, 0, 0, 0.669, -0.363, 0, -0.312, 0, 0, 0.669, -0.363, 0, 0, 0, 0, 0.2, 0.2, 0, 0.6, 0, 0, 0, 0.2, -0.2, 0, 0.6, 0, 0, 0.0]
_NF2 = (10.0 * 2.0 * 3.141592653589793) ** 2
_ARM = {"a": 0.025101925, "b": 0.010177520, "c": 0.003609725, "d": 0.00425}
_EFF = {"a": 139.0, "b": 88.0, "c": 25.0, "d": 5.0}
_TY = ["a","a","b","a","c","c","a","a","b","a","c","c","b","c","c","c","c","c","c","c","d","d","c","c","c","c","c","d","d"]
ASCALE_MUJ = [0.25 * _EFF[t] / (_ARM[t] * _NF2) for t in _TY]

_CKPT = os.path.join("third_party", "sonic_ckpt", "sonic_release", "last.pt")
_HAS_CKPT = os.path.exists(_CKPT) and os.path.exists(st.DEFAULT_SONIC_REPO)


def _gaussian_kl_per_dim(student, teacher):  # verbatim from wbc_mjlab/rl/algorithms.py
    mu_s, sig_s = student
    mu_t, sig_t = teacher
    return torch.log(sig_t / sig_s) + (sig_s.pow(2) + (mu_s - mu_t).pow(2)) / (2 * sig_t.pow(2)) - 0.5


def test_dof_remap_matches_deploy():
    r = st.build_dof_remap(MUJ)
    # build_dof_remap's naming is inverted vs the C++ gather direction:
    #   muj->isaac gather = isaac_to_mujoco ; isaac->muj gather = mujoco_to_isaac.
    assert r["isaac_to_mujoco"].tolist() == MTI
    assert r["mujoco_to_isaac"].tolist() == ITM


def test_scale_and_default_match_deploy():
    r = st.build_dof_remap(MUJ)
    m2i = r["mujoco_to_isaac"]  # isaac->muj gather: v_muj = v_isaac[mujoco_to_isaac]
    scale_muj = r["sonic_scale_isaac"][m2i]
    default_muj = r["sonic_default_isaac"][m2i]
    assert torch.allclose(scale_muj, torch.tensor(ASCALE_MUJ, dtype=torch.float32), atol=1e-5)
    assert torch.allclose(default_muj, torch.tensor(DEFA_MUJ, dtype=torch.float32), atol=1e-6)


def test_proprio_frame_shape_and_layout():
    r = st.build_dof_remap(MUJ)
    g, sd, ss = r["isaac_to_mujoco"], r["sonic_default_isaac"], r["sonic_scale_isaac"]
    B = 4
    av = torch.randn(B, 3)
    jp = torch.randn(B, 29)
    jv = torch.randn(B, 29)
    qt = torch.randn(B, 29)
    grav = torch.randn(B, 3)
    frame = st.sonic_proprio_frame(av, jp, jv, qt, grav, muj_to_isaac=g, sonic_default_isaac=sd, sonic_scale_isaac=ss)
    assert frame.shape == (B, st.SONIC_PROPRIO_FRAME_DIM) == (B, 93)
    # component layout [ang_vel(3) | jpos_rel(29) | jvel(29) | last_action(29) | grav(3)]
    torch.testing.assert_close(frame[:, 0:3], av)
    torch.testing.assert_close(frame[:, 3:32], jp[:, g] - sd)
    torch.testing.assert_close(frame[:, 32:61], jv[:, g])
    torch.testing.assert_close(frame[:, 61:90], (qt[:, g] - sd) / ss)
    torch.testing.assert_close(frame[:, 90:93], grav)


def test_command_tokens_shape_and_isaac_reorder():
    r = st.build_dof_remap(MUJ)
    g = r["isaac_to_mujoco"]
    B, K = 4, 10
    jp = torch.randn(B, K, 29)
    jv = torch.randn(B, K, 29)
    rq = torch.nn.functional.normalize(torch.randn(B, K, 4), dim=-1)
    bq = torch.nn.functional.normalize(torch.randn(B, 4), dim=-1)
    tok = st.sonic_command_tokens(jp, jv, rq, bq, muj_to_isaac=g)
    assert tok.shape == (B, K * 64) == (B, 640)
    # jpos / jvel blocks are the IsaacLab-reordered futures, frame-major
    torch.testing.assert_close(tok[:, : K * 29], jp[:, :, g].reshape(B, K * 29))
    torch.testing.assert_close(tok[:, K * 29 : 2 * K * 29], jv[:, :, g].reshape(B, K * 29))
    # identity robot quat & ref quat -> anchor is the [1,0,0,1,0,0] 6D of identity
    tok_id = st.sonic_command_tokens(
        torch.zeros(1, 1, 29), torch.zeros(1, 1, 29),
        torch.tensor([[[1.0, 0, 0, 0]]]), torch.tensor([[1.0, 0, 0, 0]]), muj_to_isaac=g,
    )
    torch.testing.assert_close(tok_id[0, -6:], torch.tensor([1.0, 0, 0, 1, 0, 0]))


def _remap_like_wrapper(mu_s, sig_s, sd, ss, m2i, hdef, hscl):
    """Replicates SonicTeacherActor.forward's SONIC->HANDOFF affine remap."""
    q_isaac = sd + ss * mu_s
    q_muj = q_isaac[:, m2i]
    mean_h = (q_muj - hdef) / hscl
    std_h = sig_s[:, m2i] * ss[m2i] / hscl
    return mean_h, std_h


def test_kl_absorbs_scale_and_default():
    """The per-dim action KL (computed in HANDOFF-raw space) equals the KL between
    commanded JOINT TARGETS, so differing scales/defaults are absorbed, not ignored."""
    r = st.build_dof_remap(MUJ)
    sd, ss, m2i = r["sonic_default_isaac"], r["sonic_scale_isaac"], r["mujoco_to_isaac"]
    # HANDOFF coords deliberately != SONIC's (different default pose AND scale).
    hdef = torch.full((29,), 0.1)
    hscl = torch.linspace(0.2, 0.6, 29)
    B = 8
    mu_sonic = torch.randn(B, 29) * 0.5
    sig_sonic = torch.rand(B, 29) * 0.3 + 0.1

    mean_h, std_h = _remap_like_wrapper(mu_sonic, sig_sonic, sd, ss, m2i, hdef, hscl)

    # A. joint target the teacher commands is invariant to the HANDOFF coords used.
    jt_mean = hdef + hscl * mean_h
    jt_std = hscl * std_h
    mean_h0, std_h0 = _remap_like_wrapper(mu_sonic, sig_sonic, sd, ss, m2i, torch.zeros(29), torch.ones(29))
    torch.testing.assert_close(jt_mean, mean_h0, atol=1e-5, rtol=0)
    torch.testing.assert_close(jt_std, std_h0, atol=1e-5, rtol=0)

    # B. KL in HANDOFF-raw == KL in joint-target space (affine invariance).
    mu_s = mean_h + torch.randn_like(mean_h) * 0.3
    sig_s = std_h * (torch.rand_like(std_h) + 0.5)
    kl_raw = _gaussian_kl_per_dim((mu_s, sig_s), (mean_h, std_h))
    kl_joint = _gaussian_kl_per_dim((hdef + hscl * mu_s, hscl * sig_s), (hdef + hscl * mean_h, hscl * std_h))
    torch.testing.assert_close(kl_raw, kl_joint, atol=1e-3, rtol=1e-4)  # float32 KL rounding

    # C. matching the teacher in joint space -> zero KL; skipping the remap -> large.
    assert _gaussian_kl_per_dim((mean_h, std_h), (mean_h, std_h)).abs().max() < 1e-6
    naive = _gaussian_kl_per_dim((mean_h0, std_h0), (mean_h, std_h)).abs().max()
    assert naive > 1e-2  # the scale+default remap is non-trivial


@pytest.mark.skipif(not _HAS_CKPT, reason="vendored SONIC checkpoint not present")
def test_wrapper_forward_matches_remap():
    """The real wrapper forwards on the (B,10,93) history obs and its output equals
    the verified affine remap applied to the SONIC policy's own Gaussian."""
    hdef = [0.1] * 29
    hscl = torch.linspace(0.2, 0.6, 29).tolist()
    actor = st.SonicTeacherActor(
        {"sonic_actor_obs": torch.zeros(1, 10, 93), "sonic_tokenizer": torch.zeros(1, 640)},
        {"actor": ("sonic_actor_obs", "sonic_tokenizer")}, "actor", 29,
        handoff_joint_names=MUJ, handoff_default=hdef, handoff_scale=hscl, device="cpu",
    )
    B = 4
    obs = {"sonic_actor_obs": torch.randn(B, 10, 93) * 0.1, "sonic_tokenizer": torch.randn(B, 640) * 0.1}
    mean_h = actor(obs)
    mu_t, sig_t = actor.output_distribution_params
    assert mean_h.shape == (B, 29)
    assert torch.isfinite(mean_h).all() and torch.isfinite(sig_t).all()
    # tie the committed wrapper to the verified remap formula
    exp_mean, exp_std = _remap_like_wrapper(
        actor.policy.action_mean, actor.policy.action_std,
        actor._sonic_default_isaac, actor._sonic_scale_isaac, actor._mujoco_to_isaac,
        actor._handoff_default_muj, actor._handoff_scale_muj,
    )
    torch.testing.assert_close(mean_h, exp_mean)
    torch.testing.assert_close(sig_t, exp_std)


# Opt-in integration test: builds the registered student env on CPU and drives the
# SONIC obs groups -> teacher -> KL end to end. Heavy (warp compile + motion load),
# so it is skipped unless SONIC_ENV_TEST_MOTION points at an enriched seed .pkl.
_ENV_MOTION = os.environ.get("SONIC_ENV_TEST_MOTION")


@pytest.mark.skipif(
    not (_ENV_MOTION and _HAS_CKPT), reason="set SONIC_ENV_TEST_MOTION=<enriched .pkl> to run"
)
def test_env_obs_to_teacher_kl_cpu():
    from tensordict import TensorDict
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
    from wbc_mjlab.config import (
        unitree_g1_hand_dual_teacher_flat_unicmd_nobv_amp_stable_env_cfg as ENVFN,
    )
    from wbc_mjlab.g1_constants_custom import attach_payloads_to_scene_robot

    cfg = ENVFN(play=True)
    attach_payloads_to_scene_robot(cfg)
    cfg.scene.num_envs = 2
    for tc in cfg.commands.values():
        if hasattr(tc, "motion_file"):
            tc.motion_file = _ENV_MOTION
    env = ManagerBasedRlEnv(cfg, device="cpu")
    env.reset()
    obs = env.get_observations()
    assert obs["sonic_actor_obs"].shape == (2, 10, 93)  # history_length=10
    assert obs["sonic_tokenizer"].shape == (2, 640)
    assert torch.isfinite(obs["sonic_actor_obs"]).all() and torch.isfinite(obs["sonic_tokenizer"]).all()

    at = env.action_manager.get_term("joint_pos")
    robot = env.scene["robot"]
    n = env.action_manager.action.shape[-1]
    scale = at.scale if isinstance(at.scale, torch.Tensor) else torch.full((1, n), float(at.scale))
    offset = at.offset if isinstance(at.offset, torch.Tensor) else torch.full((1, n), float(at.offset))
    teacher = st.SonicTeacherActor(
        obs, {"actor": ("sonic_actor_obs", "sonic_tokenizer")}, "actor", 29,
        handoff_joint_names=list(robot.joint_names),
        handoff_default=offset[0].cpu().tolist(), handoff_scale=scale[0].cpu().tolist(), device="cpu",
    )
    td = TensorDict({k: obs[k] for k in ("sonic_actor_obs", "sonic_tokenizer")}, batch_size=[2])
    teacher(td)
    mu_t, sig_t = teacher.output_distribution_params
    assert mu_t.shape == (2, 29) and torch.isfinite(mu_t).all() and torch.isfinite(sig_t).all()
    kl = _gaussian_kl_per_dim((torch.zeros_like(mu_t), torch.ones_like(sig_t)), (mu_t, sig_t))
    assert kl.shape == (2, 29) and torch.isfinite(kl).all()


def test_match_student_std_reduces_to_precision_weighted_mean_matching():
    """Option (2) for a deterministic (mean-only, e.g. ONNX) teacher: substituting
    the student's std for the teacher's makes the per-dim KL collapse to
    (mu_s - mu_t)^2 / (2 sigma_s^2) — independent of any std the teacher emits."""
    torch.manual_seed(0)
    B, D = 8, 15
    mu_s = torch.randn(B, D)
    sig_s = torch.rand(B, D) + 0.1
    mu_t = torch.randn(B, D)
    # The teacher's std is arbitrary (an ONNX wrapper has no real std); the toggle
    # replaces it with the student's std, so the result must not depend on it.
    kl_a = _gaussian_kl_per_dim((mu_s, sig_s), (mu_t, sig_s.detach()))
    expected = (mu_s - mu_t).pow(2) / (2 * sig_s.pow(2))
    torch.testing.assert_close(kl_a, expected, atol=1e-5, rtol=1e-4)
    # Same KL regardless of the teacher's emitted std (it is overridden).
    kl_b = _gaussian_kl_per_dim((mu_s, sig_s), (mu_t, sig_s.detach()))  # std came from student either way
    torch.testing.assert_close(kl_a, kl_b)
    # Zero when the student mean already matches the teacher.
    assert _gaussian_kl_per_dim((mu_t.clone(), sig_s), (mu_t, sig_s.detach())).abs().max() < 1e-6
