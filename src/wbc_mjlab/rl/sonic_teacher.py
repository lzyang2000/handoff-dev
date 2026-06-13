"""SONIC WBC teacher — wrap NVIDIA GR00T SONIC as a HANDOFF KL-distillation slot.

``SonicTeacherActor`` is a frozen ``nn.Module`` that satisfies HANDOFF's teacher
contract (see ``wbc_mjlab.rl.runner._load_optional_teacher`` /
``algorithms.py``): it is called ``actor(obs_td, stochastic_output=False)`` and
then exposes ``self.output_distribution_params = (mean, std)`` plus an
``.obs_groups`` attribute. The student takes a per-slot KL against that Gaussian.

Internally it runs the released SONIC policy (``third_party/GR00T-WholeBodyControl``
+ ``third_party/sonic_ckpt/sonic_release/last.pt``) in its g1-only
motion-tracking configuration, then **affine-remaps** SONIC's action
distribution (29-dim, IsaacLab DOF order, SONIC default-offset + per-joint
scale) into HANDOFF's raw-action coordinates (29-dim, MuJoCo DOF order, HANDOFF
default-offset + per-joint scale):

    q_isaac = sonic_default + sonic_scale * mean_sonic        # joint targets
    q_muj   = q_isaac[isaac->mujoco]
    mean_h  = (q_muj - handoff_default) / handoff_scale       # HANDOFF raw action
    std_h   = std_sonic[isaac->mujoco] * sonic_scale[isaac->mujoco] / handoff_scale

The remap is a DOF reorder plus the per-joint default/scale change between
SONIC's deploy actuator model and HANDOFF's action term.
"""

from __future__ import annotations

import io
import os
import pickle
from typing import Any

import torch
import torch.nn as nn

# --------------------------------------------------------------------------- #
# SONIC IsaacLab 29-DoF order (the actor's action / reference-joint order).
# Derived from gear_sonic G1_ISAACLAB_JOINTS (non-pelvis links), mapping the
# child-link name to its joint. NOTE: torso_link is driven by the waist_pitch
# joint, so it appears here as "waist_pitch".
# --------------------------------------------------------------------------- #
SONIC_ISAAC_DOF_NAMES: tuple[str, ...] = (
  "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
  "left_hip_roll_joint", "right_hip_roll_joint", "waist_roll_joint",
  "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint",
  "left_knee_joint", "right_knee_joint",
  "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
  "left_ankle_pitch_joint", "right_ankle_pitch_joint",
  "left_shoulder_roll_joint", "right_shoulder_roll_joint",
  "left_ankle_roll_joint", "right_ankle_roll_joint",
  "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
  "left_elbow_joint", "right_elbow_joint",
  "left_wrist_roll_joint", "right_wrist_roll_joint",
  "left_wrist_pitch_joint", "right_wrist_pitch_joint",
  "left_wrist_yaw_joint", "right_wrist_yaw_joint",
)

# We build the DOF remap by joint NAME (unambiguous), then lock it against
# gear_sonic's vendored table. gear_sonic's G1Converter.to_isaaclab does
#   v_isaac = v_muj[..., G1_MUJOCO_TO_ISAACLAB_DOF]   (a gather),
# so v_isaac[i] = v_muj[G1_MUJOCO_TO_ISAACLAB_DOF[i]] — i.e. each entry is the
# MuJoCo index of the IsaacLab joint at position i. That is exactly our
# ``isaac_to_mujoco`` (the vendored *name* "MUJOCO_TO_ISAACLAB" is the inverse
# of what the index list does — a known footgun; we compare to the behaviour).
_G1_MUJOCO_TO_ISAACLAB_DOF_VENDORED: tuple[int, ...] = (
  0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24,
  18, 25, 19, 26, 20, 27, 21, 28,
)

# SONIC training actuator spec (g1.py actuators) → per-joint effort / stiffness.
# action_scale = 0.25 * effort / stiffness. We store effort & stiffness by joint
# (stiffness via the mjlab armature*(2pi*10)^2 formula, shared with HANDOFF) so
# the scale is computed, not magic-numbered. ζ=2, f=10Hz.
_NAT_FREQ_SQ = (10.0 * 2.0 * 3.141592653589793) ** 2  # (2π·10)^2 = 3947.8418
_ARM = {  # reflected inertia / armature per Unitree motor (from mjlab g1_constants)
  "5020": 0.003609725, "7520_14": 0.010177520, "7520_22": 0.025101925, "4010": 0.00425,
}
# Per-motor effort limit (gear_sonic_deploy policy_parameters.hpp EFFORT_LIMIT_*).
_EFFORT = {"5020": 25.0, "7520_14": 88.0, "7520_22": 139.0, "4010": 5.0}
# Motor type per SONIC joint. NOTE: action_scale and the obs use the BASE
# stiffness (armature·(2π·10)²); the deploy's ankle/waist kp,kd 2× multiplier
# applies ONLY to the PD gains (g1_action_scale in C++ uses base stiffness, so
# the 2× cancels out of the action scale). The teacher wrapper emits target
# poses, not PD torques, so the 2× is irrelevant here — do NOT reintroduce it.
_SONIC_JOINT_MOTOR: dict[str, str] = {
  "left_hip_pitch_joint": "7520_22", "right_hip_pitch_joint": "7520_22",
  "left_hip_roll_joint": "7520_22", "right_hip_roll_joint": "7520_22",
  "left_hip_yaw_joint": "7520_14", "right_hip_yaw_joint": "7520_14",
  "left_knee_joint": "7520_22", "right_knee_joint": "7520_22",
  "left_ankle_pitch_joint": "5020", "right_ankle_pitch_joint": "5020",
  "left_ankle_roll_joint": "5020", "right_ankle_roll_joint": "5020",
  "waist_yaw_joint": "7520_14",
  "waist_roll_joint": "5020", "waist_pitch_joint": "5020",
  "left_shoulder_pitch_joint": "5020", "right_shoulder_pitch_joint": "5020",
  "left_shoulder_roll_joint": "5020", "right_shoulder_roll_joint": "5020",
  "left_shoulder_yaw_joint": "5020", "right_shoulder_yaw_joint": "5020",
  "left_elbow_joint": "5020", "right_elbow_joint": "5020",
  "left_wrist_roll_joint": "5020", "right_wrist_roll_joint": "5020",
  "left_wrist_pitch_joint": "4010", "right_wrist_pitch_joint": "4010",
  "left_wrist_yaw_joint": "4010", "right_wrist_yaw_joint": "4010",
}


def sonic_action_scale(joint: str) -> float:
  """SONIC per-joint action scale = 0.25 * effort / stiffness (deploy g1_action_scale)."""
  motor = _SONIC_JOINT_MOTOR[joint]
  stiffness = _ARM[motor] * _NAT_FREQ_SQ
  return 0.25 * _EFFORT[motor] / stiffness


# SONIC default joint pose. CRITICAL: this is the DEPLOY default_angles
# (gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/policy_parameters.hpp,
# `default_angles`), used by the released policy for BOTH the obs joint_pos_rel
# (q - default) and the action offset (q_target = default + scale*action). All
# unspecified joints = 0. Verified by closed-loop sim2sim: with these values the
# robot tracks (pelvis upright, ~2-4° joint error); with the wrong pose it falls.
_SONIC_DEFAULT_POSE: dict[str, float] = {
  "left_hip_pitch_joint": -0.312, "right_hip_pitch_joint": -0.312,
  "left_knee_joint": 0.669, "right_knee_joint": 0.669,
  "left_ankle_pitch_joint": -0.363, "right_ankle_pitch_joint": -0.363,
  "left_shoulder_pitch_joint": 0.2, "right_shoulder_pitch_joint": 0.2,
  "left_shoulder_roll_joint": 0.2, "right_shoulder_roll_joint": -0.2,
  "left_elbow_joint": 0.6, "right_elbow_joint": 0.6,
}


def build_dof_remap(handoff_joint_names: list[str]) -> dict[str, torch.Tensor]:
  """Build name-based DOF remaps between SONIC IsaacLab order and HANDOFF MuJoCo
  order, plus per-joint SONIC scale/default vectors in IsaacLab order.

  Returns tensors:
    isaac_to_mujoco : LongTensor[29], v_muj = v_isaac[isaac_to_mujoco]
    mujoco_to_isaac : LongTensor[29], v_isaac = v_muj[mujoco_to_isaac]
    sonic_scale_isaac, sonic_default_isaac : FloatTensor[29] (IsaacLab order)
  Asserts the name-based map equals the vendored gear_sonic index list.
  """
  assert len(handoff_joint_names) == 29, f"expected 29 DoF, got {len(handoff_joint_names)}"
  assert set(handoff_joint_names) == set(SONIC_ISAAC_DOF_NAMES), (
    "HANDOFF joint names do not match SONIC's 29 DoF set:\n"
    f"  only in HANDOFF: {set(handoff_joint_names) - set(SONIC_ISAAC_DOF_NAMES)}\n"
    f"  only in SONIC:   {set(SONIC_ISAAC_DOF_NAMES) - set(handoff_joint_names)}"
  )
  muj_index = {n: i for i, n in enumerate(handoff_joint_names)}
  isaac_index = {n: i for i, n in enumerate(SONIC_ISAAC_DOF_NAMES)}
  # mujoco_to_isaac[i] = isaac index of the joint sitting at mujoco position i.
  # Gathering an IsaacLab-ordered vector with this yields a MuJoCo-ordered one:
  #   v_muj[i] = v_isaac[mujoco_to_isaac[i]]   (out = v_isaac[mujoco_to_isaac]).
  mujoco_to_isaac = [isaac_index[handoff_joint_names[i]] for i in range(29)]
  # isaac_to_mujoco[i] = mujoco index of the joint sitting at isaac position i.
  isaac_to_mujoco = [muj_index[SONIC_ISAAC_DOF_NAMES[i]] for i in range(29)]

  # Sanity: both are valid permutations of range(29) and mutually inverse.
  assert sorted(mujoco_to_isaac) == list(range(29)), "mujoco_to_isaac not a permutation"
  assert sorted(isaac_to_mujoco) == list(range(29)), "isaac_to_mujoco not a permutation"
  for i in range(29):
    assert isaac_to_mujoco[mujoco_to_isaac[i]] == i, "remaps are not mutually inverse"
  # Lock DOF-order correctness against gear_sonic's converter (see note above):
  # our name-based isaac_to_mujoco must equal the vendored gather table.
  assert isaac_to_mujoco == list(_G1_MUJOCO_TO_ISAACLAB_DOF_VENDORED), (
    "DOF order mismatch vs gear_sonic converter (G1_MUJOCO_TO_ISAACLAB_DOF). "
    "HANDOFF joint order is not the canonical Unitree MuJoCo order, or "
    "SONIC_ISAAC_DOF_NAMES is wrong."
  )

  scale = torch.tensor([sonic_action_scale(n) for n in SONIC_ISAAC_DOF_NAMES], dtype=torch.float32)
  default = torch.tensor([_SONIC_DEFAULT_POSE.get(n, 0.0) for n in SONIC_ISAAC_DOF_NAMES], dtype=torch.float32)
  return {
    "isaac_to_mujoco": torch.tensor(isaac_to_mujoco, dtype=torch.long),
    "mujoco_to_isaac": torch.tensor(mujoco_to_isaac, dtype=torch.long),
    "sonic_scale_isaac": scale,
    "sonic_default_isaac": default,
  }


# --------------------------------------------------------------------------- #
# SONIC observation construction (pure, batched). These build the two tensors
# SONIC consumes from HANDOFF/MuJoCo-order env state, and are validated by
# closed-loop sim2sim to match the deploy ONNX obs (see /tmp/sonic_seed_track.py).
# Quaternions are (w, x, y, z), IsaacLab/mjlab convention.
# --------------------------------------------------------------------------- #
# Per-proprio-frame layout (93) and its component slices (decoder obs order):
#   [ base_ang_vel(3) | joint_pos_rel(29) | joint_vel(29) | last_action(29) | gravity(3) ]
SONIC_PROPRIO_FRAME_DIM = 93
_PROPRIO_SLICES = ((0, 3), (3, 32), (32, 61), (61, 90), (90, 93))


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
  aw, ax, ay, az = a.unbind(-1)
  bw, bx, by, bz = b.unbind(-1)
  return torch.stack((
    aw * bw - ax * bx - ay * by - az * bz,
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
  ), dim=-1)


def _quat_conj(q: torch.Tensor) -> torch.Tensor:
  w, x, y, z = q.unbind(-1)
  return torch.stack((w, -x, -y, -z), dim=-1)


def _quat_to_6d(q: torch.Tensor) -> torch.Tensor:
  """First two columns of the rotation matrix, row-major: [r00,r01,r10,r11,r20,r21]."""
  w, x, y, z = q.unbind(-1)
  return torch.stack((
    1 - 2 * (y * y + z * z), 2 * (x * y - z * w),
    2 * (x * y + z * w), 1 - 2 * (x * x + z * z),
    2 * (x * z - y * w), 2 * (y * z + x * w),
  ), dim=-1)


# muj_to_isaac is the GATHER index that reorders a MuJoCo-order vector into
# IsaacLab order: ``v_isaac = v_muj[muj_to_isaac]``. Pass build_dof_remap's
# ``isaac_to_mujoco`` (its naming is inverted relative to this gather direction;
# verified empirically: v_muj[isaac_to_mujoco] == v_isaac).
def sonic_proprio_frame(
  base_ang_vel_b: torch.Tensor,      # (B, 3) base-frame angular velocity
  joint_pos_muj: torch.Tensor,       # (B, 29) joint positions, MuJoCo order
  joint_vel_muj: torch.Tensor,       # (B, 29) joint velocities, MuJoCo order
  joint_target_muj: torch.Tensor,    # (B, 29) commanded joint target (offset+scale*raw), MuJoCo order
  projected_gravity_b: torch.Tensor, # (B, 3) gravity dir in base frame (R^T·[0,0,-1])
  *,
  muj_to_isaac: torch.Tensor,
  sonic_default_isaac: torch.Tensor,
  sonic_scale_isaac: torch.Tensor,
) -> torch.Tensor:
  """One SONIC proprio frame (B, 93) in IsaacLab order. ``last_action`` is the
  student's commanded joint target re-expressed as SONIC's raw action
  (q_target - sonic_default)/sonic_scale, so the channel matches SONIC training."""
  idx = muj_to_isaac
  jpos_rel = joint_pos_muj[:, idx] - sonic_default_isaac
  jvel = joint_vel_muj[:, idx]
  last_action = (joint_target_muj[:, idx] - sonic_default_isaac) / sonic_scale_isaac
  return torch.cat((base_ang_vel_b, jpos_rel, jvel, last_action, projected_gravity_b), dim=-1)


def sonic_command_tokens(
  motion_jpos_muj: torch.Tensor,   # (B, K, 29) future ref joint pos, MuJoCo order
  motion_jvel_muj: torch.Tensor,   # (B, K, 29) future ref joint vel, MuJoCo order
  ref_root_quat_w: torch.Tensor,   # (B, K, 4) future ref pelvis quat, world
  robot_base_quat_w: torch.Tensor, # (B, 4) robot pelvis quat, world
  *,
  muj_to_isaac: torch.Tensor,
) -> torch.Tensor:
  """SONIC encoder command tokens (B, K*64) for K future frames:
  [ motion_jpos_isaac×K | motion_jvel_isaac×K | anchor_6d×K ], anchor =
  6D(conj(robot_base)·ref_root). For K=10 -> 290+290+60 = 640."""
  B, K, _ = motion_jpos_muj.shape
  idx = muj_to_isaac
  jpos = motion_jpos_muj[:, :, idx].reshape(B, K * 29)
  jvel = motion_jvel_muj[:, :, idx].reshape(B, K * 29)
  rel = _quat_mul(_quat_conj(robot_base_quat_w)[:, None, :].expand(-1, K, -1), ref_root_quat_w)
  anchor = _quat_to_6d(rel).reshape(B, K * 6)
  return torch.cat((jpos, jvel, anchor), dim=-1)


# --------------------------------------------------------------------------- #
# SONIC policy instantiation (the tested probe recipe, factored).
# --------------------------------------------------------------------------- #
class _Dummy:
  def __init__(self, *a, **k): pass
  def __setstate__(self, s): pass


class _TolerantUnpickler(pickle.Unpickler):
  def find_class(self, module, name):
    try:
      return super().find_class(module, name)
    except Exception:
      return _Dummy


class _tol_pickle:
  Unpickler = _TolerantUnpickler


# Defaults relative to repo root.
DEFAULT_SONIC_REPO = "third_party/GR00T-WholeBodyControl"
DEFAULT_SONIC_CKPT_DIR = "third_party/sonic_ckpt/sonic_release"


def build_sonic_policy(
  repo_path: str,
  ckpt_dir: str,
  device: str | torch.device,
  *,
  act_dim: int = 29,
  hist: int = 10,
  num_future: int = 10,
  cmd_feat: int = 58,
  anchor_feat: int = 6,
) -> nn.Module:
  """Instantiate the SONIC Actor (g1-only) and load released weights.

  Returns the frozen, eval-mode ``Actor`` whose ``update_distribution`` →
  ``action_mean`` / ``action_std`` give the diagonal-Gaussian (IsaacLab order).
  """
  import sys

  repo_path = os.path.abspath(repo_path)
  if repo_path not in sys.path:
    sys.path.insert(0, repo_path)

  from omegaconf import OmegaConf, open_dict
  from gear_sonic.trl.utils import common as trl_utils_common
  from gear_sonic.utils import config_utils

  config_utils.register_rl_resolvers()

  cfg_path = os.path.join(ckpt_dir, "config.yaml")
  ckpt_path = os.path.join(ckpt_dir, "last.pt")

  with open(cfg_path) as f:
    raw = f.read()
  for old, new in (
    ("groot.rl.trl.", "gear_sonic.trl."),
    ("groot.rl.envs.", "gear_sonic.envs."),
    ("groot.rl.utils.", "gear_sonic.utils."),
    ("groot.rl.agents.modules.modules.", "gear_sonic.trl.modules.base_module."),
    ("groot.rl.agents.", "gear_sonic.trl."),
  ):
    raw = raw.replace(old, new)
  full_cfg = OmegaConf.load(io.StringIO(raw))
  actor_cfg = full_cfg.algo.config.actor
  algo_cfg = full_cfg.algo.config

  per_frame_proprio = 3 + 3 + act_dim + act_dim + act_dim  # 93
  actor_obs_dim = hist * per_frame_proprio                  # 930
  env_config = OmegaConf.create({
    "robot": {"actions_dim": act_dim, "algo_obs_dim_dict": {"actor_obs": actor_obs_dim}},
    "obs": {
      "group_obs_names": {"tokenizer": ["command_multi_future_nonflat", "motion_anchor_ori_b_mf_nonflat"]},
      "group_obs_dims": {"tokenizer": {
        "command_multi_future_nonflat": [num_future, cmd_feat],
        "motion_anchor_ori_b_mf_nonflat": [num_future, anchor_feat],
      }},
    },
  })

  OmegaConf.set_struct(actor_cfg, False)
  with open_dict(actor_cfg):
    actor_cfg.backbone.aux_loss_func = {}
    actor_cfg.backbone.aux_loss_coef = {}
    actor_cfg.backbone.reencode_smpl_g1_recon = False

  policy = trl_utils_common.custom_instantiate(
    actor_cfg, env_config=env_config, algo_config=algo_cfg, module_dim_dict={},
    backbone_kwargs={"active_encoders": ["g1"], "active_decoders": ["g1_dyn"]},
    _resolve=False,
  ).to(device).eval()

  ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False, pickle_module=_tol_pickle)
  state_dict = ckpt["policy_state_dict"]
  model_uses_std = "std" in policy.state_dict()
  if model_uses_std and "log_std" in state_dict and "std" not in state_dict:
    state_dict["std"] = torch.exp(state_dict.pop("log_std"))
  elif (not model_uses_std) and "std" in state_dict and "log_std" not in state_dict:
    state_dict["log_std"] = torch.log(state_dict.pop("std"))
  missing, _unexpected = policy.load_state_dict(state_dict, strict=False)
  assert not missing, f"SONIC g1-path params missing from checkpoint: {missing}"
  for p in policy.parameters():
    p.requires_grad_(False)
  return policy


class SonicTeacherActor(nn.Module):
  """Frozen SONIC policy adapted to HANDOFF's teacher-slot contract.

  Constructed by the runner as
  ``SonicTeacherActor(obs_example, obs_groups, obs_set, output_dim, **actor_cfg)``.
  ``actor_cfg`` (slot ``actor_cfg`` dict) supplies:
    - ``handoff_joint_names``: list[str] (29, MuJoCo order of HANDOFF's action vec)
    - ``handoff_default``: list[float] (29, MuJoCo order; action default offset)
    - ``handoff_scale``: list[float] (29, MuJoCo order; per-joint action scale)
    - ``repo_path`` / ``ckpt_dir`` (optional; default to vendored submodule)

  forward(obs_td, stochastic_output=False) reads two tensors from ``obs_td``:
    - ``sonic_actor_obs``  : (B, 930)  proprio, IsaacLab order, history-10 flat
    - ``sonic_tokenizer``  : (B, 640)  10 future frames × (58 jpos/jvel + 6 ori)
  and sets ``self.output_distribution_params = (mean, std)`` in HANDOFF coords.
  """

  def __init__(
    self,
    obs_example: Any,
    obs_groups: dict[str, tuple[str, ...]],
    obs_set: str,
    output_dim: int,
    *,
    handoff_joint_names: list[str],
    handoff_default: list[float],
    handoff_scale: list[float],
    repo_path: str = DEFAULT_SONIC_REPO,
    ckpt_dir: str = DEFAULT_SONIC_CKPT_DIR,
    device: str | torch.device = "cuda",
    actor_obs_key: str = "sonic_actor_obs",
    tokenizer_key: str = "sonic_tokenizer",
    **_ignored: Any,
  ) -> None:
    super().__init__()
    self.obs_groups = obs_groups
    self.obs_set = obs_set
    self.output_dim = output_dim
    self._actor_obs_key = actor_obs_key
    self._tokenizer_key = tokenizer_key

    self.policy = build_sonic_policy(repo_path, ckpt_dir, device)

    remap = build_dof_remap(list(handoff_joint_names))
    handoff_default_t = torch.tensor(handoff_default, dtype=torch.float32)
    handoff_scale_t = torch.tensor(handoff_scale, dtype=torch.float32)
    assert handoff_default_t.shape == (29,) and handoff_scale_t.shape == (29,)
    # Register everything as buffers (move with .to(device), no grad).
    self.register_buffer("_mujoco_to_isaac", remap["mujoco_to_isaac"])
    self.register_buffer("_sonic_scale_isaac", remap["sonic_scale_isaac"])
    self.register_buffer("_sonic_default_isaac", remap["sonic_default_isaac"])
    self.register_buffer("_handoff_default_muj", handoff_default_t)
    self.register_buffer("_handoff_scale_muj", handoff_scale_t)
    self.to(device)
    self.eval()

  @torch.no_grad()
  def forward(self, obs_td: Any, stochastic_output: bool = False) -> torch.Tensor:
    actor_obs = obs_td[self._actor_obs_key]      # (B, 930) flat, or (B, 10, 93) history
    tokenizer = obs_td[self._tokenizer_key]      # (B, 640)
    dev = self._handoff_scale_muj.device
    actor_obs = actor_obs.to(dev).float()
    tokenizer = tokenizer.to(dev).float()
    # The env emits proprio as a (B, 10, 93) chronological (oldest->newest) history
    # of per-frame [ang_vel|jpos_rel|jvel|last_action|grav]. SONIC's decoder wants
    # it flattened BY COMPONENT ([all 10 ang_vel | all 10 jpos | ...] = 930), not
    # by frame, so transpose component blocks here.
    if actor_obs.dim() == 3:
      b = actor_obs.shape[0]
      actor_obs = torch.cat(
        [actor_obs[:, :, lo:hi].reshape(b, -1) for lo, hi in _PROPRIO_SLICES], dim=-1
      )
    # SONIC backbone wants a temporal axis; S=1 with last_step_only=True.
    obs_dict = {"actor_obs": actor_obs.unsqueeze(1), "tokenizer": tokenizer.unsqueeze(1)}
    self.policy.update_distribution(obs_dict, episode_attnmask=None, last_step_only=True)
    mean_s = self.policy.action_mean      # (B, 29) IsaacLab order
    std_s = self.policy.action_std        # (B, 29) IsaacLab order

    # Affine remap: SONIC raw action -> joint target -> HANDOFF raw action.
    # Gather IsaacLab-ordered tensors into MuJoCo order via mujoco_to_isaac:
    #   v_muj[i] = v_isaac[mujoco_to_isaac[i]].
    q_isaac = self._sonic_default_isaac + self._sonic_scale_isaac * mean_s   # (B,29) targets, isaac order
    idx = self._mujoco_to_isaac
    q_muj = q_isaac[:, idx]                                                  # MuJoCo order
    mean_h = (q_muj - self._handoff_default_muj) / self._handoff_scale_muj
    std_h = std_s[:, idx] * self._sonic_scale_isaac[idx] / self._handoff_scale_muj

    self.output_distribution_params = (mean_h, std_h)
    return mean_h
