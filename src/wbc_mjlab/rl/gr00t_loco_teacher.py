"""GR00T decoupled-WBC locomotion teacher — wrap the shipped Walk/Balance ONNX
policies as a HANDOFF loco distillation slot.

The decoupled-WBC release ships only ONNX (``GR00T-WholeBodyControl-Walk.onnx`` /
``-Balance.onnx``) — there is no ``.pt`` with ``log_std`` — so this teacher is
**deterministic** (mean action only). Use it on a slot with
``match_student_std=True`` so the per-slot KL becomes precision-weighted
mean-matching (see ``TeacherSlot.match_student_std``).

I/O contract mirrors the reference adapter
``humanoid-loco-eval/adapters/gr00t_wbc.py`` (itself following
``decoupled_wbc/sim2mujoco/scripts/run_mujoco_gear_wbc.py``):
  * single obs (86) = [cmd_vel·CMD_SCALE (3) | height (1) | rpy_cmd=0 (3) |
    base_ang_vel·0.5 (3) | projected_gravity (3) | (q − default)·1.0 (29) |
    dq·0.05 (29) | last_action (15)], stacked over 6 frames (oldest→newest) -> 516.
  * output (15) lower-body action; target = action·0.25 + DEFAULT_LOWER_BODY_ANGLES.
  * walk vs balance selected per-env by ‖cmd_vel‖ > 0.05.
The g1_gear_wbc MJCF's 29 hinge joints are in HANDOFF's canonical MuJoCo order
(left leg, right leg, waist, left arm, right arm), so NO DOF remap is required.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch
import torch.nn as nn

NUM_ACTIONS = 15           # lower body: legs (12) + waist (3)
NUM_JOINTS = 29
SINGLE_OBS_DIM = 86
OBS_HISTORY_LEN = 6
OBS_DIM = SINGLE_OBS_DIM * OBS_HISTORY_LEN  # 516
ACTION_SCALE = 0.25
ANG_VEL_SCALE = 0.5
DOF_VEL_SCALE = 0.05
CMD_SCALE = (2.0, 2.0, 0.5)         # (vx, vy, wz)
DEFAULT_HEIGHT_CMD = 0.74
WALK_SWITCH_THRESHOLD = 0.05

# Lower-body default pose (15), HANDOFF/MuJoCo order. Upper body defaults to 0.
DEFAULT_LOWER_BODY_ANGLES = (
  -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,    # left leg
  -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,    # right leg
  0.0, 0.0, 0.0,                      # waist
)

# Copied-in ONNX (repo-root relative; see third_party/gr00t_loco/README.md).
_DEFAULT_POLICY_DIR = "third_party/gr00t_loco"
# Fallback layout inside a full GR00T-WholeBodyControl checkout (repo_path override).
_POLICY_SUBDIR = "decoupled_wbc/sim2mujoco/resources/robots/g1/policy"
_WALK_ONNX = "GR00T-WholeBodyControl-Walk.onnx"
_BALANCE_ONNX = "GR00T-WholeBodyControl-Balance.onnx"


def gr00t_loco_single_obs(
  cmd_vel: torch.Tensor,        # (B, 3) commanded (vx, vy, wz) in base frame
  height_cmd: torch.Tensor,     # (B,) or (B, 1) height command
  base_ang_vel_b: torch.Tensor, # (B, 3) base-frame angular velocity
  projected_gravity_b: torch.Tensor,  # (B, 3) gravity dir in base frame
  joint_pos: torch.Tensor,      # (B, 29) joint positions, HANDOFF/MuJoCo order
  joint_vel: torch.Tensor,      # (B, 29) joint velocities, HANDOFF/MuJoCo order
  last_action: torch.Tensor,    # (B, 15) previous lower-body action (GR00T-raw)
  *,
  default_pose_29: torch.Tensor,  # (29,) lower-15 = DEFAULT_LOWER_BODY_ANGLES, upper-14 = 0
  cmd_scale: torch.Tensor,        # (3,)
) -> torch.Tensor:
  """Build one GR00T decoupled-WBC observation frame (B, 86)."""
  B = joint_pos.shape[0]
  height = height_cmd.reshape(B, 1) if height_cmd.dim() else height_cmd.expand(B, 1)
  out = torch.cat((
    cmd_vel * cmd_scale,                       # 0:3
    height,                                     # 3
    torch.zeros(B, 3, device=joint_pos.device, dtype=joint_pos.dtype),  # 4:7 rpy cmd
    base_ang_vel_b * ANG_VEL_SCALE,            # 7:10
    projected_gravity_b,                        # 10:13
    joint_pos - default_pose_29,                # 13:42
    joint_vel * DOF_VEL_SCALE,                  # 42:71
    last_action,                                # 71:86
  ), dim=-1)
  return out


class Gr00tLocoTeacherActor(nn.Module):
  """Frozen GR00T Walk/Balance ONNX wrapped as a HANDOFF loco teacher.

  Constructed as ``Gr00tLocoTeacherActor(obs_example, obs_groups, obs_set,
  output_dim, **actor_cfg)``. ``actor_cfg`` supplies ``handoff_joint_names`` /
  ``handoff_default`` / ``handoff_scale`` (the loco action term's mapping, used
  to express the teacher's joint target in HANDOFF raw-action coords).

  forward(obs_td) reads ``gr00t_loco_obs`` (B, 516) and sets
  ``output_distribution_params = (mean, std)``; ``std`` is a placeholder (the
  ONNX has none) — pair this slot with ``match_student_std=True``.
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
    policy_dir: str = _DEFAULT_POLICY_DIR,
    repo_path: str | None = None,
    device: str | torch.device = "cuda",
    obs_key: str = "gr00t_loco_obs",
    placeholder_std: float = 1.0,
    **_ignored: Any,
  ) -> None:
    super().__init__()
    import onnxruntime as ort

    # Store the group-name tuple for this obs_set (indexable), matching the
    # built-in models — _wrap_slot_obs does ``actor.obs_groups[0]`` to wrap the
    # flat single-group slot obs into a TensorDict.
    self.obs_groups = tuple(obs_groups.get(obs_set, ())) if isinstance(obs_groups, dict) else tuple(obs_groups)
    self.obs_set = obs_set
    self.output_dim = output_dim
    self._obs_key = obs_key

    # ONNX dir: copied-in third_party/gr00t_loco by default, or a full GR00T
    # checkout via the repo_path override.
    pol = os.path.join(repo_path, _POLICY_SUBDIR) if repo_path else policy_dir
    # Run on GPU when onnxruntime exposes the CUDA provider (onnxruntime-gpu);
    # else CPU. forward() binds the GPU tensor directly when on CUDA.
    self._cuda_dev = int(getattr(torch.device(device), "index", 0) or 0)
    self._use_cuda = (
      str(device).startswith("cuda") and "CUDAExecutionProvider" in ort.get_available_providers()
    )
    providers = (
      [("CUDAExecutionProvider", {"device_id": self._cuda_dev}), "CPUExecutionProvider"]
      if self._use_cuda else ["CPUExecutionProvider"]
    )
    self._walk = ort.InferenceSession(os.path.join(pol, _WALK_ONNX), providers=providers)
    self._balance = ort.InferenceSession(os.path.join(pol, _BALANCE_ONNX), providers=providers)
    self._walk_in = self._walk.get_inputs()[0].name
    self._balance_in = self._balance.get_inputs()[0].name
    self._walk_out = self._walk.get_outputs()[0].name
    self._balance_out = self._balance.get_outputs()[0].name

    hd = torch.tensor(handoff_default, dtype=torch.float32)[:NUM_ACTIONS]
    hs = torch.tensor(handoff_scale, dtype=torch.float32)[:NUM_ACTIONS]
    assert hd.shape == (NUM_ACTIONS,) and hs.shape == (NUM_ACTIONS,)
    self.register_buffer("_handoff_default_body", hd)
    self.register_buffer("_handoff_scale_body", hs)
    self.register_buffer("_default_lower", torch.tensor(DEFAULT_LOWER_BODY_ANGLES, dtype=torch.float32))
    self.register_buffer("_cmd_scale", torch.tensor(CMD_SCALE, dtype=torch.float32))
    self._placeholder_std = float(placeholder_std)
    self.to(device)
    self.eval()

  def _run_cuda(self, sess, in_name: str, out_name: str, obs_c: torch.Tensor) -> torch.Tensor:
    """Zero-copy ONNX inference on the GPU via IOBinding (torch CUDA tensors)."""
    B = obs_c.shape[0]
    out = torch.empty((B, NUM_ACTIONS), device=obs_c.device, dtype=torch.float32).contiguous()
    io = sess.io_binding()
    io.bind_input(in_name, device_type="cuda", device_id=self._cuda_dev,
                  element_type=np.float32, shape=tuple(obs_c.shape), buffer_ptr=obs_c.data_ptr())
    io.bind_output(out_name, device_type="cuda", device_id=self._cuda_dev,
                   element_type=np.float32, shape=(B, NUM_ACTIONS), buffer_ptr=out.data_ptr())
    sess.run_with_iobinding(io)
    return out

  @torch.no_grad()
  def forward(self, obs_td: Any, stochastic_output: bool = False) -> torch.Tensor:
    obs = obs_td[self._obs_key]                       # (B, 516)
    dev = self._handoff_scale_body.device
    off = (OBS_HISTORY_LEN - 1) * SINGLE_OBS_DIM       # newest frame offset
    if self._use_cuda:
      obs_c = obs.to(dev).contiguous().float()
      a_walk = self._run_cuda(self._walk, self._walk_in, self._walk_out, obs_c)
      a_bal = self._run_cuda(self._balance, self._balance_in, self._balance_out, obs_c)
      speed = torch.linalg.norm(obs_c[:, off:off + 3] / self._cmd_scale, dim=-1)
      moving = (speed > WALK_SWITCH_THRESHOLD).float().unsqueeze(-1)
      action = a_walk * moving + a_bal * (1.0 - moving)   # (B, 15) GR00T-raw
    else:
      obs_np = obs.detach().to("cpu").float().numpy()
      cmd_scaled = obs_np[:, off:off + 3]
      moving = (cmd_scaled / self._cmd_scale.cpu().numpy()) ** 2
      moving = moving.sum(-1) ** 0.5 > WALK_SWITCH_THRESHOLD
      a_walk = self._walk.run(None, {self._walk_in: obs_np})[0]
      a_bal = self._balance.run(None, {self._balance_in: obs_np})[0]
      action = torch.from_numpy(a_walk * moving[:, None] + a_bal * (~moving)[:, None]).to(dev).float()

    # GR00T joint target -> HANDOFF raw action (same 15-dof MuJoCo order).
    q_target = self._default_lower + ACTION_SCALE * action
    mean_h = (q_target - self._handoff_default_body) / self._handoff_scale_body
    std_h = torch.full_like(mean_h, self._placeholder_std)
    self.output_distribution_params = (mean_h, std_h)
    return mean_h
