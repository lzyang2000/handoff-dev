# GR00T decoupled-WBC locomotion policies

`GR00T-WholeBodyControl-Walk.onnx` and `GR00T-WholeBodyControl-Balance.onnx` are the
shipped decoupled-WBC locomotion controllers from NVIDIA's GR00T-WholeBodyControl
repo (`decoupled_wbc/sim2mujoco/resources/robots/g1/policy/`). They are consumed by
`wbc_mjlab.rl.gr00t_loco_teacher.Gr00tLocoTeacherActor` as the (deterministic) loco
distillation teacher when `--agent.loco-teacher-use-gr00t True`.

These are NVIDIA model weights (NVIDIA license) — copied in for a self-contained
working tree but git-ignored. Re-copy from the GR00T-WholeBodyControl checkout if missing.
