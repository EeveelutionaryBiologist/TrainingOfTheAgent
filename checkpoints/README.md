# Milestone Model Checkpoints

Tracked **weights-only** dumps of relevant training milestones (`runs/` stays git-ignored).

## Policy

- Commit a weights-only `.pt` file here whenever a relevant milestone is reached (e.g., Goal 0c, Goal 1, major
  curriculum/architecture steps) so trained policies travel cleanly across machines for evaluation, replay viewing, and
  historical comparison.
- **Keep files compact (~3.2 MB at ~800k params):** strip `optimizer_state` from the training checkpoint while keeping
  `format`, `model_state`, `model_cfg`, `ppo_cfg`, `reward_cfg`, `update`, `global_decisions`, `env_describe`, and
  `extra`. `load_checkpoint_policy()` and `bota-agent eval --policy ckpt:...` load these directly.
- **Naming:** `<milestone>_obs_v<N>.pt` (e.g. `goal0c_v1_obs_v3.pt`), paired with a corresponding entry in
  [`docs/LAB_NOTEBOOK.md`](../docs/LAB_NOTEBOOK.md).

### Quick export snippet (from a full `runs/train/.../checkpoints/best.pt`)

```python
import torch

ckpt = torch.load("runs/train/<run>/checkpoints/best.pt", map_location="cpu", weights_only=False)
ckpt.pop("optimizer_state", None)
torch.save(ckpt, "checkpoints/<milestone>_obs_v3.pt")
```
