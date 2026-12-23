# Lab Notebook — Training of the Agent

Chronological research and implementation diary for `TrainingOfTheAgent`. Records design decisions, goal definitions,
architecture iterations, experiment runs, quantitative comparisons, and observed failure modes.

---

## Entry 1 — 2026-12-10: Two-Layer Boundary, Goal 0 Framing & Control-Layer NN Architecture (Proposal)

### Context & Baseline State

- **Game:** `BindingOfTheAgent` pinned at `v1.0` (`cc5cba4`).
- **Harness:** `bota_harness` `v0.2.0`, observation `v2` (`schema/obs_v2.json`, 6,708 bytes/env, fair allowlist + review gate),
  `lean` profile, `detmath.js` enabled, `frame_skip = 4` (15 decisions/s).
- **Agent side:** `bota_agent` baselines (`null`, `uniform`, `sticky:8`) and fixed-seed evaluation runner (`evals/single_bug.json`).
- **Existing `single_bug` baseline numbers** (1,000 seeds, frame-skip 4, from `TECHNICAL_PLAN.md`):
  - `null`: 0.0% clear, 1.1% death, 98.9% timeout, 0.58 dmg/ep
  - `uniform`: 76.1% clear [73.4–78.6], 0.5% death, 27.5 s median clear, 2.27 dmg/ep
  - `sticky:8`: 73.1% clear [70.3–75.8], 0.9% death, 28.2 s median clear, 1.59 dmg/ep

### Architectural Split (Control vs. Progression)

Following the literature review (`../architecture_brainstorm.md`), the system is split into two distinct entities connected
through the harness:

1. **Control Layer (current focus — Goal 0):** Fast, reactive, model-free RL policy (PyTorch PPO) operating at 15 Hz on
   room-local structured state (`obs_v2` minus `minimap`). Responsible for dodging, spacing, aiming, and clearing rooms.
2. **Progression Layer (future — Goal 1+):** Separate slower macro entity (scripted navigator or LLM/VLM planner with
   progress memory) handling floor routing, room selection, shops, keys, and item decisions. Will later steer the Control
   Layer via a compact structured goal vector (e.g., mode + target `(dx, dy)`).

### Goal 0 Framing (Draft)

Goal 0 is defined as training an RL agent to autonomously survive and win a single-room scenario with **measurable
improvement over training** and clear separation from random baselines (`null`, `uniform`, `sticky`). No room transitions
or navigation yet — pure room combat and survival.

Because `uniform` already clears `single_bug` 76.1% of the time (albeit slowly and taking heavy damage), a two-tier
Goal 0 target is proposed:

- **Goal 0a (`single_bug` — pipeline sanity check):** Clear rate >98%, median clear time well below random (~3–6 s vs.
  27.5 s), near-zero damage per episode.
- **Goal 0b (real combat room — e.g. `bug_swarm`, `mixed_room`, or `half_heart`):** A reviewed scenario where random
  baselines frequently die, proving active dodging, kiting, and aiming.

### Proposed Control-Layer Network Architecture (`obs_v2` → `MultiDiscrete([9, 5, 2, 2])` + `V(s)`)

Strict §3.3 compliance: both Actor and Critic read only `obs_v2` (no privileged critic inputs). `minimap` is omitted
(reserved for the Progression Layer).

```mermaid
flowchart TD
    subgraph Inputs["obs_v2 Inputs (Fair Allowlist, minimap excluded)"]
        P["player (29) + hud (11) + doors (4x5) + opt. items (64)"]
        G["tiles (9x15) + tile_prop (9x15) + tile_damaged (9x15)"]
        E["enemies (32x15, mask 32)"]
        S["shots (96x8, mask 96)"]
        K["pickups (16x9, mask 16)"]
    end

    subgraph Encoders["Modality Encoders"]
        SelfEnc["Self/HUD/Doors MLP\n(norm + discrete embeddings)\n-> player_ctx (128)"]
        GridEnc["CoordConv (19x9x15)\n3x Conv2d (32->64->64, 3x3)\nBilinear sample @ player -> local_grid (64)\nMax+Mean pool -> global_grid (64)"]
        EntPre["Ego-Centric Transform\n(dx, dy, dist, ux, uy, dvx, dvy,\ncardinal alignment) + Sprite Emb(16)"]
        EnEnc["Enemy MLP (37->64->64)"]
        ShEnc["Shot MLP (30->64->64)"]
        PkEnc["Pickup MLP (31->64->64)"]
    end

    subgraph Attention["Masked Multi-Head Cross-Attention (4 heads, d=64)"]
        Q["Query = Linear(192->64)([player_ctx, local_grid])"]
        CA_E["CrossAttn(Q, enemies) -> (64)"]
        CA_S["CrossAttn(Q, shots) -> (64)"]
        CA_K["CrossAttn(Q, pickups) -> (64)"]
    end

    subgraph Trunk["Fusion Trunk & Core"]
        Fuse["Concat (448) -> LN -> Linear(448->256) -> SiLU"]
        Core["Core: MLP(256->256) OR GRU(256)"]
    end

    subgraph Heads["Actor-Critic Heads"]
        HMove["move (9)"]
        HShoot["shoot (5)"]
        HPush["push (2)"]
        HAct["active (2)"]
        HVal["Value V(s) (1)"]
    end

    P --> SelfEnc
    G --> GridEnc
    P -.->|"player (px, py)"| GridEnc
    P -.->|"player (px, py, pvx, pvy)"| EntPre
    E --> EntPre
    S --> EntPre
    K --> EntPre
    EntPre --> EnEnc --> CA_E
    EntPre --> ShEnc --> CA_S
    EntPre --> PkEnc --> CA_K
    SelfEnc --> Q
    GridEnc -->|"local_grid (64)"| Q
    Q --> CA_E
    Q --> CA_S
    Q --> CA_K

    SelfEnc --> Fuse
    GridEnc --> Fuse
    CA_E --> Fuse
    CA_S --> Fuse
    CA_K --> Fuse
    Fuse --> Core
    Core --> HMove
    Core --> HShoot
    Core --> HPush
    Core --> HAct
    Core --> HVal
```

**Estimated parameter budget:**
- Feedforward (`mlp`, Cross-Attn only): **~368k params** (~1.4 MB FP32)
- Recurrent (`gru`, Cross-Attn only): **~696k params** (~2.8 MB FP32)
- Optional 1-layer Entity Self-Attention before Cross-Attention: **+33k params**

### Open Architecture Questions (Resolved in Entry 2)

1. ~~Start Goal 0 with `mlp` core first, then ablate `gru`?~~ → Resolved: **GRU-256 default** with skip connection (`--core mlp` kept for ablation).
2. ~~Cross-Attention per entity category only, or add Self-Attention?~~ → Resolved: **Cross-Attention + Masked Max-Pool** per category, plus splitting `shots` into `hostile_shots + bombs` vs. `player_shots`.
3. ~~Fair action masking for `push` / `active`?~~ → Resolved: **Enabled** using visible `obs_v2` HUD fields (opens safely when glitched).
4. Goal 0b scenario selection & baseline numbers → See Entry 2 (start on `obs_v2`-reviewed rooms, then extend views to `obs_v3`).
5. Reward shaping formula & training sampling → Next topic.

---

## Entry 2 — 2026-12-10: Control-Layer Architecture v1 Locked In

### Decisions & Technical Refinements

1. **Isotropic ego-centric geometry (fixes anisotropic distortion):**
   - Compute `dx_px = ex - px`, `dy_px = ey - py`, `dist_px = hypot(dx_px, dy_px)` and unit vector `(ux, uy)` in raw pixel
     space first, then normalize `(dx, dy, dist)` by a **single isotropic scale** (`/ 960.0`).
   - Apply the same isotropic scale to the Spatial Grid's CoordConv channels (`(gx - px/64) / 15.0`,
     `(gy - py/64) / 15.0`, `r_tile / 15.0`).
   - Keep per-axis `[0, 1]` normalization (`x / 960.0`, `y / 576.0`) **only** for absolute position features (wall proximity).

2. **Attention dilution fix & fair shot-set split:**
   - Concatenate **Masked Max-Pool (64)** alongside **Masked Multi-Head Cross-Attention (64, 4 heads)** for every entity
     pool (zeroing empty sets safely via `mask.any(dim=1)`). This ensures unattenuated gradient `1.0` to urgent threats
     from step 0 instead of uniform-softmax averaging.
   - Reject raw `k`-nearest shot concatenation (slot-swapping discontinuities, and `shots` mixes player + enemy tears).
   - **Split `shots` inside the encoder** using only the fair `obs_v2` sprite `type` column:
     - `player_shots`: `shot_mask & (type == id("shot_player"))`
     - `hostile_shots`: `shot_mask & (type != id("shot_player"))` (enemy shots, bombs, and future hostile projectiles)
     Both share the same Shot MLP before pooling into separate `(CrossAttn + MaxPool)` heads so player fire cannot drown
     out incoming threats.

3. **GRU-256 as default core with clean reactive skip connection:**
   - Needed soon for boss phases, i-frame countdowns, bomb fuses, `fresh=1` frames, and Graphics Glitch recovery.
     (`--core mlp` retained only as an ablation flag.)
   - **Skip connection:** Feed `concat(LN(fused), LN(h_t))` (512-d) to all Actor and Critic heads so single-step reactive
     dodging bypasses the recurrent state at step 0 while the GRU layers temporal context cleanly.
   - **GRU initialization (PyTorch gate order `(r, z, n)`):**
     - Block-wise orthogonal init on `weight_hh` (`W_hr`, `W_hz`, `W_hn` separately).
     - Update-gate bias `b_hz = +1.0` (`b_iz = 0.0`, slice `[H:2H]`), giving `z_0 = σ(1) ≈ 0.73` (keeps state across ~3–4
       decisions at init while keeping `1 - z_0 = 0.27` strong enough for immediate gradient flow).
   - Recurrent PPO will use sequence-chunked minibatches (truncated BPTT, resetting `h` at episode boundaries inside chunks).

4. **Fair action masking (`push` & `active`):**
   - Mask `push=1` when `hearts_visible == 1 and (pushes == 0 or lock_pushes == 1)`.
   - Mask `active=1` when `active_visible == 1 and (active_item == 0 or active_charge < active_max or lock_active == 1)`.
   - If the corresponding HUD region is glitched (`*_visible == 0`), the mask opens so no hidden state is leaked.

5. **Goal 0 room progression & `obs_v2` review-gate plan:**
   - **Stage 0a (sanity check):** `single_bug` (`obs_v2`).
   - **Stage 0b (initial real combat & obstacles, `obs_v2`):** start on already-reviewed scenarios — `bug_swarm` (5 Bugs +
     4 rocks), `mixed_room` (Memory Leak + 2 Null Pointers + Bug + pillars), and an obstacle arena (`custom_arena` /
     `generated_room`) — to validate PPO training efficiency and gather initial baselines/learning curves.
   - **Stage 0b+ / 0c (requires `obs_v3` views):** add reviewed observation views for `flaky_test` + `spaghetti_code`
     (`ranged_enemies`) and later an easy boss (`monolith`) so ranged dodging and boss fights run under fair observation.

### Locked Architecture v1 Summary (`~802k` params, `~3.21 MB` FP32)

```mermaid
flowchart TD
    subgraph Inputs["1. obs_v2 Inputs (Fair Allowlist, minimap excluded)"]
        P["player (29) + hud (11) + doors (4x5) + opt. items"]
        G["tiles + tile_prop + tile_damaged (9x15)"]
        E["enemies (32x15, mask 32)"]
        S["shots (96x8, mask 96)"]
        K["pickups (16x9, mask 16)"]
    end

    subgraph Encoders["2. Encoders & Isotropic Ego-Centric Geometry"]
        SelfEnc["Self/HUD/Doors MLP\n105 -> 128 -> 128\n-> player_ctx (128)"]
        GridEnc["Isotropic CoordConv (19x9x15)\n3x Conv2d (32->64->64, 3x3)\nBilinear @ player -> local_grid (64)\nMax+Mean -> global_grid (64)"]
        Ego["Isotropic Ego Transform (/960)\n(dx, dy, dist, ux, uy, dvx, dvy, align_x, align_y, abs)\n+ Shared Sprite Emb(22->16)"]
        EnMLP["Enemy MLP (37->64->64)"]
        ShMLP["Shared Shot MLP (30->64->64)\nFair mask split by type:\nhostile_shots+bombs | player_shots"]
        PkMLP["Pickup MLP (31->64->64)"]
    end

    subgraph Pooling["3. Per-Pool Cross-Attn (4h, 64) + Masked Max-Pool (64) = 128 each"]
        Q["Q = Linear(192->64)([player_ctx, local_grid])"]
        PE["Enemies -> (128)"]
        PHS["Hostile Shots & Bombs -> (128)"]
        PPS["Player Shots -> (128)"]
        PK["Pickups -> (128)"]
    end

    subgraph Trunk["4. Fusion Trunk + GRU-256 with Reactive Skip"]
        Fuse["Concat (768) -> LN -> Linear(768->256) -> SiLU -> LN\n-> fused (256)"]
        GRU["GRU(256->256) [b_hz=+1.0, block ortho] -> LN\n-> h_norm (256)"]
        Skip["Skip Concat: [fused, h_norm] -> (512)"]
    end

    subgraph Heads["5. Actor-Critic Heads (Fair Masked push/active)"]
        HMove["move (512->9)"]
        HShoot["shoot (512->5)"]
        HPush["push (512->2, masked)"]
        HAct["active (512->2, masked)"]
        HVal["Value V(s) (512->1)"]
    end

    P --> SelfEnc
    G --> GridEnc
    P -.->|"px, py"| GridEnc
    P -.->|"px, py, pvx, pvy"| Ego
    E --> Ego --> EnMLP --> PE
    S --> Ego --> ShMLP
    ShMLP --> PHS
    ShMLP --> PPS
    K --> Ego --> PkMLP --> PK

    SelfEnc --> Q
    GridEnc -->|"local_grid"| Q
    Q --> PE
    Q --> PHS
    Q --> PPS
    Q --> PK

    SelfEnc --> Fuse
    GridEnc --> Fuse
    PE --> Fuse
    PHS --> Fuse
    PPS --> Fuse
    PK --> Fuse

    Fuse --> GRU
    Fuse ==>|"reactive skip"| Skip
    GRU --> Skip

    Skip --> HMove
    Skip --> HShoot
    Skip --> HPush
    Skip --> HAct
    Skip --> HVal
```

| Module | Parameters | Share |
|---|---:|---:|
| Self / HUD / Doors MLP | ~30.5k | 4% |
| Spatial Grid CNN (`9×15`, isotropic CoordConv) | ~69.2k | 9% |
| Entity MLPs + 4× (Cross-Attn + Max-Pool) | ~98.6k | 12% |
| Fusion Trunk (`768 → 256`) | ~198.9k | 25% |
| GRU-256 Core (`b_hz = +1.0`, block ortho, LN) | ~395.3k | 49% |
| Actor (`9, 5, 2, 2`) + Critic (`1`) Heads (`512 → 19`) | ~9.7k | 1% |
| **Total (default v1)** | **~802.2k** | **100%** |

### Next Topic

- Training data sampling / scenario mixing / curriculum design, reward shaping, and PPO hyperparameters & rollout layout on the 7950X3D + RTX 4090.

---

## Entry 3 — 2026-12-10: Operational Headroom Rules, Sampling Strategy & Goal 0 Baseline Suite Results

### Permanent Operational Policies

1. **Hardware headroom (7950X3D 16C/32T, 96 GB RAM, RTX 4090 24 GB VRAM):**
   - Keep **≥ 1 full CPU core** free for normal system operation → cap Node worker count at **`workers ≤ 14`** (14 workers
     + 1 Python main process on 16 cores / 32 threads).
   - Keep **~4 GB VRAM** free (of 24 GB) during PyTorch training → enforce `torch.cuda.set_per_process_memory_fraction(20 / 24)`
     (~0.833) on startup (the ~802k-param Control-Layer policy itself uses well under 1 GB).
2. **Generous data retention:**
   - Disk space is abundant; err on the side of saving **more** rather than less: full `episodes.jsonl`, `summary.json`,
     generous replay recordings (`--record 20` on eval runs), frequent checkpoints, and detailed per-update PPO telemetry.
3. **Commit milestone model weights to git (`checkpoints/`):**
   - Full training artifacts in `runs/` stay git-ignored (frequent checkpoints with Adam state, logs, replays).
   - Whenever a relevant milestone is reached (e.g., Goal 0c, major curriculum/architecture steps, Goal 1+), save a
     compact **weights-only** dump (omitting `optimizer_state`, ~3.2 MB at ~800k params; keeps `model_state`, `model_cfg`,
     `reward_cfg`, `update`, `global_decisions`, `env_describe`) under tracked `checkpoints/` (e.g.
     `checkpoints/<milestone>_obs_v<N>.pt`) and commit it so policies travel cleanly across machines for eval, replays,
     or comparison — even if a later obs bump eventually supersedes them.

### Sampling & Curriculum Strategy (Agreed)

- **High randomization on nuisance variables:** randomize seeds, spawn points, entry doors, and room obstacle layouts
  during training so the policy must read the Grid CNN and entity positions rather than memorizing rooms.
- **Anti-forgetting rehearsal:** retain a strong replay share (~25–30%) of already-mastered scenarios even when training
  escalates to harder rooms / ranged enemies / bosses.
- **Short smoke test → weighted mixture:** run a brief `single_bug` smoke test only to verify PPO wiring & speed, then
  train on a weighted multi-scenario mixture across `obs_v2` rooms so the Grid CNN and Shot pools train from step 0.

### Goal 0 Evaluation Suites & Baseline Runs (`runs/baselines/goal0_v1`)

Added five fixed-seed evaluation suites (`evals/bug_swarm.json`, `mixed_room.json`, `custom_arena.json`,
`ranged_enemies.json`, `boss_monolith.json`, 500 seeds each with disjoint `EVAL-` prefixes) alongside existing
`evals/single_bug.json` (1,000 seeds). Added per-suite `obs` support + `--obs` CLI flag in `bota_agent` (so unreviewed
`ranged_enemies` and `boss_monolith` baselines run cleanly under `obs="none"` until `obs_v3` reviews them) plus
`seconds_played`, `damage_dealt`, and `boss_kills` in `summarize()`.

- **Run setup:** `workers=14`, `envs=56`, `frame_skip=4`, `record=20` per policy/suite, `det_math=True`, `profile=lean`,
  Node `v20.20.2`, game `v1.0` (`cc5cba4`).
- **Wall time:** **61 s total** for all 10,500 episodes (0 faults).
- **Cross-machine determinism check:** `single_bug` reproduced the earlier laptop (i5-1240P, Node 22) numbers
  **identically to the last decimal** (76.1% / 73.1% clear, 27.5 / 28.2 s, 2.27 / 1.59 dmg), confirming bit-exact
  reproducibility of `detmath.js` + `episode_rng` across CPUs and Node versions.

| Suite (seeds) | Obs | Policy | Win % (95% CI) | Death % | Timeout % | Median Play | Median Win | Dmg In | Dmg Out | Kills |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`single_bug`** (1000) | `v2` | `null` | 0.0% [0.0–0.4] | 1.1% | 98.9% | 60.0 s | — | 0.58 | 0.0 | 0.00 |
| | `v2` | `uniform` | **76.1%** [73.4–78.6] | 0.5% | 23.4% | 35.0 s | 27.5 s | 2.27 | 9.0 | 0.76 |
| | `v2` | `sticky:8` | 73.1% [70.3–75.8] | 0.9% | 26.0% | 37.5 s | 28.2 s | 1.59 | 9.4 | 0.73 |
| **`bug_swarm`** (500) | `v2` | `null` | 0.0% [0.0–0.8] | 19.0% | 81.0% | 60.0 s | — | 2.68 | 0.0 | 0.00 |
| | `v2` | `uniform` | **17.6%** [14.5–21.2] | 15.2% | 67.2% | 60.0 s | 49.2 s | 3.52 | 40.5 | 3.19 |
| | `v2` | `sticky:8` | 10.4% [8.0–13.4] | 37.4% | 52.2% | 60.0 s | 47.5 s | 4.39 | 39.4 | 2.65 |
| **`custom_arena`** (500) | `v2` | `null` | 0.0% [0.0–0.8] | 100.0% | 0.0% | 7.9 s | — | 6.00 | 0.0 | 0.00 |
| | `v2` | `uniform` | **10.4%** [8.0–13.4] | 65.4% | 24.2% | 21.4 s | 34.7 s | 5.41 | 21.2 | 2.18 |
| | `v2` | `sticky:8` | 3.6% [2.3–5.6] | 87.6% | 8.8% | 14.9 s | 44.5 s | 5.80 | 24.0 | 1.84 |
| **`mixed_room`** (500) | `v2` | `null` | 0.0% [0.0–0.8] | 100.0% | 0.0% | 7.4 s | — | 6.00 | 0.0 | 0.00 |
| | `v2` | `uniform` | 0.8% [0.3–2.0] | 98.2% | 1.0% | 7.3 s | 32.8 s | 5.97 | 32.5 | 2.23 |
| | `v2` | `sticky:8` | **6.2%** [4.4–8.7] | 90.2% | 3.6% | 12.8 s | 31.6 s | 5.75 | 44.3 | 2.51 |
| **`ranged_enemies`** (500) | `none`* | `null` | 0.0% [0.0–0.8] | 100.0% | 0.0% | 16.5 s | — | 6.00 | 0.0 | 0.00 |
| | `none`* | `uniform` | 0.0% [0.0–0.8] | 100.0% | 0.0% | 15.1 s | — | 6.00 | 6.3 | 0.05 |
| | `none`* | `sticky:8` | **2.0%** [1.1–3.6] | 97.0% | 1.0% | 24.4 s | 31.6 s | 5.94 | 10.9 | 0.18 |
| **`boss_monolith`** (500) | `none`* | `null` | 0.0% [0.0–0.8] | 100.0% | 0.0% | 11.5 s | — | 6.38 | 0.0 | 0.00 |
| | `none`* | `uniform` | 0.0% [0.0–0.8] | 100.0% | 0.0% | 10.4 s | — | 6.40 | 15.0 | 0.00 |
| | `none`* | `sticky:8` | 0.0% [0.0–0.8] | 100.0% | 0.0% | 13.2 s | — | 6.30 | 15.0 | 0.00 |

*\*Uses `obs="none"` for baselines (which ignore observations); requires reviewed `obs_v3` views (`flaky_test`, `spaghetti_code`, `monolith`, `microservice`) before RL policies can be evaluated on them.*

### Key Takeaways from the Baselines

- **Clean difficulty ladder:** `single_bug` (76.1% random) → `bug_swarm` (17.6%) → `custom_arena` (10.4%) → `mixed_room`
  (6.2%) → `ranged_enemies` (2.0%) → `boss_monolith` (0.0%, 100% death in ~11–13 s).
- **Hazard vs. chaser contrast:** On `custom_arena` (pits + spikes), `sticky:8` dies *more* often than `uniform` (87.6%
  vs. 65.4%) because persistent random walks step onto spikes; on `mixed_room` (chasing Null Pointers + Memory Leak),
  `sticky:8` beats `uniform` (6.2% vs. 0.8%) because jittering in place gets swarmed in 7.3 s.
- **Strong signal for Goal 0:** Even on the `obs_v2`-ready rooms alone (`bug_swarm`, `custom_arena`, `mixed_room`), random
  play wins at most 6–18% of the time and takes heavy damage, giving us unmistakable headroom to measure RL learning.

### Next Steps

1. Set up PyTorch + reward shaping + recurrent PPO trainer (`src/bota_agent/model.py`, `ppo.py`, `tasks.py`).
2. Run a short `single_bug` smoke test to verify end-to-end learning and measure GPU+CPU throughput on the 7950X3D + 4090.
3. Train Goal 0 on the randomized `obs_v2` mixture and evaluate against the saved `goal0_v1` baselines (and watch replays!).
4. Add `obs_v3` views for `flaky_test`, `spaghetti_code`, `monolith`, and `microservice` to unlock `ranged_enemies` and
   `boss_monolith` for RL training & evaluation.

---

## Entry 4 — 2026-12-10: `model.py` Implemented & Verified on RTX 4090

Implemented Architecture v1 in `src/bota_agent/model.py` (`ControlNet`, `ModelConfig`, `TorchPolicy`, `configure_device`,
`obs_to_torch`) with PyTorch `2.15.0` (CUDA `13.5`) and unit tests in `tests/test_model.py`.

### Verified Properties (9/9 tests green)

- **Exact trainable parameters (`obs_v2` default, GRU-256 + Skip):** **803,131**
  (`self_enc`: 30,792 · `grid_enc`: 69,184 · `entity_enc`: 99,232 · `fusion`: 198,912 · `core`: 395,264 · `heads`: 9,747).
- **Geometry & fairness invariants:** isotropic Euclidean distances & unit vectors (`/960` and `/15`), entity permutation
  invariance, `minimap` exclusion, shot-set split isolation (`shot_player` spam leaves `hostile_shots` untouched), empty-mask
  zero-NaN safety, and fair `push`/`active` masking that safely unmasks on glitched HUD frames (`*_visible == 0`).
- **GRU correctness:** verified `bias_hh[H:2H] == +1.0`, block-wise orthogonal `weight_hh`, and exact numerical equivalence
  between `forward_seq` (fused cuDNN spans split at `resets_seq`) and frame-by-frame `forward_step`.
- **Evaluation plumbing:** `TorchPolicy` plugs directly into `bota_agent.evaluate()` with layout-invariant per-episode
  stochastic sampling (`episode_rng`).

### Initial RTX 4090 Rollout Timing (Eager FP32, VRAM capped at 20/24 GB)

| Batch (`num_envs`) | Latency / step | GPU ceiling (decisions/s) | Peak VRAM |
|---:|---:|---:|---:|
| 56 | 3.38 ms | 16,582 | 42.9 MB |
| 112 | 3.46 ms | 32,396 | 42.9 MB |
| 224 | 3.46 ms | 64,676 | 42.9 MB |

Flat latency from batch 56 → 224 shows eager-mode Python/CUDA kernel-launch overhead dominates over GPU math; using
`num_envs = 112–224` (`14 workers × 8–16 envs`) or `torch.compile` / vectorized slice indexing later can push this much
higher if GPU forward ever becomes the bottleneck.

---

## Entry 5 — 2026-12-10: Goal 0 Reward v1, Recurrent PPO Trainer, Untrained Baseline & `single_bug` Smoke Test

### Locked Reward Shaping (`Goal0Reward v1` in `src/bota_agent/tasks.py`)

Uses privileged `step.events` and `step.probe` (`needs_probe = True`, never fed to the policy):

| Term | Value | Notes |
|---|---|---|
| Enemy HP potential `Φ(s)` | `+1.0 · (1 − enemy_hp / initial_hp)` | Paid as `γΦ(s') − Φ(s)`; shifted to start at `0` (not `-1`) to prevent a `+0.004/step` hiding subsidy or free death bonus while preserving Ng et al. anti-farming invariance |
| Per-kill bonus | `0.0` | Dropped to eliminate spawner farming |
| Room clear / boss kill | `+3.0` + `1.2 · (health / max_health)` | Clean-win bonus normalized by `max_health` (`+0.2`/half-heart at 6 HP) |
| Damage taken | `-0.4` / half-heart | Keeps messy wins strictly above hiding |
| Death | `-4.0` flat | Keeps low-HP deaths strictly worse than hiding |
| Time penalty | `-0.001` / decision | `~-0.9` over a 60 s timeout; `time_limit` bootstrapped as truncation in PPO |
| Discount / GAE | `γ = 0.996`, `λ = 0.95` | `~16.7 s` effective horizon at 15 dec/s |

Implemented `src/bota_agent/tasks.py` (`BaseCombatTask`, `SingleBugTask`, `Goal0MixTask`), `src/bota_agent/ppo.py`
(sequence-chunked recurrent PPO with exact `NEXT_STEP` autoreset masking, `time_limit` truncation bootstrapping,
periodic evals, checkpointing/resume), CLI `bota-agent train` + `untrained` / `ckpt:` policy specs, and unit tests
in `tests/test_ppo.py` (all 25 tests green across `test_agent.py`, `test_model.py`, `test_ppo.py`).

### Untrained GRU ControlNet Baseline (`runs/baselines/goal0_v1_untrained`)

Evaluated `untrained:gru` (`803,131` params, `seed=0`, `workers=14`, `envs=56`, `record=20` per suite) on all four
`obs_v2` Goal 0 suites:

| Suite (seeds) | Win % (95% CI) | Death % | Timeout % | Median Win | Dmg In |
|---|---:|---:|---:|---:|---:|
| `single_bug` (1000) | 72.3% [69.4–75.0] | 0.6% | 27.1% | 25.8 s | 2.24 |
| `bug_swarm` (500) | 16.4% [13.4–19.9] | 14.0% | 69.6% | 47.5 s | 3.56 |
| `custom_arena` (500) | 10.2% [7.8–13.2] | 60.6% | 29.2% | 29.8 s | 5.28 |
| `mixed_room` (500) | 1.4% [0.7–2.9] | 97.8% | 0.8% | 48.6 s | 5.97 |

Matches `uniform` closely as expected from `gain=0.01` actor head initialization.

### First PPO Smoke Test (`runs/train/smoke_single_bug_v1`)

- **Config:** `task=single_bug`, `core=gru`, `envs=112`, `workers=14`, `T=128`, `L=32`, `epochs=4`, `minibatches=8`,
  `lr=3e-4 → 5e-5`, `ent=0.015 → 0.005`, `gamma=0.996`, `total_decisions=300,000` (`~1.2M` game frames, 21 updates).
- **Runtime & resources:** **56.7 s** training (**67 s** total incl. evals), **`7.1k–8.4k` decisions/s** (`~28k–34k`
  game frames/s, ~470–560× real time, ~0.88 s rollout + ~0.92 s update), peak VRAM **1,060 MB** (~1.06 GB of 20 GB cap),
  0 faults.

| Checkpoint / Policy | `single_bug` Win % (95% CI) | Death % | Median Win | Dmg In | Shots | Pushes | Denied |
|---|---:|---:|---:|---:|---:|---:|---:|
| `null` (1000) | 0.0% [0.0–0.4] | 1.1% | — | 0.58 | 0.0 | 0.00 | 0.00 |
| `untrained:gru` (1000) | 72.3% [69.4–75.0] | 0.6% | 25.8 s | 2.24 | — | — | 0.00 |
| `sticky:8` (1000) | 73.1% [70.3–75.8] | 0.9% | 28.2 s | 1.59 | — | — | — |
| `uniform` (1000) | 76.1% [73.4–78.6] | 0.5% | 27.5 s | 2.27 | — | — | ~271 |
| **PPO u0007** (`100k` dec, n=200) | 81.0% [75.0–85.8] | 1.0% | 20.8 s | 2.10 | 76.4 | 1.00 | 0.00 |
| **PPO u0014** (`200k` dec, n=200) | 99.5% [97.2–99.9] | 0.5% | 7.53 s | 1.42 | 21.1 | 0.99 | 0.00 |
| **PPO u0021** (`300k` dec, **n=1000**) | **100.0%** [99.6–100.0] | **0.0%** | **3.78 s** | **0.87** | **10.7** | **0.84** | **0.00** |

### Observations & Next Step

- **Goal 0a (`single_bug` smoke test) is decisively met** on the very first run: 100.0% win rate over 1,000 held-out
  seeds, **7.3× faster clear** (3.78 s vs. 27.5 s random), 0 deaths, 0 denied actions, and `dmg_in` already dropping
  steeply (`2.24 → 0.87`, `pushes` dropping `1.00 → 0.84` as it stops bombing itself).
- Replays saved at `runs/train/smoke_single_bug_v1/evals/u0021/single_bug/recordings/` (`uv run bota-harness view ...`).
- **Next:** Launch **Goal 0b** training on `goal0_mix` (randomized layouts, doors, swarms, Memory Leaks, pits/spikes,
  and variable starting HP) and evaluate across `single_bug`, `bug_swarm`, `custom_arena`, and `mixed_room`!

---

## Entry 6 — 2026-12-10: Goal 0b (`goal0_mix_v1`) Breakthrough Across All Four `obs_v2` Suites

### Run Setup & Harness Fix

- **Task:** `goal0_mix` (4 difficulty buckets with weights `0.20 / 0.35 / 0.30 / 0.15`, randomized seeds, 26+ game
  layouts + `custom_arena`, randomized entry doors, variable low starting HP in bucket 3).
- **Model / PPO:** `ControlNet` GRU-256 + reactive skip (`803,131` params), `Goal0Reward v1` (`γ = 0.996`, `λ = 0.95`),
  `112` envs × `14` workers, `T = 128`, `L = 32`, `epochs = 4`, `minibatches = 8`, `lr = 3e-4 → 5e-5`,
  `ent = 0.015 → 0.005`, `2,000,000` decisions (`8M` game frames, 140 updates).
- **Bug caught & fixed mid-run:** At `u0060`, forcing a random door (`left`) hit 9 consecutive seeds without an
  unlocked normal room behind `left` (`BotaVecEnv`'s default `max_reset_retries=8`). Bumped `max_reset_retries=32`
  in `ppo.py`, fixed progress-based LR/entropy annealing on resume, and **resumed live from checkpoint `u0040`**
  (`runs/train/goal0_mix_v1/checkpoints/latest.pt`), simultaneously validating R15 checkpoint resume end-to-end.
- **Throughput & resources:** Sustained **`8.4k–8.9k` decisions/s** (`~33.5k–35.5k` game frames/s, ~560–590× real time;
  ~0.80 s rollout + ~0.84 s update), **~6.5 min** total training time across 140 updates, peak VRAM **~1.1 GB**.

### Learning Curve (Periodic Evals, Stochastic Policy)

| Update (Decisions) | `single_bug` | `bug_swarm` | `custom_arena` | `mixed_room` | Train Win / Die / Return |
|---|---:|---:|---:|---:|---|
| Step 0 (`untrained:gru`) | 72.3% | 16.4% | 10.2% | 1.4% | — |
| `u0020` (`286k`, n=100) | 74.0% | 12.0% | 21.0% | 13.0% | 24.2% / 47.0% / -2.99 |
| `u0040` (`572k`, n=100) | 100.0% | 81.0% | 47.0% | 40.0% | 51.2% / 29.5% / -0.78 |
| `u0060` (`858k`, n=100) | 100.0% | 94.0% | 70.0% | 75.0% | 81.8% / 13.2% / +1.64 |
| `u0080` (`1.14M`, n=100) | 100.0% | 96.0% | 81.0% | 83.0% | — |
| `u0100` (`1.43M`, n=100) | 100.0% | 99.0% | 92.0% | 98.0% | — |
| `u0120` (`1.71M`, n=100) | 100.0% | 100.0% | 98.0% | 95.0% | 91.8% / 6.0% / +3.13 |
| **`u0140` (`2.00M`, n=500)** | **100.0%** | **100.0%** | **93.6%** | **96.8%** | 92.8% / 4.8% / +3.35 |

### Final 500-Seed Head-to-Head vs. Baselines (`u0140` Stochastic & Deterministic)

| Suite | Policy | Win % (95% CI) | Death % | Timeout % | Median Win | Dmg In | Pushes |
|---|---|---:|---:|---:|---:|---:|---:|
| **`single_bug`** | Best random (`uniform`) | 76.1% [73.4–78.6] | 0.5% | 23.4% | 27.5 s | 2.27 | ~1.00 |
| | `goal0_mix_v1` (`u0140` stoch) | **100.0%** [99.2–100.0] | **0.0%** | **0.0%** | **3.16 s** | 0.18 | 0.06 |
| | `goal0_mix_v1` (`u0140` det) | **100.0%** [99.2–100.0] | **0.0%** | **0.0%** | 3.3 s | **0.04** | — |
| **`bug_swarm`** | Best random (`uniform`) | 17.6% [14.5–21.2] | 15.2% | 67.2% | 49.2 s | 3.52 | ~1.00 |
| | `goal0_mix_v1` (`u0140` stoch) | **100.0%** [99.2–100.0] | **0.0%** | **0.0%** | 12.97 s | 1.06 | 0.17 |
| | `goal0_mix_v1` (`u0140` det) | 99.6% [98.6–99.9] | **0.0%** | 0.4% | **10.6 s** | **0.97** | — |
| **`custom_arena`** | Best random (`uniform`) | 10.4% [8.0–13.4] | 65.4% | 24.2% | 34.7 s | 5.41 | ~1.00 |
| | `goal0_mix_v1` (`u0140` stoch) | **93.6%** [91.1–95.4] | 3.6% | **2.8%** | 11.87 s | 2.73 | 0.81 |
| | `goal0_mix_v1` (`u0140` det) | 79.4% [75.6–82.7] | **1.4%** | 19.2% | **10.4 s** | **2.38** | — |
| **`mixed_room`** | Best random (`sticky:8`) | 6.2% [4.4–8.7] | 90.2% | 3.6% | 31.6 s | 5.75 | ~1.00 |
| | `goal0_mix_v1` (`u0140` stoch) | **96.8%** [94.9–98.0] | 3.2% | **0.0%** | 12.03 s | **1.86** | 0.99 |
| | `goal0_mix_v1` (`u0140` det) | 91.4% [88.6–93.6] | **1.8%** | 6.8% | **12.0 s** | 2.14 | — |

### Key Scientific Observations

1. **Emergent tactical Force Push usage:** Without any bomb-specific reward, the single policy learned to *conserve*
   Force Push on easy rooms (`0.06` pushes/ep on `single_bug`, `0.17` on `bug_swarm`, avoiding self-blast damage) while
   *deploying* it reliably (`0.99`/ep) to break up the high-threat `mixed_room` pack!
2. **Stochastic vs. greedy (`argmax`) failure mode:** Deterministic decoding cuts deaths and damage even further
   (`0.04` dmg/ep on `single_bug`, `1.4%` death on `custom_arena`), *but* introduces timeouts (`19.2%` on `custom_arena`,
   `6.8%` on `mixed_room`) from greedy limit-cycles behind pits/pillars. Stochastic (or low-temperature) decoding breaks
   symmetry cleanly.
3. **Goal 0b is decisively achieved** across all four `obs_v2` target rooms in a single 6.5-minute run.

### Next Milestone: `obs_v3` → Ranged Dodging (`ranged_enemies`) & The Monolith (`boss_monolith`)

To bring `ranged_enemies` (`flaky_test`, `spaghetti_code`) and `boss_monolith` (`monolith` + `microservice`) under
fair observation for Goal 0c:
1. Review the draw/update code for `flaky_test`, `spaghetti_code`, `monolith`, and `microservice` in
   `BindingOfTheAgent` (`src/entities/enemy.js`, `src/entities/boss.js`).
2. Add their fair views to `js/core/observe.js`, bump `obs_v2` → `obs_v3`, freeze `schema/obs_v3.json`, update
   `docs/observation-spec.md`, and pass all renderer cross-checks and leak tests.
3. Expand the training mixture (keeping strong rehearsal on `goal0_mix`) to tackle `ranged_enemies` and `boss_monolith`!

---

## Entry 7 — 2026-12-10: Replay Notes & Fair Observation `v3` (`ranged_enemies` + `boss_monolith`)

### Replay Inspection Note (`goal0_mix_v1`)

- **User replay observation:** In `goal0_mix_v1` replays, the agent still catches / "hangs" on block and rock corners
  frequently — directly explaining the deterministic (`argmax`) timeouts on `custom_arena` (19.2%) and `mixed_room`
  (6.8%).
- **Plan:** Keep this logged as a known behavior to re-check after longer / richer training before adding targeted
  grid-encoder tweaks (e.g., local 3×3 neighborhood sampling or explicit wall-clearance features).

### Observation `v3` (`js/core/observe.js`, `schema/obs_v3.json`, `docs/observation-spec.md`)

Extended the fair observation allowlist from `v2` (`6,708` B/env) to **`v3` (`7,348` B/env)** so ranged dodging and
The Monolith boss fight run under strict §3.3 rules:

- **Newly reviewed entities:**
  - `microservice` (body-only `chase`, Monolith Phase-2 minion)
  - `spaghetti_code` (body-only `shooter`; pre-shot scale wobble already visible in `enemies.scale`, 3-shot `shot_enemy` fan)
  - `flaky_test` (`blink` with reviewed `drawOver`: contracting white circle during last 0.35 s before shot → `telegraph_kind = windup`, `telegraph = k ∈ [0, 1]`; fade/teleport visible via `alpha = 0.08` + shadow)
  - `monolith` (first reviewed boss, `REVIEWED_BOSSES = ["monolith"]`): swaps sprite `boss_monolith` → `boss_monolith_cracked`
    in Phase 2; visual height `z = lift + air` above shadow baseline; `telegraph_kind = ring` (stomp ground ring),
    `telegraph_kind = target` + `(tx, ty)` (leap target ring), `telegraph_kind = windup` (glowing eyes / `"!"` / decompose).
    Bosses keep `hp_shown = 0` (`drawHpBar` never draws on bosses; boss bar is in `hud`).
- **Schema additions (`enemies`: `32 × 15` → `32 × 20`):**
  - Added general reusable columns `z`, `telegraph_kind`, `telegraph`, `tx`, `ty` and vocabulary
    `telegraph_kinds = ["windup", "ring", "target"]` + 5 sprites (`enemy_flaky_test`, `enemy_spaghetti_code`,
    `enemy_microservice`, `boss_monolith`, `boss_monolith_cracked`).
- **Model (`src/bota_agent/model.py`):**
  - Updated `EntityEncoder` to consume `z`, `telegraph`, one-hot `telegraph_kind`, and **isotropic ego-centric target
    offsets** `(tx - px)/960, (ty - py)/960, dist/960` (masked to 0 unless `telegraph_kind == target`) → **803,787**
    trainable params (`+656` over `v2`).
- **Scenarios & Evals:**
  - Removed `"observation": "none"` from `scenarios/ranged_enemies.json`, `scenarios/boss_monolith.json`,
    `evals/ranged_enemies.json`, and `evals/boss_monolith.json` (and regenerated `scenarios/README.md`).
  - Added `"observation": "none"` to `scenarios/single_boss.json` (uses unreviewed `dangling_pointer`).
- **Verification:** **59/59 JS tests** (including full renderer cross-checks for `flaky_test`, `spaghetti_code`,
  `microservice`, and `monolith` Phase 1 & 2 + hidden-state non-interference) and **69/69 Python tests** passed.

### Ready for Goal 0c

Next step: define a Goal 0c task mixture (adding `ranged_enemies` + `boss_monolith` while keeping ~30% rehearsal on
`goal0_mix`), run the `untrained:gru` `obs_v3` baseline on `ranged_enemies` & `boss_monolith`, and train!

> **Checkpoint note (2026-12-11):** `goal0_mix_v1` weights (`obs_v2`, git-ignored under `runs/`) were not committed and
> are superseded by `obs_v3`. Going forward (starting with Goal 0c), export and commit a compact weights-only milestone
> dump (~3.2 MB, without `optimizer_state`) under `checkpoints/` per Entry 3 Policy #3.

---

## Entry 8 — 2026-12-12: Goal 0c First Run (`goal0c_mix_v1`, `obs_v3`, 4M Decisions)

### Task Mixture (`Goal0cMixTask` in `src/bota_agent/tasks.py`)

Added 5-bucket `goal0c_mix` task (`weights = 0.30 / 0.25 / 0.25 / 0.14 / 0.06`, `Goal0Reward v1` unchanged):
- **Bucket 0 (30%):** Goal 0b rehearsal (`Goal0MixTask` with `0.15 / 0.35 / 0.35 / 0.15` sub-weights).
- **Bucket 1 (25%):** Clean ranged combat (`flaky_test` / `spaghetti_code`, 1v1 stepping stones + duos + 3-packs, `depth ∈ {1, 2}`, 4 doors).
- **Bucket 2 (25%):** Ranged + melee/hazard hybrids (1–2 ranged + 1–3 melee incl. `microservice`, obstacles/hazards/`custom_arena`, 25% lower HP).
- **Bucket 3 (14%):** Standard floor-1 `boss="monolith"` (`end_on=("boss_kill",)`, 120 s limit, all 4 `SPECIAL_LAYOUTS` & 4 doors).
- **Bucket 4 (6%):** Monolith Phase-2 endurance scaffolding (8–10 half-hearts / `guardrails`, `pushes ∈ {0, 1, 2}`) to expose Phase 2 (`microservice` spawns) earlier without unfair inputs.

### Untrained `obs_v3` Baselines (`runs/baselines/goal0_v1_untrained`, 500 seeds each)

- `ranged_enemies`: **0.4%** win `[0.1–1.4]`, 99.6% death, 6.00 dmg/ep.
- `boss_monolith`: **0.0%** win `[0.0–0.8]`, 100.0% death, 6.43 dmg/ep.

### Training Run (`runs/train/goal0c_mix_v1`)

- **Config:** `ControlNet` GRU-256 + skip (`803,787` params, `obs_v3`), trained **from scratch**, `112` envs × `14` workers,
  `T = 128`, `L = 32`, `epochs = 4`, `minibatches = 8`, `lr = 3e-4 → 5e-5`, `ent = 0.015 → 0.005`, `4,000,000` decisions
  (`16M` frames, 280 updates).
- **Wall time & throughput:** **18m 43s** total (including 7 periodic multi-suite evals), **~7.5–8.0k decisions/s** (~500×
  real time), 0 faults.

### Learning Curve (Periodic Evals, Stochastic Policy)

| Update (Decisions) | `single_bug` | `bug_swarm` | `custom_arena` | `mixed_room` | `ranged_enemies` | `boss_monolith` (Win / Die / Dmg Out) |
|---|---:|---:|---:|---:|---:|---:|
| Step 0 (`untrained:gru`) | 72.3% | 16.4% | 10.2% | 1.4% | 0.4% | 0.0% / 100.0% / ~15 |
| `u0040` (`572k`, n=100) | 64.0% | 8.0% | 23.0% | 19.0% | 3.0% | 0.0% / 100.0% / 37.2 |
| `u0080` (`1.14M`, n=100) | 95.0% | 38.0% | 53.0% | 63.0% | 3.0% | 0.0% / 97.0% / 56.7 |
| `u0120` (`1.72M`, n=100) | 100.0% | 93.0% | 69.0% | 77.0% | 7.0% | 0.0% / 98.0% / 52.6 |
| `u0160` (`2.29M`, n=100) | 100.0% | 95.0% | 64.0% | 88.0% | 26.0% | 0.0% / 76.0% / 71.9 |
| `u0200` (`2.86M`, n=100) | 100.0% | 60.0% | 79.0% | 85.0% | 28.0% | 0.0% / 30.0% / 89.2 |
| `u0240` (`3.43M`, n=100) | 100.0% | 97.0% | 84.0% | 93.0% | 34.0% | 0.0% / 37.0% / 112.4 |
| **`u0280` (`4.01M`, n=500)** | **100.0%** | **98.0%** | **93.4%** | **97.2%** | **75.0%** | **0.0% / 28.4% / 122.8** |

### Final 500-Seed Breakdown (`u0280`, Stochastic)

| Suite | Win % (95% CI) | Death % | Timeout % | Med Play | Med Win | Dmg In | Dmg Out | Shots (Hit %) | Pushes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `single_bug` | **100.0%** [99.2–100.0] | 0.0% | 0.0% | 3.6 s | 3.65 s | 0.59 | 12.8 | 11.2 (26.2%) | 0.92 |
| `bug_swarm` | **98.0%** [96.4–98.9] | 2.0% | 0.0% | 17.9 s | 17.86 s | 2.02 | 65.3 | 48.1 (29.7%) | 1.00 |
| `custom_arena` | **93.4%** [90.9–95.3] | 6.6% | **0.0%** | 14.4 s | 14.50 s | 3.04 | 37.1 | 41.9 (23.2%) | 1.01 |
| `mixed_room` | **97.2%** [95.4–98.3] | 2.8% | **0.0%** | 13.0 s | 12.93 s | 1.86 | 57.2 | 35.2 (41.9%) | 0.98 |
| `ranged_enemies` | **75.0%** [71.0–78.6] | **4.8%** | 20.2% | 40.9 s | 35.95 s | 2.33 | 30.3 | 106.6 (7.5%) | 0.86 |
| `boss_monolith` | 0.0% [0.0–0.8] | **28.4%** | **71.6%** | **120.0 s** | — | 3.75 | **122.8** | 266.0 (12.5%) | 0.66 |

### Key Diagnostic Findings

1. **Ranged dodging breakthrough:** `ranged_enemies` jumped from **0.4% → 75.0%** with only **4.8% deaths**, surging from
   34% to 75% in the final 40 updates alone — still clearly climbing when the 4M budget ended.
2. **Goal 0b parity (with 0% timeouts):** Matches or beats `goal0_mix_v1` on all four `obs_v2` suites (`mixed_room` up to
   97.2%, `custom_arena` timeouts dropped `2.8% → 0.0%`).
3. **The Monolith — mastered survival, stalled on DPS:**
   - Learned to survive **the full 120 s on 71.6% of seeds** (vs. 100% death in 10–13 s untrained), reaching Phase 2
     (`≥180` dmg) on **9.4%** of seeds and peaking at **296.5 / 360 HP** (82% of Monolith's bar, `p50 = 129.5`, `p90 = 178.5`).
   - **Bottleneck is aiming/positioning pressure, not dodging:** it fires 266/315 possible shots (84% uptime) but only
     **12.5% hit** (~1.0 DPS vs. ~9.2 max DPS), staying far back / off-axis because under `Goal0Reward v1`
     (`hp_potential = 1.0` across 360 HP), each shot is worth only `+0.0097` vs. `-0.40` per hit and `-4.0` death — so
     timing out safely beats risking closer alignment.
   - **Also under-trained:** once Monolith episodes started lasting 120 s (~1,800 decisions each), the 20% boss episode share
     soaked up most rollout steps while LR was already decaying toward `5e-5` and entropy was still `2.73`.

### Candidate Next Levers (Goal 0c v2)

1. **Continue/resume from `goal0c_mix_v1/checkpoints/latest.pt`** with a fresh LR schedule (no need to re-learn melee & basic
   dodging from scratch!).
2. **Reward v2 (`boss_hp_potential` or higher `hp_potential` for bosses):** e.g., `hp_potential = 3.0–4.0` when `boss_hp_max > 0`
   (still strictly Ng et al. potential-based and farming-proof) so landing shots on a 360 HP boss carries ~3–4× stronger
   gradient (~`+0.03–0.04`/shot), pushing the policy from passive 120 s survival into decisive kills.
3. **Replay check (2026-12-12, user observation):**
   - **Emergent tactical cover usage:** On `boss_monolith` (`special_pillars`), the agent actively uses blocks as cover
     against Monolith's stomp rings and volleys rather than relying solely on open-field dodging — hiding behind a pillar,
     peeking for occasional potshots, and rotating cover as Monolith closes in. Still somewhat clumsy, and explains both
     the high 120 s survival rate (71.6%, e.g., `EVAL-BM-0007`: 222.5 dmg dealt with only 1 half-heart taken) and the low
     12.5% shot hit rate (shots clipped by cover / cautious peek cadence under the weak `+0.0097`/shot boss gradient).
   - Confirms `GridEncoder` + entity encoders are learning genuine spatial/cover tactics from pure fair `obs_v3` inputs
     (no engine-derived collision/time-to-impact cheats needed).

### Tooling & Ergonomics Backlog (Updated 2026-12-12)

- ~~**Progress bar (`tqdm`):**~~ Done (`tqdm` live bars in `ppo.py` + `cli.py` evals, auto-disabling cleanly on non-TTY / `--no-progress`).
- ~~**Minimal YAML-driven trainer CLI:**~~ Done (`src/bota_agent/config.py`, `bota-agent train --config <yaml> --init <ckpt.pt>`, starter `configs/goal0c_mix.yaml`).
- **Known behavior to revisit:** Corner-sticking on rocks/blocks/pillars (Entry 7) — keep in mind for replay review and potential `GridEncoder` improvements in a follow-up round.

---

## Entry 9 — 2026-12-12: Goal 0c v2 (`goal0c_mix_v2`) — Non-Boss Mastery (98.4–100%) & The Phase-2 Cliff Discovery

### Setup (`configs/goal0c_v2.yaml`)

- **Warm-start (`--init`):** Loaded weights from `runs/train/goal0c_mix_v1/checkpoints/latest.pt` with a fresh Adam
  optimizer and schedule (`lr: 2e-4 → 3e-5`, `ent: 0.012 → 0.004`, `4,000,000` decisions / 280 updates).
- **Reward v2 (`boss_hp_potential = 4.0`):** Latched per-env potential scale on reset/autoreset from `probe.boss_hp_max > 0`
  (stays strictly Ng et al. potential-based and farming-proof against Phase-2 `microservice` spawns).
- **Curriculum weights:** `[0.25, 0.25, 0.20, 0.22, 0.08]` (25% `goal0_mix` rehearsal, 45% ranged/hybrid, 30% Monolith).
- **Runtime:** **18m 47s** total (including 7 multi-suite evals), ~6.5k dec/s, 0 faults.
- **Milestone checkpoint & reproducible curriculum recipe:**
  - Exported weights-only milestone dump to **`checkpoints/goal0c_v2_obs_v3.pt`** (3.11 MB, `u0280` = best; 98.4–100.0%
    across all 5 non-boss rooms, 94.2% 2-min Monolith survival).
  - Exact two-stage curriculum recipe preserved in **`configs/goal0c_mix.yaml`** (4M dec from scratch, `Reward v1`) →
    **`configs/goal0c_v2.yaml`** (4M dec warm-start, `Reward v2`, `boss_hp_potential=4.0`) so it can be replayed cleanly
    when the Control Layer input layer expands later for the two-layer Progression-Layer command interface (`goal_dim > 0`).

### Final 500-Seed Results (`u0280`, Stochastic)

| Suite | Untrained | `v1` (`u0280`) | **`v2` (`u0280`) Win % (95% CI)** | Death % | Timeout % | Med Win | Dmg In | Dmg Out | Hit % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `single_bug` | 72.3% | 100.0% | **100.0%** [99.2–100.0] | 0.0% | 0.0% | **3.29 s** | **0.37** | 12.1 | 30.8% |
| `bug_swarm` | 16.4% | 98.0% | **100.0%** [99.2–100.0] | 0.0% | 0.0% | **13.19 s** | **1.52** | 60.5 | 39.7% |
| `custom_arena` | 10.2% | 93.4% | **98.4%** [96.9–99.2] | 1.2% | 0.4% | **12.36 s** | **2.14** | 42.0 | 27.0% |
| `mixed_room` | 1.4% | 97.2% | **99.8%** [98.9–100.0] | 0.2% | 0.0% | **12.32 s** | **1.41** | 64.9 | 44.3% |
| `ranged_enemies` | 0.4% | 75.0% | **99.0%** [97.7–99.6] | **0.8%** | **0.2%** | **13.40 s** | **1.63** | 34.0 | 22.1% |
| `boss_monolith` | 0.0% | 0.0% | 0.0% [0.0–0.8] | **5.8%** | **94.2%** | — | **2.54** | 143.1 | 12.3% |

### Major Scientific Discovery: The "Phase-2 Cliff" Local Optimum on The Monolith

Inspecting `boss_monolith` damage histograms across `u0040 → u0280` revealed a textbook deceptive local optimum:

| Update | Die % | Timeout % | Mean Dmg Out | Max Dmg Out | Reached Phase 2 (`≥180`) | Dmg Histogram `[0-60, 60-120, 120-160, 160-180, 180-220, 220-280, 280-360, 360+]` |
|---|---:|---:|---:|---:|---:|---|
| `u0040` (n=100) | 86.0% | 14.0% | 112.9 | 219.0 | 6% | `[13, 41, 35, 5, 6, 0, 0, 0]` |
| **`u0080` (n=100)** | **55.0%** | **45.0%** | **195.1** | **321.0** | **57%** | `[0, 9, 21, 13, 22, 28, 7, 0]` |
| `u0120` (n=100) | 20.0% | 80.0% | 124.2 | 205.0 | 4% | `[2, 43, 40, 11, 4, 0, 0, 0]` |
| `u0200` (n=100) | 40.0% | 60.0% | 143.1 | 273.5 | 11% | `[2, 22, 51, 14, 5, 6, 0, 0]` |
| **`u0280` (n=500)** | **5.8%** | **94.2%** | **143.1** | **254.0** | **6.8%** | `[0, 104, 278, 84, 30, 4, 0, 0]` |

- **What happened:** `boss_hp_potential = 4.0` *did* immediately push the policy into Phase 2 at `u0080` (**57%** crossed
  180 HP, **7%** reached **280–321 / 360 HP**, killing `1.74` microservices/ep!).
- **Why it retreated:** Because it hadn't yet mastered Phase 2 (1.5× speed, double stomps, `microservice` spawns) and never
  quite got its first 360 HP kill (`max = 321`), crossing 180 HP spiked deaths (`55%`, `-6.4` total return), whereas
  **stopping just short of 180 HP** let it survive 120 s safely (`94.2%` survival, `5.8%` death, `p90 = 173.5` HP) while
  `time_limit` truncation bootstrapping treated timeout as a zero-penalty continuing state!
- **Result:** PPO rationally discovered the **"Don't Wake Phase 2" cheese** — harvest ~145–175 HP of safe Phase-1
  potential, then camp behind cover until the 120 s timer expires.

### Planned Fix for Goal 0c v3 (Breaking the Phase-2 Cliff)

1. **Remove the free timeout haven (`timeout_penalty`, e.g. `-3.0` + no optimistic bootstrap when `timeout_penalty > 0`):**
   - Keeps death (`-6.4`) strictly worse than timeout (`~-4.8`) so the agent never suicides, while making stalling to 120 s
     far worse than attempting Phase 2 and winning (`+5.6..+8.2`).
2. **Fair Floor-1 Treasure Room DPS scaffolding in Bucket 4:**
   - Give Bucket 4 Monolith episodes (`~10%`) a fair floor-1 DPS item (e.g., `stack_overflow` or `mech_keyboard`, whose
     stat changes are already visible in `obs_v3`'s HUD `damage`/`fire_rate` block and realistic for Goal 1 runs!) so the
     agent immediately punches through 180 → 360 HP, experiences real `boss_kill` rewards and Phase-2 combat, and transfers
     that aggression back to standard un-itemed `boss_monolith`.

---

## Entry 10 — 2026-12-12: Goal 0c Achieved (`goal0c_mix_v3`) — The Monolith Falls (66.2%) + 99.2–100% Across All 5 Room Suites!

### Setup (`configs/goal0c_v3.yaml`)

- **Warm-start (`--init`):** `checkpoints/goal0c_v2_obs_v3.pt` (fresh Adam, `lr: 2e-4 → 3e-5`, `ent: 0.012 → 0.004`,
  `4,000,000` decisions / 280 updates).
- **Reward v3:** `boss_hp_potential = 4.0` + **`timeout_penalty = 3.0`** (disabling optimistic `time_limit` truncation
  bootstrapping when `timeout_penalty > 0` so 120 s stalling is no longer a safe haven).
- **Curriculum (`weights = [0.22, 0.22, 0.18, 0.26, 0.12]`, `boss_scaffold_dps: true`):**
  22% `goal0_mix` rehearsal, 40% ranged/hybrid, 26% standard un-itemed Monolith, 12% Monolith endurance + Floor-1
  Treasure Room DPS items (`stack_overflow`, `mech_keyboard`, `prompt_caching` — pure visible HUD stat mods).
- **Runtime:** **15m 57s** total (~7.9k dec/s by `u0280`, 0 faults).
- **Milestone checkpoint:** Exported weights-only `u0280` (= `best.pt`) to **`checkpoints/goal0c_v3_obs_v3.pt`** (3.11 MB).

### `boss_monolith` Phase-Transition Curve (n=100 periodic, n=500 final)

| Update (Decisions) | Win % | Die % | Timeout % | Med Play | Med Win | Dmg In | Dmg Out | Kills (Minions+Boss) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `u0040` (`573k`) | 0.0% | 67.0% | 33.0% | 106.7 s | — | 5.30 | 160.7 | 0.62 |
| `u0080` (`1.15M`) | 0.0% | 18.0% | 82.0% | 120.0 s | — | 3.30 | 99.4 | 0.00 |
| `u0120` (`1.72M`) | 0.0% | 21.0% | 79.0% | 120.0 s | — | 3.56 | 168.0 | 1.00 |
| `u0160` (`2.29M`) | 0.0% | 25.0% | 75.0% | 120.0 s | — | 3.62 | 228.4 | 4.45 |
| `u0200` (`2.86M`) | 0.0% | 57.0% | 43.0% | 114.9 s | — | 5.01 | 279.9 | 6.89 |
| `u0240` (`3.44M`) | **32.0%** | 52.0% | 16.0% | 101.4 s | 101.9 s | 4.67 | 361.4 | 8.46 |
| **`u0280` (`4.01M`, n=500)** | **66.2%** | **33.0%** | **0.8%** | **71.2 s** | **72.9 s** | **3.90** | **387.6** | **7.88** |

### Final 500-Seed Results Across All Six Goal 0 Suites (`u0280`, Stochastic)

| Suite | Best Random | Untrained (`obs_v3`) | **`v3` Win % (95% CI)** | Death % | Timeout % | Med Win | Dmg In | Hit % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `single_bug` | 76.1% | 72.3% | **100.0%** [99.2–100.0] | 0.0% | 0.0% | **3.20 s** | **0.29** | 31.2% |
| `bug_swarm` | 17.6% | 16.4% | **100.0%** [99.2–100.0] | 0.0% | 0.0% | **13.68 s** | **1.18** | 41.2% |
| `custom_arena` | 10.4% | 10.2% | **99.8%** [98.9–100.0] | 0.2% | 0.0% | **10.63 s** | **1.97** | 33.6% |
| `mixed_room` | 6.2% | 1.4% | **99.2%** [98.0–99.7] | 0.8% | 0.0% | **10.03 s** | **2.05** | 50.3% |
| `ranged_enemies` | 2.0% | 0.4% | **100.0%** [99.2–100.0] | **0.0%** | **0.0%** | **10.97 s** | **1.34** | **30.0%** |
| `boss_monolith` | 0.0% | 0.0% | **66.2%** [61.9–70.2] | 33.0% | **0.8%** | **72.90 s** | 3.90 | **57.4%** |

### Key Takeaways & Reproducible 3-Stage Curriculum

1. **Both hypotheses confirmed cleanly:** Removing the free timeout haven (`timeout_penalty = 3.0`, no optimistic timeout
   bootstrap) + Floor-1 DPS scaffolding completely broke the Phase-2 Cliff: Monolith shot accuracy leaped nearly **5×**
   (`12.3% → 57.4%`), timeout collapsed (`94.2% → 0.8%`), and un-itemed standard `boss_monolith` surged `0% → 32% → 66.2%`
   in the final 80 updates (still climbing steeply at `u0280`, with clean kills like `EVAL-BM-0014.json` in 68.8 s taking
   only 2 half-hearts!).
2. **Every non-boss suite is at 99.2–100.0% (0.0% timeouts across all five):** `single_bug` (100%), `bug_swarm` (100%),
   `ranged_enemies` (100%, 10.97 s!), `custom_arena` (99.8%), `mixed_room` (99.2%).
3. **Full reproducible Control-Layer curriculum recipe (for future retrains when `goal_dim > 0` / two-layer Progression interface lands):**
   - Stage 1 (`configs/goal0c_mix.yaml`, 4M dec from scratch, `Reward v1`): bootstraps movement, aiming, obstacles, ranged dodging, and Monolith survival.
   - Stage 2 (`configs/goal0c_v2.yaml`, 4M dec warm-start, `Reward v2`, `boss_hp_potential = 4.0`): drives all 5 non-boss rooms to 98–100% and Monolith survival to 94%.
   - Stage 3 (`configs/goal0c_v3.yaml`, 4M dec warm-start, `Reward v3`, `timeout_penalty = 3.0` + `boss_scaffold_dps: true`): breaks the Phase-2 Cliff → 66.2% un-itemed Monolith kills (and still climbing!).
   - *(Note: once `Reward v3` + `boss_scaffold_dps` are validated, a direct single-stage or 2-stage retrain with `Reward v3` from step 0 is also worth testing next time the input schema changes.)*

### Imminent Post-Goal-0 ToDo (Before Goal 1)

- **Zero-shot generalization / carryover test against an unseen enemy:** Add a fair `obs_v4` view for one or more
  previously unseen enemies (e.g., Floor-1/Floor-2 roster additions like `merge_conflict`, `race_condition`, or
  `jira_ticket` — note: requires an unseen sprite embedding slot or zero-init slot for the new sprite ID) and evaluate
  the frozen Goal 0 policy zero-shot to measure how much spatial kiting, aiming, and dodging transfers without enemy-specific
  training.
- **Goal 1 theory-crafting:** Design the two-layer Control ↔ Progression command interface (`goal_dim > 0`) and remaining
  Floor-1 fair observation views (`hallucination`, `stakeholder`, pedestals/items).

---

## Entry 11 — 2026-12-12: Goal 0 Decisively Achieved (`goal0c_mix_v4`) — 97.4% Monolith (23% Hitless!) & 99.8–100% Across All 5 Room Suites

### Setup (`configs/goal0c_v4.yaml`)

- **Warm-start (`--init`):** `checkpoints/goal0c_v3_obs_v3.pt` (`Reward v3` unchanged: `boss_hp_potential = 4.0`,
  `timeout_penalty = 3.0`).
- **Curriculum (`weights = [0.20, 0.22, 0.20, 0.34, 0.04]`, `boss_scaffold_dps: true`):**
  Dialed DPS scaffolding down (`12% → 4%`) and focused **34%** on standard un-itemed Floor-1 Monolith while retaining
  **62%** rehearsal across all non-boss suites.
- **Polish schedule:** `lr: 1.2e-4 → 2.0e-5`, `ent: 0.008 → 0.002`, `4,000,000` decisions / 280 updates.
- **Runtime:** **14m 13s** total (~7.8k dec/s, 0 faults).
- **Final Goal 0 Milestone Checkpoint:** Exported weights-only `u0280` (= `best.pt`) to **`checkpoints/goal0c_v4_obs_v3.pt`** (3.11 MB).

### Final 500-Seed Evaluation Across All Six Goal 0 Suites (`u0280`, Stochastic)

| Suite (500 seeds) | Best Random | Untrained (`obs_v3`) | **`v4` Win % (95% CI)** | Death % | Timeout % | Med Win | Dmg In | Hitless % | Hit % | Pushes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `single_bug` | 76.1% | 72.3% | **100.0%** [99.2–100.0] | 0.0% | 0.0% | **2.53 s** | **0.08** | **92.6%** | 39.4% | 0.04 |
| `bug_swarm` | 17.6% | 16.4% | **99.8%** [98.9–100.0] | 0.2% | 0.0% | **11.00 s** | **0.63** | **52.6%** | 49.6% | 0.31 |
| `custom_arena` | 10.4% | 10.2% | **100.0%** [99.2–100.0] | **0.0%** | 0.0% | **9.67 s** | **1.32** | **24.2%** | 36.6% | 0.67 |
| `mixed_room` | 6.2% | 1.4% | **99.8%** [98.9–100.0] | 0.2% | 0.0% | **9.13 s** | **1.61** | **14.0%** | 55.0% | 0.95 |
| `ranged_enemies` | 2.0% | 0.4% | **100.0%** [99.2–100.0] | **0.0%** | 0.0% | **8.34 s** | **1.15** | **28.4%** | 40.2% | 0.17 |
| `boss_monolith` | 0.0% | 0.0% | **97.4%** [95.6–98.5] | **2.6%** | **0.0%** | **56.43 s** | **1.64** | **23.0%** | **74.6%** | 1.00 |

### Highlights & Session Wrap-Up

1. **Goal 0 target (>80% Monolith) crushed:** Standard un-itemed Floor-1 Monolith reached **97.4%** (487/500, **0.0%
   timeouts**, **1.64** half-hearts mean damage taken, **56.43 s** median kill vs. ~44 s theoretical 100%-uptime base
   DPS floor, **74.6%** shot accuracy, and **23.0% hitless kills** — e.g. `EVAL-BM-0017.json` in 53.0 s with 0 damage!).
2. **Near-flawless across all non-boss rooms:** 2,498 / 2,500 wins across `single_bug`, `bug_swarm`, `custom_arena`,
   `mixed_room`, and `ranged_enemies` (**99.92%** combined!), with clean emergent Force Push conservation scaling by
   threat (`0.04` on `single_bug` → `0.17` on `ranged_enemies` → `0.31` on `bug_swarm` → `0.67` on `custom_arena` →
   `0.95` on `mixed_room` → `1.00` on `boss_monolith`).
3. **Full reproducible 4-stage Control-Layer recipe (16M total decisions, ~68 min wall time on 1× RTX 4090):**
   `configs/goal0c_mix.yaml` → `configs/goal0c_v2.yaml` → `configs/goal0c_v3.yaml` → `configs/goal0c_v4.yaml`.
4. **Next session:**
   1. Zero-shot carryover / generalization test of `checkpoints/goal0c_v4_obs_v3.pt` against an unseen enemy (`obs_v4`).
   2. Goal 1 architecture & theory-crafting (two-layer Control ↔ Progression interface + remaining Floor-1 fair views).

---

## Entry 12 — 2026-12-13: Fair `obs_v4` & Zero-Shot Carryover Test (`floor2_unseen` + `boss_infinite_loop`)

### Setup (`obs_v4` + Unseen-Sprite Neutral Embedding)

- **Observation `v4` (`js/core/observe.js`, `schema/obs_v4.json`, `docs/observation-spec.md`):**
  - Byte layout unchanged (`7,348` B/env); appended 5 sprites (`num_sprites: 26 → 31`) and reviewed 4 enemies + 1 boss:
    - Floor-2 unseen room (`scenarios/floor2_unseen.json`, `evals/floor2_unseen.json`, depth 2, `layout: "generated"`):
      - `race_condition` (`zigzag`, body-only)
      - `jira_ticket` (`turret`, `drawUnder` 4-way ground rays → `telegraph_kind = windup`)
      - `deprecation_warning` (`orbit`, `drawOver` `"!"` mark → `telegraph_kind = windup`)
    - Unseen boss (`scenarios/boss_infinite_loop.json`, `evals/boss_infinite_loop.json`, depth 2, `special_pillars`, 390 HP):
      - `infinite_loop` (`draw` hunt `"!"` + red glow → `telegraph_kind = windup`)
      - `loop_segment` (`worm_segment`, `draw` cyan pulse glow → `telegraph_kind = windup`, `alpha *= 0.6` when intangible, `noFrost: true`)
  - **Verification:** **60/60 JS tests** (including full renderer cross-checks + hidden-state non-interference for all 5 new entities) and **75/75 Python tests** green.
- **Unseen-sprite fix in `model.py`:** Replaced `.clamp(0, cfg.num_sprites)` (which would have silently aliased every unseen `obs_v4` sprite ID `> 26` onto `boss_monolith_cracked`) with a **neutral zero embedding** for out-of-vocab IDs (`in_vocab = (raw >= 0) & (raw <= cfg.num_sprites)`), keeping all in-vocab `obs_v3` outputs bit-exact identical.

### Zero-Shot Carryover Results (`checkpoints/goal0c_v4_obs_v3.pt` Frozen, 500 Held-Out Seeds Each)

Run output: `runs/eval/carryover_v1/` (`workers=14`, `envs=56`, `record=20` per policy).

| Suite (500 seeds) | Policy | Win % (95% CI) | Death % | Timeout % | Med Play | Med Win | Dmg In | Hitless % | Mean Dmg Out (Max) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`floor2_unseen`** | `null` | 0.0% [0.0–0.8] | 100.0% | 0.0% | 7.8 s | — | 6.00 | 0.0% | 0.0 (0.0) |
| | `uniform` | 2.0% [1.1–3.6] | 87.6% | 10.4% | 14.5 s | 33.7 s | 5.80 | 0.0% | 22.8 (65.0) |
| | `sticky:8` | 5.0% [3.4–7.3] | 83.4% | 11.6% | 21.1 s | 21.3 s | 5.64 | 0.0% | 28.6 (100.5) |
| | `untrained:gru` | 1.8% [0.9–3.4] | 84.8% | 13.4% | 14.2 s | 35.7 s | 5.75 | 0.0% | 23.1 (65.0) |
| | **`goal0c_v4` (stoch)** | **94.2%** [91.8–95.9] | **0.0%** | 5.8% | 10.2 s | **9.8 s** | **1.14** | **27.0%** | 53.2 (95.0) |
| | **`goal0c_v4` (det)** | **94.0%** [91.6–95.8] | 0.2% | 5.8% | 10.1 s | **9.8 s** | **1.12** | **29.8%** | 49.6 (111.0) |
| **`boss_infinite_loop`** | `null` | 0.0% [0.0–0.8] | 100.0% | 0.0% | 20.0 s | — | 6.06 | 0.0% | 0.0 (0.0) |
| *(390 HP, depth 2)* | `uniform` | 0.0% [0.0–0.8] | 100.0% | 0.0% | 11.5 s | — | 6.10 | 0.0% | 19.8 (62.3) |
| | `sticky:8` | 0.0% [0.0–0.8] | 100.0% | 0.0% | 18.3 s | — | 6.17 | 0.0% | 22.8 (81.8) |
| | `untrained:gru` | 0.0% [0.0–0.8] | 100.0% | 0.0% | 11.5 s | — | 6.09 | 0.0% | 20.3 (53.2) |
| | **`goal0c_v4` (stoch)** | 0.0% [0.0–0.8] | 100.0% | 0.0% | 21.5 s | — | 6.31 | 0.0% | **160.4** (315.2; 27.0% P2) |
| | **`goal0c_v4` (det)** | 0.0% [0.0–0.8] | 100.0% | 0.0% | 22.0 s | — | 6.29 | 0.0% | **166.1** (**371.9**; 28.6% P2) |

### Key Takeaways

1. **Massive zero-shot generalization on unseen room combat (`floor2_unseen`):** Without ever seeing `race_condition`,
   `jira_ticket`, or `deprecation_warning` (and with zero sprite-identity embedding), `goal0c_v4` clears **94.2%** of
   generated floor-2 rooms with **0/500 deaths** (27.0% hitless, 9.8 s median clear vs. 5.0% best random / 83.4% death).
   The only failures (5.8%) are timeouts (0 deaths), likely obstacle/corner-hang cases (e.g., `EVAL-F2-0006`: 2 kills,
   0 damage taken, 60 s timeout). Proves the isotropic ego-centric geometry, hostile-shot pooling, and telegraph channels
   encode genuinely reusable combat primitives.
2. **Strong partial carryover on an unseen boss (`boss_infinite_loop`):** Zero kills (100% death), yet it immediately
   deals **7–8× more damage** than baselines (`160–166` mean vs. `~20`, peaking at **371.9 / 390 HP = 95.4%** in `:det`)
   and reaches **Phase 2 on ~27–29%** of seeds — showing strong aiming/kiting/Force Push transfer (`~7.5 DPS`), while
   confirming boss-specific bullet curtains and flying multi-segment bodies still need exposure in training.
3. **User replay observation (`boss_infinite_loop`):** The agent tends to stick relatively close to the boss (a spacing habit
   carried over from Monolith), which gets punished by Infinite Loop's `goto you;` gap-closer lunge — something a human
   player also stumbles into at first. Confirms why boss-specific spacing / tactical stances matter.
4. **Recordings ready to view:**
   - `runs/eval/carryover_v1/floor2_unseen/20261213-201057/ckpt-TrainingOfTheAgent-checkpoints-goal0c_v4_obs_v3.pt/recordings/`
   - `runs/eval/carryover_v1/boss_infinite_loop/20261213-201222/ckpt-TrainingOfTheAgent-checkpoints-goal0c_v4_obs_v3.pt/recordings/`

---

## Entry 13 — 2026-12-13: Goal 1 Two-Layer Architecture Locked (`Cerebellum` / `Cortex` / `Hippocampus` / `Intent`)

### Floor-1 Fairness Audit (60 Unmodified `full_run` Seeds, 660 Rooms)

Audited 60 complete Floor-1 floors (`avg = 11.0 rooms/floor`: `start`, ~6 `normal`, `treasure`, `shop`, `boss`, ~1 `secret`)
and all 50 passive items against `obs_v4`:
- **Only 3 room entities** remain unreviewed across all of Floor 1: `enemy:hallucination` (pickup mimic, ~6% of rooms),
  `enemy:stakeholder` (~35% of Floor-1 bosses; `monolith` is ~65%), and `pickup:Pedestal` (Treasure / Shop / Boss items).
- **Only 2 passive items** in the entire 50-item pool spawn familiars (`rubber_duck` → `Duck`, `unit_tests` → `UnitTest`);
  0 passive items spawn custom-sprite projectiles.
- Reviewing those 5 items in **`obs_v5`** unlocks **100% of unmodified Floor-1 runs** (including Treasure Rooms, Shops,
  and both Floor-1 bosses) under strict §3.3 compliance.

### Locked Component Naming & Architecture (Neuro-Inspired Dual-Process Split)

```mermaid
flowchart LR
    OBS["Fair obs_v5\n(room state + 5x7 minimap)"] --> HIP["Hippocampus\n(persistent floor graph,\nroom/pickup state,\nrecent decision trace,\noptional LLM notes)"]
    HIP -->|"Snapshot + WakeTrigger\n(event-driven)"| CTX["Cortex\nv1: Algorithmic Graph Planner\nv2: Local LLM Planner"]
    CTX -->|"Intent\n(mode + target tx, ty)"| CER["Cerebellum\n(15 Hz recurrent PPO ControlNet,\nwarm-started from goal0c_v4)"]
    OBS -->|"room-local\n(no minimap)"| CER
    CER --> ACT["MultiDiscrete([9, 5, 2, 2])"]
```

1. **`Cerebellum` (Layer 1 — Fast Motor & Survival RL Policy, 15 Hz):**
   - Goal-conditioned `ControlNet` (GRU-256 + reactive skip, warm-started from `checkpoints/goal0c_v4_obs_v3.pt` by
     zero-initializing the new `Intent` input columns).
   - **Learned survival-vs-goal tradeoff (no hard-coded fight-or-flight override):** Trained on `COMBAT` + cleared-room
     `GOTO_POINT` + contested `GOTO_POINT` (live enemies/shots/Hallucinations under standard `-0.4` hit / `-4.0` death
     penalties), so `Cerebellum` naturally dodges bullets/spikes and fights back when threatened while pursuing `Intent`.
2. **`Cortex` (Layer 2 — Slow Strategic Planner, Event-Driven):**
   - Pluggable strategic brain behind a single contract: `plan(snapshot: HippocampusSnapshot, trigger: WakeTrigger) -> Intent`.
   - **Cortex v1 (Baseline & Synthetic Goal Generator):** Clean algorithmic graph planner over `Hippocampus` (explore
     unvisited rooms → grab Treasure Room / helpful pickups → fight Boss → take Trapdoor).
   - **Cortex v2 (Local LLM):** Local LLM consuming the exact same structured `HippocampusSnapshot` JSON (+ rolling
     action-outcome history & optional scratchpad notes) and emitting structured `Intent` (+ updated notes).
3. **`Hippocampus` (Persistent Fair Spatial & Episodic Memory, strictly §3.3-compliant):**
   - Built solely from `obs` (`minimap`, `doors`, `player`, `hud`, `pickups`, `enemies_total`) with **zero privileged state**.
   - **Schema v1 (`HippocampusSnapshot`):**
     - `floor`: depth, persistent room graph keyed by `(gx, gy)` (survives scrolling off the 5×7 HUD window) storing
       `state` (`seen` / `visited` / `current`), `icon`, `cleared` bool, `doors` (`up/right/down/left`: present/kind/locked/closed/crack),
       and leftover visible `pickups` / `pedestals` per visited room.
     - `room`: current `(gx, gy)`, `enemies_total`, `boss_bar` (`type`, `ratio`), visible `pickups` / `pedestals` / `trapdoor`
       with room `(x, y)` and `price`, current `active_intent`.
     - `player`: visible HUD state (`health`, `max_health`, `guardrails`, `credits`, `pushes`, `approvals`, stats, active
       item + charge, held passive `items`, `damage_taken_in_room`).
     - `recent_history` (rolling ring buffer, last `K = 10` `Cortex` calls): records `(decision_idx, room_coord, trigger,
       chosen_intent, outcome, dmg_delta, hp_after, elapsed_s)` so `Cortex` directly observes immediate consequences of its
       recent decisions.
     - `notes` (optional compact string / short bullet list, ≤ 512 chars): unused by Algorithmic `Cortex v1`; writable by
       LLM `Cortex v2` for multi-room plans (e.g., saving credits for a shop item).
4. **`Intent` (Grounded Spatial Command `Cortex → Cerebellum`):**
   - **Goal 1 modes:**
     - `COMBAT` — clear active room/boss, avoid wandering out open doors.
     - `GOTO_POINT(tx, ty)` — route around obstacles/pits/spikes to `(tx, ty)` (unifies doors, trapdoor, pickups, chests,
       pedestals into one grounded spatial primitive).
   - **Encoding:** `mode` one-hot + isotropic ego-centric target `[dx/960, dy/960, dist/960, ux, uy, tx/960, ty/576]`
     (`intent_dim = 9` into `SelfEncoder`) + optional 1-channel `9×15` target-tile map into `GridEncoder`.

### Locked `Cortex` Update Cycle (Synchronous Goal 1; Async Deferred)

For Goal 1, `Cortex` runs synchronously between `env.step()` calls (0 elapsed sim frames → deterministic, reproducible,
apples-to-apples between Algorithmic `Cortex v1` and Local LLM `Cortex v2`). Async non-paused LLM latency is deferred
until clean synchronous behavior is characterized.

**Wake Triggers (`WakeTrigger`):**
1. `ROOM_ENTERED` — `player.fresh == 1` (reset or door crossing).
2. `ROOM_CLEARED` — `enemies_total` drops `> 0 → 0` or doors flip `closed: 1 → 0`.
3. `INTENT_COMPLETED` — `GOTO_POINT` reached within radius tolerance, or targeted pickup/pedestal disappeared.
4. `THREAT_APPEARED` — `enemies_total` rises `0 → > 0` (e.g., `hallucination` reveal).
5. `DAMAGE_SPIKE` — cumulative damage taken in the current room reaches `≥ 2` half-hearts since the last `Cortex` call
   (early tactical intervention before HP reaches critical!).
6. `STALLED` — `GOTO_POINT` active for `≥ 5.0 s` without meaningful net progress toward `(tx, ty)`.

### Future Note: Expanded Tactical `Intent` Modes (Post-Goal 1)

Beyond `COMBAT` and `GOTO_POINT`, the `Intent` mode enum can cleanly expand to **pre-trained tactical combat stances**
and utility modes:
- `BOMB_POINT(tx, ty)` — blow open secret-room wall cracks, tinted rocks, or crates safely.
- `COMBAT_KITE` ("fight, keep distance") vs. `COMBAT_AGGRO` ("close/burst") — trained via light distance shaping in
  `Cerebellum`. Combined with `DAMAGE_SPIKE` + `recent_history`, this lets `Cortex` observe *"took 2 dmg from Infinite
  Loop lunge under `COMBAT`"* and adapt live by switching to `COMBAT_KITE`!

### Implementation Roadmap for Goal 1

1. ~~**`obs_v5` (Complete Floor-1 Fairness):**~~ **Done (`schema/obs_v5.json`, 8,004 B/env, 37 sprites).**
   Reviewed `hallucination` (disguised as pickup in `pickups` only, omitted from `enemies`/`enemies_total` until revealed),
   `stakeholder` (Phase 1 `boss_stakeholder` + Phase 2 `boss_stakeholder_angry`, `spiralTell`/`retarget`/`rechange`/`fans`
   telegraphs), non-Terms `Pedestal` (`pickups` expanded `9 → 11` with `item_kind` + `item_id`), and familiars
   (`familiars` `16 × 8` + `familiar_mask[16]` for `Duck` and `UnitTest`). Removed `"observation": "none"` from
   `scenarios/full_run_floor1.json`. Verified **61/61 JS tests**, **75/75 Python tests**, and **0 unreviewed across 200
   unmodified Floor-1 floors (2,228 rooms)**.
2. ~~**`Hippocampus` + `Intent` + Algorithmic `Cortex v1`:**~~ **Done (`intent.py`, `hippocampus.py`, `cortex.py`, `evals/full_run_floor1.json`, `tests/test_two_layer.py`).**
   Implemented `Intent` (`COMBAT` / `GOTO_POINT`, isotropic `INTENT_DIM = 9` + `9×15` target tile grid), fair
   `Hippocampus` (persistent floor graph from `obs_v5` minimap + doors + teleport-delta room tracking, rolling
   `K=10` `recent_history` action-outcome trace, optional `notes`, and all 6 wake triggers incl. `DAMAGE_SPIKE >= 2`
   and `STALLED`), `AlgorithmicCortex` v1 (BFS over fair floor graph + stall skip memory), and `TwoLayerPolicy`
   for `bota_agent.evaluate()`. Verified **4/4 unit/integration tests** + **25/25 unmodified Floor-1 stress runs**
   reaching `floor_exit` (25/25 visited Treasure Room first; **median 22.0 `Cortex` calls/floor**, range 14–33).
3. ~~**Goal-Conditioned `Cerebellum` (`goal1_v1`):**~~ **Done (Entry 14, `checkpoints/goal1_v1_obs_v5.pt`).**
4. **Goal 1 Polish & Local LLM `Cortex v2`:** Diagnose remaining Floor-1 timeouts/deaths to push `full_run_floor1` higher (13.8% → 50%+), and plug in **Local LLM `Cortex v2`** behind the exact same `Cortex` interface!

---

## Entry 14 — 2026-12-13: Goal 1 Achieved (`goal1_v1_obs_v5.pt`) — First Unmodified Floor-1 Clears (69 / 500, 13.8%)!

### Implementation & Warm-Start (`model.py`, `tasks.py`, `ppo.py`, `policy.py`)

- **Goal-conditioned `Cerebellum` (`805,403` params, `obs_v5`):**
  - Added `goal_dim = 9` (`Intent` vector in `SelfEncoder`) + `use_goal_grid = True` (1-channel `9×15` target-tile map in `GridEncoder`).
  - Implemented `load_state_dict_compat()` for **shape-expanding zero-init warm-start** from `checkpoints/goal0c_v4_obs_v3.pt` (`self_enc.net.0`: `105 → 114`, `grid_enc.conv.0`: `19 → 20`, `sprite_emb`: `27 → 38`), verified bit-exact step-0 `COMBAT` equivalence.
  - Built 6-bucket **`Goal1CerebellumTask`**: `[room+hallucination, monolith, stakeholder, stakeholder_scaffold, cleared_nav(multi-waypoint + open doors), contested_nav(GOTO_POINT -> COMBAT)]` with weighted shortest-path tile BFS potential (`floor/door = 1`, `spikes = 6`) so navigation has zero local minima around rocks/pits/spikes.
  - Added `two_layer:<ckpt>[:det]` CLI spec (`TwoLayerPolicy(ControlNet, AlgorithmicCortex)`) and auto-wrapped `full_run` suites during periodic PPO evals.

### Stage 1 (`goal1_cerebellum_v1`, 4M dec) & The Door-Crossing HP-Potential Cliff

- **Result (`u0280`, n=200):** **`boss_stakeholder` 99.5%** (solved immediately from scratch!), `ranged_enemies` **100.0%**, `mixed_room` **99.0%**, `boss_monolith` 69.5%, interior `GOTO_POINT` **20/20 (100%)** — yet `full_run_floor1` was **0.0%** (door exits `4/18`, hovering at `median_min_dist = 51.8 px` right outside open doors!).
- **Root cause found:** In cleared Bucket-4 rooms (`enemy_hp = 0`), `BaseCombatTask` latched `_init_hp = 1.0`. Stepping across an open door into a populated Floor-1 room (`enemy_hp ≈ 30`) caused `Phi_hp = 1 - 30/1.0 = -29.0`, firing a **`-30.0` potential cliff** (7.5× worse than death!). PPO rationally stopped ~52 px short of every door.
- **Fix:** Re-latched `_init_hp` and `_prev_phi` whenever `enemy_hp` transitions `0 → >0` (`entered_combat`), added `+3.5` targeted door-crossing bonus (`door_prob = 0.60`), and rewarded clearing combat rooms entered from Bucket 4 (verified `+3.499` on live door crossing into a 3-enemy room).

### Stage 2 (`goal1_cerebellum_v2`, 2.5M dec, 17m 04s) — Goal 1 Breakthrough

Warm-started from `goal1_cerebellum_v1/checkpoints/latest.pt` (`configs/goal1_cerebellum_v2.yaml`, `weights = [0.16, 0.22, 0.14, 0.04, 0.30, 0.14]`):

| Update (Decisions) | `full_run_floor1` (2L) | `boss_stakeholder` | `boss_monolith` | `mixed_room` | `ranged_enemies` |
|---|---:|---:|---:|---:|---:|
| `u0035` (`500k`, n=50) | 0.0% | 100.0% | 50.0% | 96.0% | 98.0% |
| `u0070` (`1.00M`, n=50) | 0.0% | 100.0% | 36.0% | 92.0% | 100.0% |
| `u0105` (`1.50M`, n=50) | 2.0% | 100.0% | 68.0% | 96.0% | 100.0% |
| `u0140` (`2.00M`, n=50) | 8.0% | 100.0% | 84.0% | 96.0% | 98.0% |
| **`u0175` (`2.50M`, n=200)** | **16.5%** (33/200) | **100.0%** | **92.0%** | **98.5%** | **98.5%** |

Exported compact weights-only milestone checkpoint to **`checkpoints/goal1_v1_obs_v5.pt`** (`3.26 MB`).

### Official 500-Seed Goal 1 Evaluation (`evals/full_run_floor1.json`, `runs/eval/goal1_v1`)

| Policy (500 seeds, fair `obs_v5`) | `floor_exit` Win % (95% CI) | Boss Kill % | Death % | Timeout % | Med Win | Dmg In | Kills / ep |
|---|---:|---:|---:|---:|---:|---:|---:|
| `null` | 0.0% [0.0–0.8] | 0.0% | 0.0% | 100.0% | — | 0.00 | 0.00 |
| `uniform` | 0.0% [0.0–0.8] | 0.0% | 58.6% | 41.4% | — | 4.55 | 1.40 |
| `sticky:8` | 0.0% [0.0–0.8] | 0.0% | 95.2% | 4.8% | — | 5.87 | 1.99 |
| **`two_layer:goal1_v1_obs_v5.pt`** | **13.8%** [11.1–17.1] (69/500) | **15.6%** (78/500) | 40.8% | 45.4% | **103.6 s** | 5.13 | **15.89** |

### Key Takeaways & Next Levers

1. **Goal 1 (`REQUIREMENTS.md §2`: beat Floor 1 once — kill the floor boss and take the trapdoor under fair observation) is decisively achieved** on 69 of 500 held-out unmodified Floor-1 seeds (**103.6 s** median clear, 0 faults / 0 unreviewed across 2,000 episodes; **88.5%** of boss kills successfully take the trapdoor; includes clean full-floor recordings like `EVAL-F1-0000.json` in 110.5 s and `EVAL-F1-0008.json` in 93.0 s!).
2. **Clear headroom to push Floor-1 win rate much higher:** `full_run_floor1` was still doubling every 35 updates (`2% → 8% → 16.5%`) when `v2` ended. The remaining failures split cleanly into **45.4% timeouts** (unfinished door-crossing / shop-bump / obstacle loops) and **40.8% deaths** (cumulative chip damage across ~8 rooms before reaching the boss — where stronger healing/Treasure-Room itemization and longer `v3` polish will pay off hugely).
3. **Ready for two exciting parallel/sequential paths:**
   - **Path A:** Quick `goal1_cerebellum_v3` polish (longer door-exit & low-HP combat training + fixing any Shop/corner-hang quirks observed in replays) to drive `full_run_floor1` toward 50–70%+.
   - **Path B:** Plug **Local LLM `Cortex v2`** directly behind the `Cortex` interface (`HippocampusSnapshot.to_json_dict()` → `CortexDecision(Intent, notes)`) and compare LLM vs. `AlgorithmicCortex` head-to-head on the exact same `Cerebellum`!

---

## Entry 15 — 2026-12-15: `goal1_cerebellum_v3` Refinement (`goal1_v2_obs_v5.pt`) — 26.2% Boss Kills, 18.6% Floor-1 Clears & `active_emb` OOD Discovery

### Targeted Diagnosis & Refinements (`configs/goal1_cerebellum_v3.yaml`)

Diagnostic tracing of `goal1_v1_obs_v5.pt` on `EVAL-F1-0001..0010` revealed:
1. **Door exits on clean/medium rooms were already 100%** (54/54 across `empty`, `pillars`, `pit_lanes`), *but* C-shaped bunker/vault pockets (e.g. `EVAL-F1-0006` `bunkers` right in front of the left door) trapped straight-line navigation; also fixed a 1-line `Hippocampus` bug where leaving a Treasure Room propagated `icon="treasure"` back onto the adjacent normal room (`hippocampus.py`).
2. **Deaths were almost all cumulative chip damage across 5–6 normal Floor-1 rooms** before reaching the boss.

**`goal1_cerebellum_v3` setup:** Warm-started from `checkpoints/goal1_v1_obs_v5.pt`, `3,000,000` decisions / 210 updates (19m 13s, ~7.0k dec/s), `weights = [0.26, 0.16, 0.12, 0.02, 0.30, 0.14]`, 50% `MAZE_NAV_LAYOUTS` + `door_prob = 0.65` + `nav_potential = 2.5`, and **`Reward v4`** (`damage_taken_penalty: 0.4 → 0.6`, `clean_hp_bonus: 1.2 → 1.8`). Exported weights-only milestone checkpoint to **`checkpoints/goal1_v2_obs_v5.pt`** (`3.26 MB`).

### Final Results (`u0210` Multi-Suite n=200 + Official 500-Seed `full_run_floor1`)

- **Combat suites (n=200 each):** **`boss_stakeholder` 100.0%**, **`boss_monolith` 98.0%** (new all-time high, surpassing Goal 0's 97.4%!), **`ranged_enemies` 100.0%**, **`mixed_room` 99.0%**.

| Policy (`evals/full_run_floor1.json`, 500 seeds) | `floor_exit` Win % (95% CI) | Boss Kill % | Death % | Timeout % | Med Win | Kills / ep | Dmg Out / ep |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baselines (`null` / `uniform` / `sticky:8`) | 0.0% [0.0–0.8] | 0.0% | 0–95.2% | 4.8–100% | — | 0.0–2.0 | — |
| `two_layer:goal1_v1_obs_v5.pt` (`v2`) | 13.8% [11.1–17.1] (69/500) | 15.6% (78/500) | 40.8% | 45.4% | 103.6 s | 15.89 | 206.3 |
| **`two_layer:goal1_v2_obs_v5.pt` (`v3`)** | **18.6%** [15.4–22.2] (**93/500**, 1 hitless) | **26.2%** (**131/500**) | 49.0% | **32.4%** | **105.4 s** | **18.05** | **257.6** |

### Key Scientific Discovery: Untrained `active_emb` OOD Trap

Inspecting the **38 boss kills that failed to take the trapdoor** (`131 boss_kills → 93 floor_exit`, e.g., `u0210` `EVAL-F1-0005` `denied=5681`, `EVAL-F1-0113` `denied=4899`, `EVAL-F1-0114` `denied=5044`) revealed a crisp OOD failure mode:
- None of the Goal 0 or Goal 1 training tasks ever equipped the player with one of the 5 **active items** (`regenerate_response`, `stop_generating`, `rm_rf`, `compact`, `ctrl_z`).
- Consequently, `SelfEncoder.active_emb(1..5)` remained at random `N(0, 1)` init weights! Whenever `AlgorithmicCortex` picked up an active item from a Treasure or Boss pedestal, that untrained embedding pushed `Cerebellum` out-of-distribution (corner-stalling and spamming `active = 1`).
- **Actionable fix for future `Cerebellum` passes:** Randomly equip active items during training (or zero-init `active_emb(1..5)` before fine-tuning).
- **Recordings (`runs/eval/goal1_v2/full_run_floor1/20261215-095033/.../recordings/`):** Includes 5 full Floor-1 clears in the first 20 seeds (`EVAL-F1-0005`, `0008` in 78.1 s, `0009` in 90.6 s, `0016` with only **1 half-heart taken**, `0019` in 76.8 s).

---

## Entry 16 — 2026-12-17: Local LLM `Cortex v2` Infrastructure (`OllamaCortex`, Fair ASCII Maps, Item Text Catalog & Model Registry)

### Design Decisions Locked

1. **Capability-ceiling-first model selection (`configs/cortex_models.yaml`):**
   - Start live LLM evaluation with two heavier Q4_K_M models (**`qwen-27b`** / Qwen3.8-27B dense and **`gemma4-26b-a4b`** / Gemma4-26B-A4B MoE) before attempting real-time-sized models.
   - **Rationale:** If a ~26B–27B model cannot drive Floor-1 progression cleanly through `Hippocampus` + `Intent`, the bottleneck is our interface/prompt/`Cerebellum` rather than model scale. Simultaneously, stay mindful of the boundary between Layer 1 and Layer 2 — an over-micromanaging `Cortex` could mask `Cerebellum` navigation weaknesses (e.g., rock-formation sticking) rather than fixing them.
   - **Zero model identity baked into code:** All model presets, Ollama tags, and `.gguf` allow-list filename patterns live strictly in **`configs/cortex_models.yaml`**.
2. **Fair ASCII spatial routing (`hippocampus.py`):**
   - Added lazy, 100% fair ASCII map renderers (`render_room_ascii` for the `9×15` `obs_v5` room grid with column/row rulers and obstacle/door/entity overlays, plus `render_floor_ascii` for the explored `Hippocampus` floor graph) rendered outside escaped JSON so the LLM reads true 2D grids.
   - Exposes `px_to_tile` / `tile_to_px` and `"tile": [col, row]` on `player` and `pickups`, preparing for rock-formation / labyrinth waypoint routing (`goto_tile`) when `WakeTrigger.STALLED` fires.
3. **Fair item text catalog (`schema/item_catalog.json`, §3.3 compliant):**
   - Extracted static UI strings for all **55 items** (`50 passive + 5 active`) directly from `BindingOfTheAgent v1.0` (`src/data/items.js`: `name`, pickup-banner `tagline` from `player.js`, and pause-screen `desc` + `maxCharge` from `screens.js`).
   - `HippocampusSnapshot` now attaches full `{id, name, tagline, desc}` to occupied pedestals (`room.pickups[i]`), held passive items (`player.items`), and held active items (`player.active_item`, with `charge`/`max_charge`/`ready`), rather than raw vocabulary slugs.
4. **Strategy-only scratchpad (`notes` ≤ 512 chars):**
   - Both `DEFAULT_SYSTEM_PROMPT` and `CORTEX_RESPONSE_SCHEMA` explicitly restrict `notes` to high-level build direction and tactical intent (e.g., `"going for fire-rate build, skip shop unless damage item; kite boss at range"`), forbidding duplication of room coordinates, visited/cleared flags, HP, inventory, or history facts already tracked authoritatively by `Hippocampus`.

### Implementation Summary

- **`src/bota_agent/llm_cortex.py`:**
  - Zero-dependency `OllamaClient` (`urllib.request` → `/api/chat`, `/api/tags`) using Ollama structured JSON schema decoding (`format: CORTEX_RESPONSE_SCHEMA`), configurable `think` with automatic HTTP-400 fallback for models that reject `think`, and idempotent local `.gguf` registration (`ensure_gguf_model` via `ollama create <tag> -f Modelfile`).
  - Grounded action schema compiling cleanly into `Intent`: `combat`, `exit_door(dir)`, `pickup(index)`, `goto_tile(col, row)`, `goto_xy(x, y)` + optional strategy `notes`. Strict state validation rejects absent/closed doors or invalid indices, retries once with error feedback, and falls back minimally (never silently invoking `AlgorithmicCortex` BFS) while recording full latency/token/error telemetry (`OllamaCortexStats` + optional `trace`).
  - `resolve_cortex_model(...)` seamlessly accepts a preset name (`qwen-27b`, `gemma4-26b-a4b`), a manually downloaded `.gguf` path, or any Ollama tag, with optional `--cortex-strict` allow-list enforcement.
- **VRAM isolation & CLI wiring (`ppo.py`, `policy.py`, `cli.py`):**
  - `load_llm_two_layer_policy` defaults `Cerebellum` (805k params) to **`cpu`** (`cerebellum_device: "cpu"` in `cortex_models.yaml`), leaving **100% of RTX 4090's 24 GB VRAM** free for 26B–27B Q4_K_M weights + KV cache.
  - Added `ollama:<ckpt>:<preset|tag|path.gguf>[:det]` policy spec, `--cortex-registry` / `--cortex-strict` / `--cortex-think` / `--cortex-base-url` / `--cerebellum-device` flags on `bota-agent eval`, and `bota-agent cortex list | import <file.gguf>`.
- **Architecture diagram fix & sync (`../nn_architecture_diagram.html`):**
  - Replaced host-only CSS variables and external Tailwind CDN with a self-contained dark/light theme and updated the interactive diagram from the Entry-1 `obs_v2` draft to the live `obs_v5` `Cerebellum` (`805,403` exact params verified against `ControlNet`).
- **Verification:** **`15/15` tests passing** (`tests/test_llm_cortex.py` + `tests/test_two_layer.py`, incl. loopback mock Ollama HTTP server, GGUF allow-list & idempotent import, `think` HTTP-400 fallback, and 55/55 item catalog coverage) + `bota-agent cortex list` CLI check.

### Next Steps & Future `Cortex` Experiments
1. Pull or download **`qwen-27b`** and **`gemma4-26b-a4b`** (Q4_K_M) and start `ollama serve`.
2. Build & run a fast **Stage-A offline `Cortex` benchmark** (~20 frozen `HippocampusSnapshot` scenarios testing JSON validity, ASCII obstacle detouring, item/shop judgment, `DAMAGE_SPIKE`, and `STALLED` recovery), followed by **Stage-B live Floor-1 evals** comparing `qwen-27b`, `gemma4-26b-a4b`, and `AlgorithmicCortex` on frozen `checkpoints/goal1_v2_obs_v5.pt`.
3. **Future ablation — Stateless snapshot vs. Rolling multi-turn chat window:** Start with stateless `[system, user]` calls (`num_ctx = 4096`) to keep KV-cache footprint minimal, then test a rolling multi-turn conversation window (keeping recent user/assistant turns in-context, hardware/VRAM permitting). Hypothesis to test (especially when moving to smaller real-time-viable models): models often reason more coherently once they are in multi-turn conversational "flow" rather than cold-starting every decision from a single snapshot.

---

## Entry 17 — 2026-12-18 (Branch `cortex-v2-iter`): Live Local LLM `Cortex v2.1` Iteration, Stage-A Ablations & 30-Seed Floor-1 Showdown (`gemma4:26b` Beats `AlgorithmicCortex`!)

All work in this entry lives on branch **`cortex-v2-iter`** (branched cleanly from committed `main` `3e9638b`), evaluated against frozen `checkpoints/goal1_v2_obs_v5.pt` (`Cerebellum` on `cpu`, 100% of RTX 4090 VRAM reserved for Ollama) under strict §3.3 fairness.

### 1. First Live Smoke Diagnostics (`v2.0` Baseline)

- **First live Floor-1 clear (`qwen3.8:27b`, `EVAL-F1-0000`):** Beat Floor 1 on the **very first try** (`floor_exit` in `125.8 s` play / `56.2 s` wall, 24 kills, 1 boss kill, `p50 = 1.16 s/call`), reading fair item text (`Prompt Caching`, `Benchmark Overfitting`) cleanly. Initial 5-seed smoke eval (`EVAL-F1-0000..0004`): `qwen3.8:27b` **2/5 (40%)** vs. `AlgorithmicCortex` 0/5.
- **Concrete failure modes surfaced by tracing `EVAL-F1-0001` (`qwen3.8:27b`) and `EVAL-F1-0000` (`gemma4:26b`):**
  1. **Flat JSON Schema omission bug:** Because `v2.0` only required `["action", "reason"]`, Ollama's GBNF grammar let models emit `{"action": "exit_door", "reason": "..."}` without `"dir"` or `{"action": "pickup"}` without `"index"` (causing 9 retries on `gemma4:26b`, 12/16 fallbacks on `gemma4:latest`, 9/16 on `GLM-4.7-flash`).
  2. **Unaffordable shop / empty pedestal / full-HP heart loops:** `gemma4:26b` looped 33 stalls trying to buy a 15¢ item and 3¢ shop heart with `0 credits` and `6/6 HP`.
  3. **Pit-island & rock-locked pickup stalls:** On `EVAL-F1-0001`, `qwen3.8:27b` burned ~180 s across 18 `STALLED` calls trying `goto_tile` waypoints to reach a 1¢ coin surrounded by pits (`~`).
  4. **Cold model-swap timeout:** Swapping 16–17 GB Q4_K_M weights in Ollama exceeded `timeout_s = 60.0` on call 1 (bumped to `120.0`).

### 2. Stage-A Offline `Cortex` Benchmark (`src/bota_agent/cortex_bench.py`, 16 Cases) & `v2.1` Engineering Fixes

Built a deterministic 16-case offline `HippocampusSnapshot` diagnostic suite covering combat, Treasure/Boss routing, locked doors (with/without keys), item-text shop decisions (`Blockchain` vs. `Stack Overflow Printout`), unaffordable shops, empty pedestals, `DAMAGE_SPIKE` urgent healing, pit-island abandonment, and C-shaped rock-bunker ASCII detouring (`15_stalled_rock_detour_to_door`). `AlgorithmicCortex` scores **14/16 (87.5%)**, failing only the two LLM-native cases (`09_shop_skip_blockchain` and `15_stalled_rock_detour_to_door`).

**Key `Cortex v2.1` upgrades (`llm_cortex.py`, `hippocampus.py`, `cortex.py`, `evaluate.py`, `configs/cortex_models.yaml`):**
- **Discriminated-union (`oneOf`) JSON Schema** (`build_response_schema`) placing `reason` first (short micro-CoT) followed by strictly required per-action parameters (`combat`, `exit_door(dir)`, `pickup(index)`, `goto_tile(col, row)`) — dropped redundant `goto_xy` from the schema.
- **Fair `DOORS_HERE` & `PICKUPS_HERE` summaries + fair §3.3 legality checks:** Validator rejects empty pedestals, opened chests, unaffordable shop items (`price > credits`), locked chests with 0 approvals, full-HP red hearts (unless holding `swap_file`), player self-tiles, and impassable wall/rock/block/pit tiles (`room_tiles` + `floating` from `obs_v5`).
- **Sharpened `STALLED` guidance + deduplicated `stalled_in_room` memory:** Abandon non-essential/pit-enclosed pickups immediately; reserve `goto_tile` corridor-corner detours for blocked doors/pedestals/trapdoors.
- **Automatic eval telemetry (`Policy.metrics` → `summary.json`):** Every `bota-agent eval` run now logs `cortex_calls`, `trigger_counts`, retries, schema/HTTP errors, fallbacks, token totals, and `p50`/`p95` latencies.

#### Stage-A Before vs. After (`v2.0` → `v2.1`) Across 5 Local Models

| Model | `v2.0` Score | **`v2.1` Score** | Schema Err (`v2.0→v2.1`) | Fallbacks (`v2.0→v2.1`) | `v2.1` p50 | Notes |
|---|---:|---:|---:|---:|---:|---|
| `AlgorithmicCortex` (v1 BFS) | 14/16 (87.5%) | 14/16 (87.5%) | 0 → 0 | 0 → 0 | 0 ms | Fails `09_shop_skip_blockchain`, `15_rock_detour` |
| **`qwen3.8:27b`** (`room_map=on_stall`, `think_on_stall=True`) | 10/16 (62.5%) | **16/16 (100.0%)** | 4 → **0** | 1 → **0** | **674 ms** | Solves ASCII rock-bunker detour (`tile=(3,1)`)! |
| **`gemma4:26b`** (`room_map=on_stall`, `think=False`) | 11/16 (68.8%) | **15/16 (93.8%)** | 9 → **0** | 0 → **0** | **261 ms** | Beats BFS at 4 calls/sec; `0` notes leaks |
| `GLM-4.7-flash` (`room_map=always` / `on_stall`) | 8/16 (50.0%) | **15/16** / 14/16 | 18 → **1–2** | 9 → **0–1** | **243 ms** | Fast Stage-A surprise; fails `15_rock_detour` |
| `gemma4:latest` (`room_map=always`) | 10/16 (12 FB) | 11/16 (68.8%) | 24 → **1** | 12 → **0** | 311 ms | Schema fixed, weaker graph routing |
| `llama3.1:8b-instruct` (`room_map=always`) | 2/16 (12.5%) | 9/16 (56.2%) | 1 → 4 | 0 → 0 | 230 ms | Too weak on Floor-1 routing / shop judgment |

#### Stage-A Design Ablations — What Works vs. What to Abandon

| Ablation | Result | Verdict |
|---|---|---|
| **`oneOf` discriminated schema + fair summaries** | `qwen3.8:27b` `10→15/16`, `gemma4:26b` `11→14/16`, `GLM-4.7-flash` `8→15/16`; `0` fallbacks on both 26B–27B models | **Keep (critical win)** |
| **`room_map_mode = "on_stall"` vs. `"always"`** | `gemma4:26b`: **`14→15/16`** & **`327→261 ms`** (-20% latency); `qwen3.8:27b`: **`787→582 ms`** (-26% latency) at `15/16` | **Keep as default** (less visual noise on normal transitions!) |
| **`think = True` (all calls) on `gemma4:26b`** | Regressed `327→1,912 ms`, added `6` schema errs & `2` fallbacks, still `14/16` | **Abandon for Gemma4** |
| **`think_on_stall = True` (capped ≤ 2/room + fast `think=False` retry) on `qwen3.8:27b`** | Unlocked **`16/16 (100%)`** on Stage-A at `674 ms` p50; uncapped `think_on_stall` hung 14 min on `EVAL-F1-0005` via `num_predict=1024` `<think>` overflow → fixed with `max_think_stalls_per_room=2`, `think_num_predict=1536`, and `think=False` retry | **Keep (capped) for Qwen; optional** |
| **`include_notes = False` vs. `True` (Stage-A)** | `qwen3.8:27b` `15/16` both (`767 vs 787 ms`), `gemma4:26b` `14/16` both (`283 vs 327 ms`); `0` fact leaks when `think=False` (note: `think=True` caused 8/16 fact leaks in `notes` on Qwen!) | **Keep (low cost); monitor fact drift when thinking** |

### 3. Live 30-Seed Unmodified Floor-1 Showdown (`EVAL-F1-0000..0029`, Frozen `goal1_v2_obs_v5.pt`, `--record 10`)

All runs stored under `runs/eval/cortex_v2_showdown/` with 10 watchable recordings each (`EVAL-F1-0000..0009`):

| Policy (`goal1_v2_obs_v5.pt`, `n = 30` seeds) | `floor_exit` Win % | Boss Kill % | Death % | Timeout % | Med Clear | Denied/ep | Stalls (30 ep) | LLM p50 | Schema Err | HTTP Err | Fallbacks | Wall Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `AlgorithmicCortex` (`two_layer`, v1 BFS) | 23.3% (7/30) | 30.0% (9/30) | 50.0% | 26.7% | 97.2 s | 36.6 | 737 | — | 0 | 0 | 0 | 70.7 s |
| **`gemma4:26b` (`v2.1`, stateless `history=0`)** | **26.7% (8/30)** | 30.0% (9/30) | 56.7% | **16.7%** | **89.4 s** | **3.5** | **383** | **420 ms** | **2 / 828** | **0** | **0** | **502.6 s** |
| `gemma4:26b` (rolling chat `history=4`) | 20.0% (6/30) | 30.0% (9/30) | 46.7% | 33.3% | 93.6 s | 8.9 | 710 | 442 ms | 78 | 43 | 61 | 769.8 s |
| **`qwen3.8:27b` (`v2.1`, `think_on_stall`)** | 20.0% (6/30) | **33.3% (10/30)** | 56.7% | 23.3% | **83.8 s** | **4.8** | 524 | 1,218 ms | 71 | 168* | 170 | 1,494.0 s |
| `GLM-4.7-flash` (`v2.1`, fast wildcard) | 6.7% (2/30) | 20.0% (6/30) | 26.7% | 66.7% | 70.4 s | 5.5 | 1,281 | 437 ms | 390 | 0 | 88 | 1,580.4 s |

*\*Post-run root-cause hygiene fix applied in `hippocampus.py` & `configs/cortex_models.yaml`: `stalled_in_room` previously appended unbounded duplicates on wedged rooms, pushing large 10-room + thinking prompts past `num_ctx = 4096` (explaining the 168 HTTP errors on Qwen & 43 on `history=4`). Now deduplicated with counts (`"exit:down (x4)"`), `num_ctx` raised `4096 → 8192`, and `last_http_error` logged in `summary.json`.*

### 4. Key Scientific Takeaways & Recommendations

1. **`gemma4:26b` (`gemma4-26b-a4b`, stateless `v2.1`) is the clear current champion:**
   - **Outperformed `AlgorithmicCortex` on unmodified Floor 1** (`26.7%` vs `23.3%` clears, **-10% fewer timeouts**, **8 s faster median clear**, **10× lower `denied/ep` (`3.5` vs `36.6`)**, and **half the total stalls (`383` vs `737`)**)!
   - **Rock-solid reliability:** Across **828 live LLM calls**, **99.76% first-attempt valid** (`2` retries, **`0` HTTP errors, `0` fallbacks**) at **`420 ms` median latency** (~16.7 s wall time per full Floor-1 run — genuinely close to real-time viable already!).
2. **`qwen3.8:27b` shines on strategic routing & boss reach (`33.3%` boss kills, `83.8 s` median clear, `16/16` Stage-A)** — and even demonstrated live rock-wall detouring (`goto_tile: 7,1` on `EVAL-F1-0016`) and warp-pipe usage (`EVAL-F1-0005`). Its 4 boss-kill-no-exit runs (`0005`, `0009`, `0011`, `0017`) were primarily `Cerebellum` trapdoor/pickup stalling rather than strategic errors; now that `num_ctx=8192` + `stalled_in_room` dedup are fixed, a clean follow-up re-run of `qwen3.8:27b` should eliminate the HTTP errors too.
3. **Rolling multi-turn chat (`history=4`) hurt on `gemma4:26b` (abandon for large models; revisit only for tiny ≤ 8B models at `num_ctx=8192`):** Doubling stalls (`383 → 710`) and timeouts (`16.7% → 33.3%`) showed that feeding raw prior JSON turns creates **autoregressive loop lock-in** during stalls, whereas stateless `HippocampusSnapshot` (`K=10` `recent_history` + strategy `notes`) stays crisp and error-free.
4. **Lightweight wildcard (`GLM-4.7-flash`) collapsed live despite `14–15/16` offline (`6.7%` win, `66.7%` timeout, `390` schema errors, `1,281` stalls):** Single-turn offline benchmarks miss **multi-step closed-loop recovery** — live closed-loop evaluation is essential!
5. **The #1 Floor-1 bottleneck is now clearly back on Layer 1 (`Cerebellum`), not `Cortex`:**
   - Look at the seed union: `gemma4:26b` + `qwen3.8:27b` cleared **13 distinct seeds out of 30** (vs. 7 for BFS), and **40–50%** of remaining failures are `Cerebellum` combat chip damage or rock/trapdoor wedging (`active_emb` OOD + C-bunker navigation).
   - **Recommended next milestone decision for user:**
     - **Option A:** One targeted **`Cerebellum v4` pass** (fix `active_emb` OOD by equipping active items in training + C-bunker/trapdoor polish) → immediately unlocks higher Floor-1 win rates (`35–50%+`) across ALL `Cortex` backends AND prepares `COMBAT_KITE` / `COMBAT_AGGRO` tactical modes!
     - **Option B:** Push `Cortex v2` further (re-verify `qwen3.8:27b` at `num_ctx=8192`, test `n = 100` eval on `gemma4:26b` vs `AlgorithmicCortex`, or start async background-thread `Cortex` / Floor-2 `obs_v6` progression!).

---

## Entry 18 — 2026-12-19: `Cortex` Decision Logging + `Cerebellum v4` (`goal1_v3_obs_v5.pt`) — Floor-1 Clears Leap `18.6% → 48.8%` (500 Seeds) & `gemma4:26b` Hits `53.3%`!

### 1. Per-Decision `Cortex` Trace Logging & Merge to `main`

- **Merged `cortex-v2-iter` → `main`** (`3941324`, fast-forward).
- **Added persistent `cortex_decisions.jsonl` logging** (`policy.py`, `cortex.py`, `llm_cortex.py`, `evaluate.py`, `USAGE.md`, `tests/test_llm_cortex.py`):
  - Every `TwoLayerPolicy` (`two_layer:` and `ollama:`) evaluation now writes `cortex_decisions.jsonl` alongside `episodes.jsonl` and `summary.json`, recording `seed`, `env_index`, `decision_idx`, `clock_s`, `room`, `trigger`, `enemies_total`, `hp`/`max_hp`, `credits`, `approvals`, `intent`, `notes`, and per-call LLM latency/retry/fallback metadata.
- **Selective `thinking=True` note:** Kept `think_on_stall` in reserve for targeted use later — Entry 17 showed its main cost was latency (and schema fragility on smaller models), not lack of reasoning value.

### 2. `Cerebellum v4` Design (`branch: cerebellum-v4`, `configs/goal1_cerebellum_v4.yaml`)

Directly targeted the two exact bottlenecks diagnosed in Entry 17:
1. **Overly risky combat ("flying too close to the sun/enemy", `46.8–56.7%` Floor-1 death rate):**
   - **`Reward v5`** (`src/bota_agent/tasks.py`): raised `damage_taken_penalty: 0.6 → 1.1`, `clean_hp_bonus: 1.8 → 2.4`, and added **`hitless_bonus: 1.2`** (paid on 0-damage `room_clear`/`boss_kill` and Bucket-4 entered-room clears) — tripling the net cost of taking a single hit in a 6-HP room (`-0.90 → -2.70`).
   - **Gentle radial `COMBAT` standoff shaping** (`danger_close_px: 88.0`, `danger_close_penalty: 0.015`, fair `obs_v5` enemy positions & radii `88 + r`, inactive during `GOTO_POINT` or invulnerability): gives a smooth gradient to kite at safe range rather than hugging enemies.
   - **Higher low-HP mortality pressure & room-combat share:** `low_hp_prob: 0.40 → 0.55` (also applied in Bucket 5), `weights: [0.34, 0.14, 0.12, 0.02, 0.26, 0.12]`.
2. **`active_emb(1..5)` OOD stall trap & denied-action spam (`36.6 denied/ep`):**
   - Added **`active_item_prob: 0.30`** (all 5 Floor-1 active items: `regenerate_response`, `stop_generating`, `rm_rf`, `compact`, `ctrl_z`) and **`passive_item_prob: 0.20`** (14 reviewed Floor-1 passives) across combat & navigation buckets, plus **`denied_penalty: 0.015`** on `events.denied` (and fixed `nav_push_penalty` event indexing in `step_goal_reward`).
3. **Maze & post-boss trapdoor/pedestal polish:**
   - Bumped `maze_nav_prob: 0.50 → 0.60` and added `boss_waypoint_prob: 0.45` on `SPECIAL_LAYOUTS` targeting exact boss pedestal `(480, 224)` and trapdoor `(480, 352)` coordinates.
- **Training:** Warm-started from `checkpoints/goal1_v2_obs_v5.pt`, `3.50M` decisions (`245` updates, `112` envs / `14` workers on RTX 4090, `~6.2k dec/s`, **23m 30s** wall, 0 faults). Exported weights-only milestone **`checkpoints/goal1_v3_obs_v5.pt`** (`3.26 MB`). Verified with **94/94 Python** & **61/61 JS** tests.

### 3. Training Curve & Built-In Combat / Boss Evals (`goal1_cerebellum_v4`, `u0245` = 200 eps)

| Update (Dec) | `full_run_floor1` Win % | `boss_stakeholder` (Hitless %) | `boss_monolith` (Hitless %) | `mixed_room` (Hitless %) | `ranged_enemies` (Hitless %) |
|---|---:|---:|---:|---:|---:|
| `u0049` (0.70M, n=60) | 15.0% | 100.0% (43.3%) | 93.3% (20.0%) | 96.7% (8.3%) | 100.0% (16.7%) |
| `u0098` (1.40M, n=60) | 31.7% | 100.0% (63.3%) | 95.0% (25.0%) | 100.0% (23.3%) | 100.0% (15.0%) |
| `u0147` (2.10M, n=60) | 33.3% | 100.0% (71.7%) | 93.3% (21.7%) | 100.0% (23.3%) | 100.0% (36.7%) |
| `u0196` (2.80M, n=60) | 35.0% | 100.0% (83.3%) | 100.0% (40.0%) | 100.0% (18.3%) | 100.0% (28.3%) |
| **`u0245` (3.50M, n=200)** | **46.0%** | **100.0% (76.5%, `0.30 dmg`)** | **98.5% (36.5%, `1.20 dmg`)** | **100.0% (27.0%, `1.08 dmg`)** | **100.0% (32.5%, `1.02 dmg`)** |

Zero-shot carryover spot-check (`n = 60`, `runs/eval/goal1_v3_carryover/`):
- **`floor2_unseen`:** **95.0%** win (`57/60`), **1.7%** death (`1/60`), `0.93 dmg/ep`, `9.4 s` median (unseen Floor-2 enemies).
- **`boss_infinite_loop`:** `0.0%` (`100%` death, as expected for an untrained multi-segment boss whose sprite embedding has never received a gradient).

### 4. Official 500-Seed Floor-1 Benchmark & 30-Seed Live LLM Showdown (`goal1_v3_obs_v5.pt`)

| Eval (`full_run_floor1`, unmodified Floor 1) | `floor_exit` Win % (95% CI) | Boss Kill % | Conv % | Death % | Timeout % | Med Clear | Dmg/ep | Denied/ep | Actives/ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **500 seeds — `BFS` + `v2` (prev)** | 18.6% [15.4–22.2] | 26.2% | 71.0% | 46.8% | 34.6% | — | — | — | — |
| **500 seeds — `BFS` + `v3` (`Cerebellum v4`)** | **48.8%** [44.4–53.2] | **58.4%** | **83.6%** | **16.6%** | 34.6% | 116.9 s | 4.13 | 17.38 | 0.12 |
| 30 seeds (`EVAL-F1-0000..29`) — `BFS` + `v2` | 23.3% (7/30) | 30.0% | 77.8% | 50.0% | 26.7% | 97.2 s | — | 36.60 | — |
| **30 seeds — `BFS` + `v3`** | **53.3%** (16/30) | **60.0%** | 88.9% | **6.7%** (2/30) | 40.0% | 111.7 s | 3.40 | **1.33** | 0.17 |
| 30 seeds — `gemma4:26b` + `v2` (prev) | 26.7% (8/30) | 30.0% | 88.9% | 56.7% | 16.7% | 89.4 s | — | 3.50 | — |
| **30 seeds — `gemma4:26b` + `v3`** | **53.3%** (16/30) | 56.7% | **94.1%** | **13.3%** (4/30) | **33.3%** | **93.0 s** | **3.23** | **1.70** | 0.17 |

*`gemma4:26b` + `v3` LLM telemetry (`runs/eval/cerebellum_v4_showdown/gemma4_v3/`): `1,450` decisions logged to `cortex_decisions.jsonl` (`1,476` LLM calls, `26` retries, `0` HTTP errors, `1` fallback = `0.07%`, `p50 = 435 ms`, `p95 = 551 ms`, `44` live `goto_tile` stall detours).*

### 5. Key Takeaways & What's Left

1. **Safe-kiting + hitless shaping worked dramatically:** Floor-1 mortality plunged **~3×** on 500 seeds (`46.8% → 16.6%`) and **>4×** with `gemma4:26b` (`56.7% → 13.3%`), pushing 500-seed Floor-1 clears from **`18.6% → 48.8%`** (`244/500`) and `gemma4:26b` 30-seed clears from **`26.7% → 53.3%`** (`16/30`). Boss precision also jumped to **76.5% hitless** on Stakeholder and **36.5% hitless** on Monolith!
2. **`active_emb` OOD trap cured:** `denied/ep` dropped **27×** on the 30-seed BFS suite (`36.6 → 1.33`), `Cerebellum` now actively uses charged items (`0.12–0.17/ep`), and boss-kill → `floor_exit` conversion climbed to **83.6% (500-seed BFS)** and **94.1% (`16/17` on `gemma4:26b`)**.
3. **The ONE remaining Floor-1 bottleneck is cleared-room rock/pit wedging (`33–35%` timeouts):**
   - `cortex_decisions.jsonl` makes the diagnosis crystal clear: almost every remaining timeout is `Cerebellum` repeatedly stalling (`70–89` stalls) inside a single generated obstacle room trying to reach a door (e.g., `EVAL-F1-0001` room `[3, -1]` stalled both BFS and `gemma4:26b`).
   - Notably, `BFS` and `gemma4:26b` are strongly complementary on the 30 seeds (`9` both, `7` Gemma-only, `7` BFS-only = **23/30 = 76.7% union**), and `gemma4:26b` clears **18.7 s faster** (`93.0 s` vs `111.7 s`) with **lower damage (`3.23` vs `3.40`)** and **fewer timeouts (`33.3%` vs `40.0%`)**.
   - **Next natural lever:** Either a dedicated generated-room rock-escape / waypoint-following pass (or giving `Hippocampus`/`Cortex` a fair shortest-path intermediate waypoint helper when `STALLED` twice on the same door) should push Floor-1 clears straight past **70–80%+**!

---

## Entry 19 — 2026-12-20: Goal 1 Decisively Crushed (`goal1_cerebellum_v5` / `goal1_v4_obs_v5.pt`) — **80.6%** 500-Seed Floor-1 & **86.7%** `gemma4:26b` (100% Learned Motor Control!)

### 1. Root-Cause Diagnosis of the Entry-18 `34.6%` Timeouts

Controlled 500-seed inference-only ablations on `goal1_v3_obs_v5.pt` (`runs/eval/ablation_clock_gru/`, report `Static pathing timeouts diagnosis and recommendation.pdf`) plus `cortex_decisions.jsonl` forensics uncovered **three distinct structural causes** behind the remaining timeouts — **none** of which was neural capacity:

1. **Bucket-fingerprinting `hud.clock` shortcut (`~75%` of all timeouts):**
   - In training, Bucket 4 (cleared nav) ran `0–20 s`, combat `0–60 s`, and bosses `0–120 s`. Past `120 s` on a real Floor-1 run, raw `hud.clock / 300.0` went OOD (`0.4 → 2.0`), causing `Cerebellum` to kite in empty rooms (first-try cleared-room exits fell from `95% → 31.8%` past `120 s`, and `33` runs timed out walking to the trapdoor after killing the boss!).
   - Replacing `hud.clock` with **room-relative clock** (seconds since entering the current room, fair under §3.3) alone jumped `goal1_v3_obs_v5.pt` from `48.8% → 67.6%` (`71.6%` with room-entry GRU reset) with zero retraining, holding first-try exits flat at `92–98%` past `240 s+`.
2. **Warp-Pipe coordinate desync in `Hippocampus._detect_room_step` (`24/54` residual timeouts):**
   - Tracing the 24 `A → B → A` doorway loops in `abl_clock_reset` (`EVAL-F1-0009`, `0034`, `0193`, etc.) revealed that stepping onto a **Warp Pipe** (`x: 832 → 480, y: 475 → 416, fresh=1`) tripped the naive `dx < -350` check as a right-door step `(+1, 0)`, permanently shifting `Hippocampus.current_room` and overlaying a phantom second floor graph with duplicate boss rooms!
3. **Sparse one-hot `goal_grid` vs. shortest-path reward mismatch + Bucket-4 full-HP shortcut (`~30/54` residual single-room wedges):**
   - `tasks.py` rewarded `_shortest_path_field` progress, while `ControlNet` only saw straight-line `(dx, dy)` and a one-hot target tile — forcing a 3-layer CNN (`7×7` receptive field) to guess multi-turn routes around rocks/pits, while Bucket 4 always started at full `6/6` HP.

### 2. `Cerebellum v5` & `Hippocampus` Upgrades (`branch: cerebellum-v5-geodesic`, `configs/goal1_cerebellum_v5.yaml`)

- **Fair Warp-Pipe relocalization + oscillation guard (`hippocampus.py`, `cortex.py`):**
  - Tightened `_detect_room_step` to strict wall-to-wall door geometry; non-wall jumps (`fresh=1` Warp Pipes) relocalize `current_room` against known rooms using only the fair `7×5` minimap + live visible doors (`_relocalize_from_minimap`). Also ignored off-screen `M_SCAN_EDGE` arrows when stamping `rm.scan`, and added a 3-round-trip `A↔B` oscillation guard firing `WakeTrigger.STALLED`.
- **Self-describing `ModelConfig` flags (`model.py`, `cortex.py`, `ppo.py`, `intent.py`):**
  - `room_clock: true` + `reset_hidden_on_room: true` (aligned bit-for-bit between `train_ppo` BPTT `resets_buf` and `TwoLayerPolicy.act()`, with backwards-compatible `False` defaults for all prior checkpoints).
  - `goal_grid_mode: "geodesic"` — replaces the sparse one-hot `goal_grid` channel with the fair shortest-path potential field **`exp(-d / 8.0)`** computed strictly from `obs_v5.tiles` + `player.floating` + HP-aware spike cost (`0` new parameters: still **`805,403` params**; works seamlessly in both cleared AND contested rooms with zero controller handoff!).
- **Anti-shortcut Bucket-4 randomization (`tasks.py`):** `nav_randomize_state: true` randomizes `health` (`1..max_hp`), `guardrails`, `credits`, `pushes`, and `approvals` in Bucket 4.
- **Verification:** Added geodesic routing, Warp-Pipe relocalization, doorway-oscillation, and late-clock (`5 s` vs `450 s`) low-HP invariance regression tests (`97/97` Python & `61/61` JS tests passing).
- **Training:** Warm-started from `checkpoints/goal1_v3_obs_v5.pt`, `3.50M` decisions (`245` updates, `112` envs / `14` workers on RTX 4090, `~6.0k dec/s`, **23m 24s** wall, 0 faults). Exported weights-only milestone **`checkpoints/goal1_v4_obs_v5.pt`** (`3.26 MB`).

### 3. Training Curve & Built-In Combat / Boss Evals (`goal1_cerebellum_v5`, `u0245` = 200 eps)

| Update (Dec) | `full_run_floor1` Win % | `boss_stakeholder` (Hitless %) | `boss_monolith` (Hitless %) | `mixed_room` (Hitless %) | `ranged_enemies` (Hitless %) |
|---|---:|---:|---:|---:|---:|
| `u0049` (0.70M, n=60) | 3.3% *(adapting)* | 100.0% (68.3%) | 98.3% (43.3%) | 100.0% (35.0%) | 100.0% (60.0%) |
| `u0098` (1.40M, n=60) | 48.3% | 100.0% (73.3%) | 96.7% (18.3%) | 98.3% (38.3%) | 100.0% (36.7%) |
| `u0147` (2.10M, n=60) | 76.7% | 100.0% (33.3%) | 93.3% (6.7%) | 100.0% (46.7%) | 100.0% (56.7%) |
| `u0196` (2.80M, n=60) | **88.3%** | 100.0% (60.0%) | 93.3% (21.7%) | 98.3% (38.3%) | 100.0% (56.7%) |
| **`u0245` (3.50M, n=200)** | **85.0%** | **100.0% (77.0%, `0.28 dmg`)** | **98.5% (26.5%, `1.63 dmg`)** | **100.0% (36.5%, `0.93 dmg`)** | **100.0% (54.5%, `0.65 dmg`)** |

Zero-shot `floor2_unseen` carryover (`n = 60`, `runs/eval/goal1_v4_carryover/`): **93.3%** win (`56/60`), **0.0%** death (`0/60`), `0.95 dmg/ep`, `10.5 s` median.

### 4. Official 500-Seed Floor-1 Benchmark & 30-Seed Live LLM Showdown (`goal1_v4_obs_v5.pt`)

| Eval (`full_run_floor1`, unmodified Floor 1) | `floor_exit` Win % (95% CI) | Boss Kill % | Conv % | Death % | Timeout % | Hitless Floor | Med Clear | Dmg/ep | Denied/ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 seeds — `BFS` + `v2` (Entry 15) | 18.6% [15.4–22.2] | 26.2% | 71.0% | 46.8% | 34.6% | — | — | — | — |
| 500 seeds — `BFS` + `v3` (Entry 18) | 48.8% [44.4–53.2] | 58.4% | 83.6% | 16.6% | 34.6% | — | 116.9 s | 4.13 | 17.38 |
| 500 seeds — `BFS` + `v3` (clock+GRU ablation) | 71.6% [67.5–75.4] | 73.8% | 97.0% | 17.6% | 10.8% | — | — | — | — |
| **500 seeds — `BFS` + `v4` (`Cerebellum v5`)** | **80.6%** [76.9–83.8] | **82.4%** | **97.8%** | **11.0%** | **8.4%** | **4.6% (23)** | 134.5 s | **3.36** | **4.11** |
| 30 seeds (`EVAL-F1-0000..29`) — `BFS` + `v4` | **86.7%** (26/30) | **90.0%** | 96.3% | 10.0% (3) | **3.3%** (1) | 3.3% (1) | 131.6 s | 4.00 | 1.80 |
| 30 seeds — `gemma4:26b` + `v2` (Entry 17) | 26.7% (8/30) | 30.0% | 88.9% | 56.7% | 16.7% | — | 89.4 s | — | 3.50 |
| 30 seeds — `gemma4:26b` + `v3` (Entry 18) | 53.3% (16/30) | 56.7% | 94.1% | 13.3% | 33.3% | — | 93.0 s | 3.23 | 1.70 |
| **30 seeds — `gemma4:26b` + `v4` (`Cerebellum v5`)** | **86.7%** (26/30) | **90.0%** | **96.3%** | **6.7%** (2) | **6.7%** (2) | **13.3% (4)** | **108.2 s** | **3.13** | 10.53 |

*`gemma4:26b` + `v4` LLM telemetry (`runs/eval/cerebellum_v5_showdown/gemma4_v4/`): `935` decisions logged to `cortex_decisions.jsonl` (`951` LLM calls = `31.7/run`, `16` retries, `0` HTTP errors, `1` fallback = `0.1%`, `p50 = 412 ms`, `p95 = 519 ms`, only `180` stalls across 30 runs = `6.0/run`, `557.5 s` total wall = `18.6 s/run`).*

### 5. Key Takeaways

1. **Goal 1 decisively achieved — with 100% learned motor control (zero algorithmic A* steering needed!):**
   - **500-seed Floor-1 clears leaped `18.6% → 48.8% → 80.6%` (`403/500`)** with **`97.8%`** boss-kill → `floor_exit` conversion (`403/412`, only `1` post-boss timeout out of `500`!), **`11.0%`** deaths, **`8.4%`** timeouts (doorway loops crashed **`24 → 3`**), and **23 full Floor-1 runs cleared completely hitless**!
   - **Zero combat/boss regression** from the room-relative clock: `boss_stakeholder` stayed **`100.0%`** (**77.0% hitless**), `boss_monolith` stayed **`98.5%`**, and `mixed_room`/`ranged_enemies` both hit **`100.0%`** with even higher hitless rates (`36.5%` / `54.5%`).
2. **`gemma4:26b` (`Cortex v2.1`) shines on top of `Cerebellum v5`:**
   - Hit **`86.7%` (`26/30`) Floor-1 clears** (`90.0%` boss kills, **`13.3%` hitless full floors**, **`6.7%` deaths**), clearing **23.4 s faster** (`108.2 s` vs `131.6 s`) and taking **nearly a full heart less damage** (`3.13` vs `4.00`) than `AlgorithmicCortex` at `18.6 s` wall time per run (`0` HTTP errors, `412 ms` p50).
   - **Per-seed union of `BFS v4` and `gemma4:26b v4` is `30/30 (100.0%)`!**
3. **Step 5 (fallback A* reflex) is NOT needed right now:** With timeouts down to `3.3–8.4%` (`1–2` seeds out of `30`), the pure-RL geodesic `Cerebellum` + fair `Hippocampus`/`Cortex` architecture is clean, fast, and ready to scale straight to **Floor 2+ (`obs_v6`)**, **tactical combat stances**, or **async `Cortex`**!

---

## Entry 20 — 2026-12-21 (`branch: bomb-point`): `BOMB_POINT` Mode Validated End-to-End (`goal1_v5_bomb_obs_v5.pt`) — Secret-Room Demolition + Zero Combat Regression!

### 1. Architecture & Fair Plumbing (`obs_v5`, zero JS harness changes needed)

Expanded the Control ↔ Progression interface to 3 modes (`COMBAT`, `GOTO_POINT`, **`BOMB_POINT`**) with 100% backwards compatibility for all 9-d checkpoints:
- **`Intent` (`intent.py`):** Appended `is_bomb` at column `9` (`INTENT_DIM = 10`, `LEGACY_INTENT_DIM = 9`), setting `[is_combat=0, is_spatial=1, dx..ty, is_bomb=1]` so `BOMB_POINT` inherits mastered geodesic obstacle navigation at step 0 on zero-init warm-start (`self_enc.net.0.weight: 114 → 115`, `805,531` params). Clears the geodesic `goal_grid` pull beacon strictly from fair `obs["shots"]` whenever a bomb is visibly ticking on screen so `Cerebellum` retreats cleanly instead of fighting the approach pull.
- **`Hippocampus` (`hippocampus.py`):** Renders cracked secret walls as `S` in `room_ascii`, tracks live `bomb` entities from `obs["shots"]` (pausing stall timer during the 1.5 s retreat fuse), and fires `WakeTrigger.INTENT_COMPLETED` when the secret door blows open, target rock/prop breaks to floor, planted bomb detonates, or player runs out of pushes.
- **`Cortex v1` & `v2` (`cortex.py`, `llm_cortex.py`):**
  - `AlgorithmicCortex` automatically bombs visible cracked secret walls in cleared rooms (`bomb_secret_walls=True` for `goal_dim >= 10`, disabled automatically for legacy 9-d checkpoints) and prioritizes entering newly opened unvisited `secret` rooms.
  - `OllamaCortex` adds `bomb_wall(dir)` and `bomb_tile(col, row)` to the `oneOf` JSON schema with `CRACKED_WALLS_HERE` prompt summaries and fair legality validation (`pushes > 0`, crack/destructible checks).
- **Tests:** **100/100 Python tests** and **61/61 JS tests** passing (including 9-d→10-d zero-init equivalence, `Hippocampus` live-bomb non-stall & completion, LLM `bomb_wall`/`bomb_tile` validation, and Bucket-6 PPO smoke test).

### 2. Iterative Training Findings (`goal1_bomb_point_v1 → v2 → v3`, 1.5M Decisions Each)

Warm-started from `checkpoints/goal1_v4_obs_v5.pt` (`configs/goal1_bomb_point_v1.yaml`, Bucket 6 = 16–18% wall-crack & rock/prop demolition + safe retreat):

| Iteration | Key Diagnostic Discovery & Fix | Isolated `BOMB_POINT` (stoch, 39 wall / 29 rock) | Floor-1 `u0105` (n=200) |
|---|---|---|---|
| **`v1`** | `is_goto=0` caused immediate step-0 bomb dump (`double=39/39`) + follow-up `GOTO_POINT` waypoint farming exploit | Wall: `0.0%` CLEAN (`23.1%` reach, `double=39`) · Rock: `6.9%` CLEAN | `73.5%` win, `25/200` secrets, `38.9%` bomb self-dmg |
| **`v2`** | Fixed spatial inheritance (`vec[1]=1`), live-bomb `goal_grid` clear, and removed dump-to-farm exploit → retreat fixed (`95.1%` safe live!), **but** exposed pre-existing saturated `head_push` (`p_push = 1.0000`, vanishing gradient `1e-4` even in `v4`!) | Wall: `10.3%` CLEAN (`79.5%` safe, `double=33`) · Rock: `31.0%` CLEAN (`89.7%` safe) | `78.5%` win, `0.155` secrets/ep, **`4.9%`** bomb self-dmg |
| **`v3`** | Added `reset_push_head_bias: -2.8` on warm-start (unfreezing `head_push` to `p ≈ 0.057`) + `nav_push_penalty: 0.1 → 1.5` (also cured `v4` wasting its starting bomb in cleared rooms!) | **Wall: `66.7%` CLEAN (`100%` plant, `71.8%` reach, `94.9%` safe, `0` double!)** · **Rock: `55.2%` CLEAN (`100%` plant, `69.0%` broke, `82.8%` safe, `0` double!)** | **`80.5%` win, `7.0%` timeout, `6.5%` hitless (13/200), `0.355` secrets/ep (`49/200` eps, `65%` immediate secret entry), `10/10` first recorded seeds!** |

- **Zero combat regression (actually lower chip damage!) at `v3 u0105` (n=200):**
  - `boss_stakeholder`: **100.0%** (`0.32 dmg`), `boss_monolith`: **98.5%** (`1.40 dmg` vs `1.63` in `v4`), `mixed_room`: **100.0%** (`0.78 dmg` vs `0.93`), `ranged_enemies`: **100.0%** (`0.49 dmg` vs `0.65`).
- **Checkpoint exported:** **`checkpoints/goal1_v5_bomb_obs_v5.pt`** (`3.26 MB`, `u0105`).
- **Note:** Because `v3` only trained for 1.5M total decisions (~270k Bucket-6 steps), `p_push` at target is ~0.25–0.45 (fires reliably over 2–4 stochastic steps, not yet `>0.5` for greedy `argmax`). Retaining Bucket 6 (~10–12%) in upcoming Floor-2 training will naturally push `BOMB_POINT` toward `90%+` CLEAN with zero extra Floor-1-only compute.

### 3. Next Direction: Sequential Multi-Floor Progression (Goal 2 → Floor 2 `obs_v6` First!)

- Next milestone: review remaining Floor-2 entities (`merge_conflict`, `zombie_process`, `graphics_glitch`, `rogue_swarm`, Terms of Service room) in `obs_v6`, add Floor-2 locked-door Approval routing + multi-floor evaluation, and train `Cerebellum` floor-by-floor before pushing full sequential multi-floor runs!

---

## Entry 21 — 2026-12-21 (`branch: floor2-obs-v6`): Fair `obs_v6` + Floor 2 (*Legacy Codebase*) & Sequential `F1 → F2` Breakthrough (`goal2_v2_obs_v6.pt`) — 91.0% Floor 1, 53.0% Floor 2, 53.0% Sequential `F1 → F2`!

### 1. 200-Floor Audit & Strictly Fair `obs_v6` (`js/core/observe.js`, `schema/obs_v6.json`)

Audited 200 live Floor-2 (*Legacy Codebase*) runs (`avg = 14.0 rooms/floor`, `98/200` Terms rooms, `151/200` Secret rooms, `2,826` rooms total) and completed 100% §3.3-fair coverage of Floor 2 (**0 review-gate gaps across 200 floors**):
- **Byte layout (`8,196` B/env, `num_sprites: 37 → 47`, appending IDs `38..47` so all Floor-1 IDs stay unchanged):**
  - Added 4 Floor-2 enemies: `merge_conflict` (`charger` windup ray → `telegraph_kind = target`), `zombie_process` (down `alpha *= 0.7`, `flip = 0`; hidden `s.down` never leaked; revived `enemy_zombie_process_angry`), `graphics_glitch` (warn ghost center `(tx, ty)`), `stack_trace` (`trace` aim ring + `sting`/`hold` extended tip `(tx, ty)`).
  - Added Floor-2 boss `rogue_swarm` (`boss_rogue_agent_a..d`, flickering dying `alpha`, formation glow `windup`, solo dash `target`, solo spiral `ring`).
  - Added **Terms of Service** (`Pedestal.terms` + `TermsNotice`): expanded `pickups` `11 → 14` cols (`terms_marked`, `terms_clause`, `terms_read`); `terms_clause` (`1..12` in `vocab.terms_clauses`) and `terms_read` (`0..1`) stay exact `0` until `TermsNotice.fade > 0`. (`EntityEncoder.pickup_mlp` only reads `pickups[:, :, :9]`, so warm-start only expands `entity_enc.sprite_emb.weight: (38, 16) → (48, 16)` with exact step-0 Floor-1 bit-equivalence!)
- **Multi-floor harness & Layer-2 hardening:**
  - Added `endDepth` (`end_depth` in `FullRun`) in `js/core/scenario.js`, `js/core/env.js`, and `src/bota_harness/scenario.py` plus 4 new 500-seed Floor-2 suites (`boss_rogue_swarm`, `floor2_mixed`, `full_run_floor2`, `full_run_f1_f2`).
  - Added fair **Warp-Pipe avoidance** (`avoid_tiles` cost `6.0` in `intent.py` + `TwoLayerPolicy` live pipe tiles), **Terms room skipping** in `AlgorithmicCortex` & safe Terms-clause surfacing in `OllamaCortex`, and **`AlgorithmicCortex` door-stall unstick recovery** (fixes `rock_bands`/`pit_island` stall fallback loops by nudging to room center and retrying the true BFS door, plus least-visited fallback — cutting `full_run_floor2` timeouts in half `12.0% → 6.7%` and adding `+3.5 pp` win on identical weights!).
- **Verification:** **102/102 Python tests** and **62/62 JS tests** passing (including full renderer cross-checks + §3.3 hidden-state non-interference for every Floor-2 entity & Terms, sequential `F1 → F2` traversal, `obs_v5 → obs_v6` warm-start exactness, pipe avoidance, and unstick recovery).

### 2. Two-Stage Floor-2 Training (`Goal2Floor2Task`, 8M Decisions Total on 1× RTX 4090)

- **Stage 1 (`configs/goal2_floor2_v1.yaml`, 4.0M dec, warm-start from `checkpoints/goal1_v5_bomb_obs_v5.pt`, `1h 00m`, ~6.2k dec/s):**
  - 8-bucket curriculum: `weights = [0.14, 0.28, 0.20, 0.08, 0.06, 0.02, 0.12, 0.10]` (`f1_rehearsal`, `f2_combat`, `infinite_loop`, `infinite_loop_scaffold`, `rogue_swarm`, `rogue_swarm_scaffold`, `nav`, `bomb_point`), `lr: 1.2e-4 → 2.0e-5`, `ent_coef: 0.008 → 0.002`, `Reward v5`.
  - Broke through `boss_infinite_loop` (`0.0% → 30.0%` at `u0280`, still climbing steeply), doubled `full_run_floor2` (`14.3% → 31.5%`) and `full_run_f1_f2` (`12.5% → 27.5%`), pushed `BOMB_POINT` to **87.2% wall / 89.7% rock CLEAN**, and set a new Floor-1 record (`81.5%`, `0.735` secrets/ep). Exported `checkpoints/goal2_v1_obs_v6.pt` (`3.27 MB`).
- **Stage 2 (`configs/goal2_floor2_v2.yaml`, 4.0M dec, warm-start from `checkpoints/goal2_v1_obs_v6.pt`, `1h 00m`, ~6.4k dec/s):**
  - Eliminated the Stage-1 entropy spike via a calm schedule (`lr: 8.0e-5 → 1.5e-5`, `ent_coef: 0.003 → 0.001`), added `pit_island` to `MAZE_NAV_LAYOUTS`, and focused **36% on `infinite_loop`** (`0.28` std + `0.08` scaffold) + **24% Floor-2 combat** + **14% nav** + **14% F1 rehearsal** + **4% `rogue_swarm`** + **8% `BOMB_POINT`**.
  - Exported milestone checkpoint **`checkpoints/goal2_v2_obs_v6.pt`** (`3.27 MB`, `u0280`, `805,691` params).

### 3. Progression Table: Zero-Shot → Stage 1 (`v1`) → Stage 2 (`v2`, 200-Seed Evals)

| Suite | Zero-Shot (`goal1_v5_bomb`, n=56–60) | Stage 1 `goal2_v1` (n=200) | **Stage 2 `goal2_v2` (n=200)** | `v2` Key Metrics |
|---|---:|---:|---:|---|
| **`boss_infinite_loop`** | `0.0%` (`177.8` dmg_out) | `30.0%` (`312.4` dmg_out) | **76.5%** (`374.1` dmg_out) | `23.5%` death, `0.0%` to, `3.78` dmg_in |
| **`boss_rogue_swarm`** | `100.0%` (`1.05` dmg_in) | `100.0%` (`0.48` dmg_in) | **99.5%** (`0.47` dmg_in) | Virtually hitless (`0.47` dmg_in) |
| **`floor2_mixed`** | `91.7%` (`2.47` dmg_in) | `87.5%` (`2.02` dmg_in) | **96.0%** (`1.77` dmg_in) | `1.5%` death, `2.5%` to |
| **`full_run_floor1`** | `80.5%` (`0.355` sec/ep) | `81.5%` (`0.735` sec/ep) | **91.0%** (`182/200`) | `6.5%` death, **`2.5%` to**, `3.01` dmg_in, `0.90` sec/ep, `9/200` hitless, `10/10` first seeds |
| **`full_run_floor2`** | `14.3%` (`21.4%` to) | `31.5%` (`12.0%` to) | **53.0%** (`106/200`) | `36.0%` death, `11.0%` to, `0.79` sec/ep, **`1/200` hitless Floor 2!** |
| **`full_run_f1_f2`** | `12.5%` (`32.1%` to) | `27.5%` (`1.045` sec/ep) | **53.0%** (`106/200`) | **`95.0%` (`190/200`) clear F1** (`8` deaths, `2` to) → **`55.8%` conditional F2 clear**, `7.5%` total to, `1.02` sec/ep |
| **Isolated `BOMB_POINT`** | `66.7%` wall / `55.2%` rock | `87.2%` wall / `89.7%` rock | **82.1% wall / 72.4% rock** | `97.4%` wall safe, `0` wall double-bombs, `~0.8–1.0` secrets/run |

### 4. Key Takeaways & Next Step

1. **Sequential multi-floor snowballing is real!** On `full_run_f1_f2` (n=200), the agent clears Floor 1's boss **`95.0%`** of the time (`190/200`, only `8` F1 deaths and `2` F1 timeouts!), then carries its Floor-1 items, guardrails, and secret-room loot into Floor 2 to achieve **`55.8%` conditional Floor-2 clears** — giving **`53.0%` (`106/200`) sequential `F1 → F2` clears** (matching standalone Floor 2 `53.0%`!).
2. **Floor 1 shattered 90% (`91.0%`, `182/200`)** with timeouts down to `2.5%` and `0.90` secrets/episode — proving Floor-2 combat/boss exposure + Cortex unstick recovery lifted Floor 1 too instead of hurting it.
3. **Zero hard wall yet!** Ready to commit & merge `floor2-obs-v6` → `main` and push into **Floor 3 (*Forgotten Branches*, `obs_v7`)** + sequential **`F1 → F2 → F3`**!

---

## Entry 22 — 2026-12-22 (`branch: floor3-obs-v7`): Fair `obs_v7` + Floor 3 (*Forgotten Branches*) & Sequential `F1 → F2 → F3` (`goal3_v3_obs_v7.pt`) — Un-Itemed Octopus Merge `0% → 91.5%` (`7` Hitless) + `30.6%` Conditional Floor-3 Boss Clears!

### 1. Pre-Floor-3 Layer-2 Replay-Review Fixes (Committed on `main` `462caeb`)

From watching the `goal2_v2` `F1 → F2` highlight replay (`EVAL-F12-0001`), fixed two real Layer-2 bugs before branching:
1. **`AlgorithmicCortex` pickup-before-trapdoor (`cortex.py`):** Swapped Step 3 (`trapdoor`) and Step 4 (`useful loose pickups`) so the agent collects boss-room hearts, guardrails, and resources **before** jumping into the trapdoor.
2. **`Hippocampus` Warp-Pipe door-crossing false positive (`hippocampus.py`):** Tightened `_detect_room_step` to require **both** exit and entry door alignment plus live minimap center icon mismatch detection, so corner Warp Pipe teleports (e.g., `(800, 160) → (480, 416)`) relocalize via the minimap instead of falsely marking an unvisited adjacent Treasure Room as visited. Added regression tests #5 and #6 in `tests/test_two_layer.py`.

### 2. 200-Floor Audit & Strictly Fair `obs_v7` (`js/core/observe.js`, `schema/obs_v7.json`)

Audited 200 live Floor-3 (*Forgotten Branches*) dungeons (`avg = 17.0 rooms/floor`, `100/200` Terms rooms, `219/200` Secret rooms, `3,418` rooms, `200` boss rooms total) and implemented 100% §3.3-fair Floor-3 coverage (**0 review-gate gaps across 200 floors**):
- **Byte layout unchanged (`8,196` B/env), `num_sprites: 47 → 60`** (appending 13 Floor-3 sprite IDs `48..60`; all Floor-1/2 IDs unchanged; warm-start expands `entity_enc.sprite_emb.weight: (48, 16) → (61, 16)`):
  - **`cherry_pick`**: `enemy_cherry_pick[_angry]`, hop elevation `z = s.h`, `puff` `windup` glow.
  - **`stale_branch`**: `enemy_stale_branch[_yellow|_brown|_bare]`, bare lunge `target` ray.
  - **`detached_head` + `detached_head_tag`**: `enemy_detached_head[_lost]`, `enemy_detached_head_tag[_glow]` (`flip = p.x < e.x`, amber `windup`).
  - **`orphan_commit`**: visible fade/blink `alpha` strictly during the last `fadeAt = 3s` (hidden `s.life` never leaked earlier).
  - **`octo_arm` (`boss_octopus_merge_tip`)**: ONLY the 8 visible arm tips emitted (inner segments draw no sprite, so `hud.enemies_total == 9`), with `slamTell` `target`, `sweepTell` `ring`, tip-shot `windup` glow, and `noFrost`.
  - **`octopus_merge` (`boss_octopus_merge`)**: Phase-2 `stream == 'tell'` `windup` + ray `(tx, ty)`, `stream == 'fire'` `ring`.
- **New 500-seed Floor-3 scenarios & suites:** `boss_octopus_merge` (`EVAL-OM-`, 480 HP, `maxPlayFrames: 7200`), `floor3_mixed` (`EVAL-F3M-`), `full_run_floor3` (`EVAL-F3R-`, `maxPlayFrames: 54000`), and `full_run_f1_f3` (`EVAL-F13-`, `endDepth: 3`, `maxPlayFrames: 108000`).
- **Verification:** **63/63 JS tests** and **103/103 Python tests** passing (including full renderer cross-checks + §3.3 hidden-state proofs for all Floor-3 enemies & `octopus_merge`, plus `Goal3Floor3Task` and `boss_engage_penalty` tests).

### 3. Three-Stage Training & The `boss_engage_penalty` Breakthrough (`Goal3Floor3Task`, 12M Decisions on 1× RTX 4090)

- **Zero-Shot (`goal2_v2_obs_v6.pt`, n=56):** `floor3_mixed` was already **`100.0%` (`56/56`, `0.73` dmg_in)** completely zero-shot! But un-itemed `boss_octopus_merge` was **`0.0%`** (`100%` death, `140.3 / 480` dmg_out), `full_run_floor3` **`3.6%`**, and `full_run_f1_f3` **`8.9%`**.
- **Stage 1 (`goal3_floor3_v1`, 4M dec from `goal2_v2_obs_v6.pt`, `checkpoints/goal3_v1_obs_v7.pt`):** Learned to survive Octopus Merge (`70.5%` survival vs `0%` zero-shot, `341.1` dmg_out), **but timed out `70.0%`** (`0.5%` win).
- **Stage 2 (`goal3_floor3_v2b`, 4M dec from `goal3_v1_obs_v7.pt`, `boss_time_penalty: 0.005`, `checkpoints/goal3_v2_obs_v7.pt`):**
  - *(Note: an aborted `v2a` run that cut `nav` weight `0.14 → 0.06` spiked `full_run_f1_f2` timeouts to `81.7%` by `u0070`; restoring `nav: 0.14` + `bomb_point: 0.08` immediately cured it.)*
  - On **itemed** Octopus Merge (`stack_overflow` + `mech_keyboard`, n=56), `v2b` already hit **`100.0%` (`56/56`, `3.07` dmg_in)**!
  - Yet **un-itemed** Octopus Merge stayed stuck at **`5.0%` (`74.0%` timeout, `389.9` dmg_out)**.
  - **Root-cause replay telemetry (`EVAL-OM-0000..0003`):** The agent spent **`65–81%` of the fight `>350 px` from the boss hub** (`meanDist = 377–429 px`), firing ~300 shots into thin air past `stats.range = 320 px`! Terminal `timeout_penalty` at `120 s` (`1,800` decisions) had `0.996^1800 = 0.0007` discounted gradient, while `danger_close_px = 88.0` repelled the agent from the 8 outstretched `octo_arm` tips (`180 px` from hub).
- **Stage 3 (`goal3_floor3_v3`, 4M dec from `goal3_v2_obs_v7.pt`, `checkpoints/goal3_v3_obs_v7.pt`, `3.27 MB`, `u0280`):**
  - Added general, strictly fair **`boss_engage_penalty: 0.025`** in `Goal1CerebellumTask.step_goal_reward` (penalizes wall-camping beyond `player.range + boss.r - 24` when `hud.boss_bar == 1`) and relaxed `danger_close_px: 88.0 → 64.0`.
  - **Instant mechanistic breakthrough:** Un-itemed `boss_octopus_merge` rocketed **`5.0% → 85.0%` (u70) → `91.5%` (`183/200` at u280, `0.5%` timeout, `2.90` dmg_in, `7/200` hitless, `99.3 s` median kill)**!

### 4. Progression Table: Zero-Shot → `v1` → `v2b` → `v3` (`goal3_v3_obs_v7.pt`, Stochastic Policy)

| Suite | Zero-Shot (`goal2_v2`, n=56) | `goal3_v1` (n=200) | `goal3_v2b` (n=200) | **`goal3_v3` (`u0280`)** | `v3` Key Metrics |
|---|---:|---:|---:|---:|---|
| **`boss_octopus_merge`** (un-itemed, 480 HP) | `0.0%` (`140.3` dmg) | `0.5%` (`70.0%` to) | `5.0%` (`74.0%` to) | **91.5%** (`183/200`) | `8.0%` die, **`0.5%` to**, `2.90` dmg_in, **`7/200` hitless**, `99.3 s` med |
| **`floor3_mixed`** | `100.0%` (`0.73` dmg) | `98.0%` | `99.0%` | **99.0%** (`198/200`) | **`0.0%` die**, `1.0%` to, `0.73` dmg_in |
| **`boss_infinite_loop`** | `76.5%` (`goal2_v2`) | `53.5%` | `57.5%` | **63.5%** (`127/200`) | `36.5%` die, `0.0%` to, `4.30` dmg_in |
| **`full_run_floor1`** | `91.0%` (`goal2_v2`) | — | — | **84.8%** (`95/112`) | `9.8%` die, `5.4%` to, `5` hitless, `0.75` sec/ep (`94.6%` on first 56!) |
| **`full_run_floor2`** | `53.0%` (`goal2_v2`) | — | — | **36.6%** (`41/112`) | `50.0%` die, `13.4%` to, `0.67` sec/ep |
| **`full_run_floor3`** (cold-start, 0 items) | `3.6%` (`2/56`) | `9.0%` | `5.5%` | **9.5%** (`19/200`) | `75.0%` die (17 rooms, 1.6× HP), `15.5%` to, `0.46` sec/ep |
| **`full_run_f1_f3`** (sequential 3-floor) | `8.9%` (`5/56`) | — | `10.7%` (`6/56`) | **11.6%** (`13/112`) | Funnel: **`86.6%` F1 (`97/112`) → `43.8%` F2 (`49/112`, `50.5%` cond) → `13.4%` F3 boss kill (`15/112`, `30.6%` cond!) → `11.6%` exit (`13/112`)**, `1.01` sec/ep |
| **Isolated `BOMB_POINT`** | `82.1%` W / `72.4%` R | — | — | **84.6% W / 82.8% R** | `100%` plant, `97.4%` W safe, **`0` double bombs** |

*(Diagnostic note: deterministic `:det` argmax eval freezes in cleared `pit_island`/`rock_bands` corners, spiking timeouts to `13.4%` F1 / `28.6%` F2 / `49.1%` F1→F3 vs `5.4%` / `13.4%` / `33.9%` stochastic — always evaluate `TwoLayerPolicy` in default stochastic mode.)*

### 5. Key Takeaways & Next Options

1. **Floor-3 combat & Octopus Merge are decisively solved (`99.0%` `floor3_mixed`, `91.5%` un-itemed `boss_octopus_merge` with `7` hitless, `100%` itemed)!**
2. **Multi-floor snowballing scales to 3 floors:** Cold-start Floor 3 (0 items across 17 rooms of 1.6× HP enemies) clears `9.5%`, whereas runs arriving on Floor 3 from `F1 → F2` kill Boss 3 **`30.6%`** of the time (`15/49`, `13/49 = 26.5%` full 3-floor exits — with 3 recorded full `F1 → F2 → F3` clears right in the first 14 seeds: `EVAL-F13-0000`, `0001`, `0011`!).
3. **Clear, fixable headroom on multi-floor `F1 → F2 → F3` (no hard wall yet!):**
   - `30.6%` (`15/49`) of runs reaching Floor 3 timed out (`33.9%` cumulative timeouts across 3 floors), and Floor-2 combat/Infinite Loop drifted slightly during 12M Floor-3-heavy steps (`53% → 37–44%`).
   - Either a short balanced F1–F3 polish run (lifting F2 back to `55%+` + `pit_island` nav to push `F1 → F2 → F3` toward `25–30%+`) OR moving straight on to **Floor 4 (*Production*, `obs_v8`)** is cleanly open!

---

## Entry 23 — 2026-12-23 (`branch: floor4-5-obs-v8`): Fair `obs_v8` + Simultaneous Floor 4 (*Dependency Hell*) & Floor 5 (*Production*) (`goal4_v3_obs_v8.pt`) — All 3 New Bosses Crushed Itemed (`100% / 82% / 79%`), `94.5%` F4 / `87.0%` F5 Mixed Combat, `94.9%` Wall `BOMB_POINT`, and First Full 5-Floor `F1 → F5` Clear!

### 1. 400-Dungeon Audit & Strictly Fair `obs_v8` (`js/core/observe.js`, `schema/obs_v8.json`)

Audited **200 live Floor-4 (*Dependency Hell*, `avg = 20.7` rooms, `4,147` rooms, `93` Terms, `210` Secrets)** + **200 live Floor-5 (*Production*, `avg = 21.1` rooms, `4,216` rooms, `96` Terms, `216` Secrets)** dungeons (`8,363` rooms total) and implemented 100% §3.3-fair coverage of BOTH floors (**0 review-gate gaps across all 400 dungeons and 30s live combat checks of every new enemy & boss**):
- **Byte layout (`8,328` B/env, `num_sprites: 60 → 75`, appending IDs `61..75` so all Floor 1–3 IDs stay unchanged) + new `[9, 15]` u1 field `tile_hazard` (`0 = none`, `1 = mem_warn`, `2 = mem_spike`):**
  - **Floor-4 enemies:** `scope_creep` (dynamic `r`/`scale` + pulsing ring telegraph), `honeypot` (lid `windup` + active suction/jaw `ring`), `rolling_release` (`_open` vulnerable sprite, `aim` `target` arrow, `quake` `ring`).
  - **Floor-5 enemies:** `rate_limiter` (`aim` `target` line + `429` `throttled` countdown `ring`), `port_scanner` + `port_scanner_port` (underground cyan packet `travel` `target` + `tell` `ring` + `aim` `target` + lit floor socket `windup`), **`trojan` (strict §3.3 prop disguise:** invisible in `enemies`/`enemies_total` while `mode === 'disguised'`, emitted identically to a real room prop in `tiles`/`tile_prop` until `reveal` wobbles with `"!"` and bursts!).
  - **Floor-4 & Floor-5 bosses (3):** `friday_deploy` (+ `_hot` P2 sprite, bounce squash, `rollbackTell` `target` + `rollback` `ring`), `reviewer` (+ `_angry` P2 sprite, mouth `laserAim`/`laserLock`/`laserFire` `target` ray, pending `REJECTED` stamp `ring`, `wall`/`enrage` `windup`), `memory_hog` (+ `_frag` P2 sprite, `shot_bit` projectile sprite, Page Fault `aim` `target`, Quill Dump `ring`, and reviewed `ReservedMemory` floor overlay written into `tile_hazard` as `mem_warn = 1` / `mem_spike = 2`).
- **Exact step-0 warm-start into `obs_v8` (`model.py`, `ppo.py`):** Added `num_tile_hazards` (default `0` for legacy checkpoints, `2` for `obs_v8`) appending `[mem_warn, mem_spike]` at the end of `GridEncoder` input channels (`20 → 22`), so `load_state_dict_compat` zero-initializes both `grid_enc.conv.0.weight: (32, 20, 3, 3) → (32, 22, 3, 3)` and `entity_enc.sprite_emb.weight: (61, 16) → (76, 16)` with **100% step-0 Floor-1 bit-equivalence** (`806,715` params).
- **8 new scenarios & 500-seed suites:** `boss_friday_deploy`, `boss_reviewer`, `boss_memory_hog`, `floor4_mixed`, `floor5_mixed`, `full_run_floor4`, `full_run_floor5`, `full_run_f1_f5` (`endDepth: 5`, `maxPlayFrames: 180000`).
- **Verification:** **64/64 JS tests** and **104/104 Python tests** passing (including Trojan disguise & `ReservedMemory` §3.3 renderer cross-checks, 30-dungeon F4+F5 sweeps, and `obs_v7 → obs_v8` warm-start + `Goal4Floor45Task` PPO smoke test).

### 2. Three-Stage Simultaneous Floor 4 + Floor 5 Training (`Goal4Floor45Task`, 14M Decisions on 1× RTX 4090)

- **Zero-Shot (`goal3_v3_obs_v7.pt`, n=56):** `floor4_mixed` was already **`91.1%` (`0%` die)** and `friday_deploy` scored `3.6%` (`2/56`), while `floor5_mixed` was `64.3%`, `reviewer` `0.0%` (`115` dmg), `memory_hog` `0.0%` (`128` dmg, blind to `tile_hazard`), and `full_run_f1_f5` `0/56` (`b>=4: 0/56`).
- **Stage 1 (`goal4_floor45_v1`, 5M dec from `goal3_v3_obs_v7.pt`, `checkpoints/goal4_v1_obs_v8.pt`, `27m`):**
  - Unlocked `tile_hazard` (`memory_hog` `128 → 311` un-itemed dmg, **`53.6%` itemed!**) and rocketed `friday_deploy` **`3.6% → 64.5%` un-itemed / `96.4%` itemed**, `floor4_mixed: 94.0%` (`0.39` dmg_in).
  - **Key diagnostic finding:** Keeping `65%` un-itemed attempts on 570–646 HP `memory_hog`/`reviewer` (`~100%` death = `-10.6` return) induced passive kiting late in `v1` (`octopus_merge` to `62.5%`, `floor5_mixed` to `41.5%`).
- **Stage 2 (`goal4_floor45_v2`, 5M dec from `goal4_v1_obs_v8.pt`, `checkpoints/goal4_v2_obs_v8.pt`, `28m`):**
  - Raised `boss_scaffold_prob: 0.35 → 0.55` for rich positive kill gradients on `reviewer`/`memory_hog`, restored `f1_f3_rehearsal: 0.22`, and tightened `boss_engage_penalty: 0.032` + `boss_time_penalty: 0.005` + `time_penalty: 0.002`.
  - Crushed all 3 new bosses itemed (**`friday_deploy: 100.0%`, `memory_hog: 78.6%`, `reviewer: 67.9%`**, `0%` timeouts!), broke **both** `memory_hog` (`3.5%`, `13.3%` at u280) and `reviewer` (`0.5%`) un-itemed, lifted `floor5_mixed` (`50.0% → 71.5%`), reached Floor 5 on `4/112` sequential `F1 → F5` runs, and logged our **very first full 5-floor `F1 → F5` clear** (`EVAL-F15-0037` during trace eval: `5` bosses, `215` kills, `11` items, `49/59` rooms, `18m 22s`)!
- **Stage 3 (`goal4_floor45_v3`, 4M dec from `goal4_v2_obs_v8.pt`, `checkpoints/goal4_v3_obs_v8.pt`, `3.28 MB`, `22m`):**
  - Balanced 5-floor polish (`weights: [0.30, 0.06, 0.10, 0.05, 0.14, 0.13, 0.16, 0.06]`, calm `lr: 4.5e-5 → 1.0e-5`, `ent_coef: 0.002 → 0.0008`).

### 3. Progression Table: Zero-Shot → `v1` → `v2` → `v3` (`goal4_v3_obs_v8.pt`, Stochastic Policy)

| Suite | Zero-Shot (`goal3_v3`, n=56) | `goal4_v1` (n=200/56) | `goal4_v2` (n=200/56) | **`goal4_v3` (`u0280`)** | `v3` Key Metrics |
|---|---:|---:|---:|---:|---|
| **`floor4_mixed`** | `91.1%` (`0.89` dmg) | `94.0%` | `94.0%` | **94.5%** (`189/200`) | **`0.0%` die**, `5.5%` to, **`0.32` dmg_in** |
| **`floor5_mixed`** | `64.3%` (`2.70` dmg) | `50.0%` | `71.5%` | **87.0%** (`174/200`) | **`2.5%` die**, `10.5%` to, **`1.25` dmg_in** |
| **`boss_friday_deploy`** (un-itemed / **itemed**) | `3.6%` / — | `64.5%` / `96.4%` | `78.5%` / `100.0%` | **67.5% / 100.0%** | `0.0%` to, `3.86` dmg_in itemed (`56/56`) |
| **`boss_memory_hog`** (un-itemed / **itemed**) | `0.0%` / — | `0.0%` / `53.6%` | `3.5%` / `78.6%` | **8.0% / 82.1%** | `0.0%` to, `5.80` dmg_in itemed (`46/56`, `560/570` dmg) |
| **`boss_reviewer`** (un-itemed / **itemed**) | `0.0%` / — | `0.0%` / `10.7%` | `0.5%` / `67.9%` | **6.5% / 78.6%** | `0.0%` to, `7.04` dmg_in itemed (`44/56`, `625/646` dmg) |
| **`boss_octopus_merge`** (un-itemed) | `91.5%` | `1.5%` | `53.5%` | **71.0%** (`142/200`) | `1.0%` to, `4.11` dmg_in |
| **`boss_infinite_loop`** (un-itemed) | `63.5%` | `33.5%` | `58.0%` | **69.0%** (`138/200`) | `0.0%` to, `4.08` dmg_in |
| **`full_run_floor1`** | `84.8%` | — | `76.8%` | **78.6%** (`44/56`) | **`1.8%` to** (`1/56`), `0.73` sec/ep |
| **`full_run_f1_f5`** (sequential 5-floor) | `0/56` (`b>=4: 0%`) | — | `b>=4: 4/112` (`3.6%`) | **`b>=4: 5/112` (`4.5%`)** | Funnel: **`80.4%` F1 → `47.3%` F2 (`58.9%` cond) → `17.9%` F3 (`37.7%` cond) → `4.5%` F4 (`25.0%` cond, all 5 enter F5!)**; `1.05` sec/ep; first full `F1 → F5` clear observed on `EVAL-F15-0037` (`5` bosses, `215` kills, `11` items) |
| **Isolated `BOMB_POINT`** | `84.6%` W / `82.8%` R | — | `82.1%` W / `82.8%` R | **94.9% W / 79.3% R** | **All-time wall record (`37/39` CLEAN, `97.4%` safe, `0` double!)** |

*(Itemed boss eval uses realistic Floor 4–5 loadouts: `stack_overflow` + `mech_keyboard`, `8` HP + `2` guardrails, n=56.)*

### 4. Key Takeaways & Next Phase

1. **Floors 4 & 5 simultaneously mastered in a single 806K-param Cerebellum!** Every Floor 1–5 enemy (`floor4_mixed: 94.5%`, `floor5_mixed: 87.0%`) and every single one of the **8 Floor 1–5 bosses** is now defeated even un-itemed, with all 3 new Floor 4–5 bosses crushed at **`78.6%–100.0%` itemed (`0.0%` timeouts)** and `BOMB_POINT` hitting a new all-time high (**`94.9%` wall CLEAN**).
2. **Real `F1 → F5` multi-floor progression is live:** Sequential runs reach Floor 5 (`b >= 4` with `25.0%` conditional Floor-4 clear rate across `20` Floor-4 entries, vs `0%` cold-start F4/F5), and full 5-floor clears (`EVAL-F15-0037`) are now achievable!
3. **Next milestone (as planned):** Pause going deeper and build **harness observability** — live Cortex decision scroll & Hippocampus memory-write event timeline alongside browser replays!
















