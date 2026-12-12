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

