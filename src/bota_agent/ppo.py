"""Recurrent sequence-chunked PPO trainer for Binding of the Agent (`src/bota_agent/ppo.py`).

Key design properties:
  - Sequence-chunked truncated BPTT (`rollout_steps` split into `seq_len` chunks with stored initial GRU state).
  - Exact `NEXT_STEP` autoreset handling: dummy reset transitions (`info["reset"] == True`) are masked out of
    GAE, policy loss, value loss, and entropy, and GRU hidden state is zeroed right before each episode's step 0.
  - Exact `time_limit` truncation bootstrapping: `V(s', h')` is bootstrapped on `time_limit` truncations while
    keeping `done=True` so GAE never leaks across episode boundaries (zero bootstrap on `terminated` and `fault`).
  - Hardware headroom enforced by default: `workers=14` (≥1 core free on 16C/32T) and `vram_headroom_gb=4.0`.
  - Generous telemetry & artifacts: `config.json`, `metrics.jsonl`, periodic + `latest.pt` + `best.pt`
    checkpoints (resumable), and periodic fixed-seed evaluations with saved replay recordings.
"""
from __future__ import annotations

import json
import math
import subprocess
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
from tqdm.auto import tqdm

from bota_harness import BotaVecEnv, REASONS

from .cortex import AlgorithmicCortex, TwoLayerPolicy
from .evaluate import evaluate, load_suite, write_run
from .intent import GRID_COLS, GRID_ROWS, INTENT_DIM
from .model import (
    ControlNet,
    H_CLOCK,
    ModelConfig,
    OBS_KEYS_REQUIRED,
    P_FRESH,
    P_X,
    P_Y,
    TorchPolicy,
    configure_device,
    load_state_dict_compat,
    obs_to_torch,
)
from .tasks import BaseCombatTask, RewardConfig, make_task

TIME_LIMIT_REASON_ID = REASONS.index("time_limit")


@dataclass(frozen=True)
class PPOConfig:
    """Hyperparameters and runtime settings for recurrent PPO."""

    # Task & environment
    task: str = "single_bug"
    task_kwargs: dict[str, Any] = field(default_factory=dict)
    num_envs: int = 112               # 14 workers x 8 envs (sweet spot on 7950X3D + RTX 4090)
    workers: int = 14                 # keeps >=1 full core free on 16-core / 32-thread CPU
    frame_skip: int = 4
    seed: int = 0
    vram_headroom_gb: float = 4.0

    # Rollout & PPO schedule
    total_decisions: int = 500_000    # total valid agent decisions (~2M game frames at frame_skip=4)
    rollout_steps: int = 128          # decisions per env per update (112 x 128 = 14,336 dec/update)
    seq_len: int = 32                 # truncated BPTT chunk length (must divide rollout_steps)
    num_minibatches: int = 8          # chunks per update / 8
    update_epochs: int = 4
    gamma: float = 0.996
    gae_lambda: float = 0.95
    lr: float = 3e-4
    lr_end: float = 5e-5
    anneal_lr: bool = True
    clip_coef: float = 0.2
    vf_clip_coef: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.015
    ent_coef_end: float = 0.005
    anneal_ent: bool = True
    max_grad_norm: float = 0.5
    target_kl: float | None = None

    # Logging, checkpointing & periodic evaluation
    out_dir: str = "runs/train"
    run_name: str | None = None
    save_every_updates: int = 10
    eval_every_updates: int = 10
    eval_suites: tuple[str, ...] = ("single_bug",)
    eval_episodes: int = 200          # fast periodic eval; full 500/1000 at end
    eval_final_episodes: int | None = None
    eval_record: int = 20             # generous replay recording count
    eval_deterministic: bool = False
    eval_envs: int = 56
    eval_workers: int = 14
    log_every_updates: int = 1
    progress_bar: bool = True
    init_weights: str | None = None   # weights-only warm start (fresh Adam + LR/ent schedule)
    reset_push_head_bias: float | None = None  # optional re-init of `head_push` on warm-start (breaks saturated push prior)
    resume: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _git_head() -> str | None:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).resolve().parents[2],
                                      stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except Exception:
        return None


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    valids: np.ndarray,
    last_value: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute masked GAE advantages and returns over `(T, N)` rollout buffers.

    `valids[t, i] == False` marks a dummy `NEXT_STEP` autoreset step (never part of an episode).
    Truncation bootstrapping must already be folded into `rewards[t, i] += gamma * V(s')` with `dones[t, i] = True`.
    """
    t_steps, n_envs = rewards.shape
    adv = np.zeros((t_steps, n_envs), dtype=np.float32)
    last_gae = np.zeros(n_envs, dtype=np.float32)
    for t in range(t_steps - 1, -1, -1):
        next_val = last_value if t == t_steps - 1 else values[t + 1]
        next_non_term = 1.0 - dones[t].astype(np.float32)
        delta = rewards[t] + gamma * next_val * next_non_term - values[t]
        last_gae = np.where(valids[t], delta + gamma * gae_lambda * next_non_term * last_gae, 0.0).astype(np.float32)
        adv[t] = last_gae
    returns = adv + values
    return adv, returns


def save_checkpoint(
    path: Path,
    *,
    net: ControlNet,
    optimizer: torch.optim.Optimizer,
    ppo_cfg: PPOConfig,
    reward_cfg: RewardConfig,
    update: int,
    global_decisions: int,
    env_describe: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save a full resumable training checkpoint under git-ignored `runs/`.

    Note: For relevant milestones (e.g. Goal 0c+), also export and commit a compact weights-only dump
    (same dict without `optimizer_state`, ~3.2 MB at ~800k params) under `checkpoints/` — `load_checkpoint_policy()`
    loads those directly without needing optimizer state.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": 1,
        "model_state": net.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "model_cfg": net.cfg.to_dict(),
        "ppo_cfg": ppo_cfg.to_dict(),
        "reward_cfg": reward_cfg.to_dict(),
        "update": int(update),
        "global_decisions": int(global_decisions),
        "env_describe": env_describe,
        "extra": extra or {},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> dict[str, Any]:
    return torch.load(Path(path), map_location=device, weights_only=False)


def load_checkpoint_policy(
    path: str | Path,
    *,
    device: str | torch.device | None = None,
    deterministic: bool = False,
    seed: int = 0,
    vram_headroom_gb: float = 4.0,
) -> TorchPolicy:
    """Load a saved `.pt` checkpoint directly into a `TorchPolicy` for evaluation or replay generation."""
    dev = configure_device(device, vram_headroom_gb=vram_headroom_gb)
    ckpt = load_checkpoint(path, device=dev)
    net = ControlNet(ModelConfig(**ckpt["model_cfg"]))
    net.load_state_dict(ckpt["model_state"])
    label = f"ckpt:{Path(path).stem}" + (":det" if deterministic else "")
    return TorchPolicy(net, device=dev, deterministic=deterministic, seed=seed, name=label, checkpoint=str(path))


def load_two_layer_policy(
    path: str | Path,
    *,
    device: str | torch.device | None = None,
    deterministic: bool = False,
    seed: int = 0,
    vram_headroom_gb: float = 4.0,
) -> TwoLayerPolicy:
    """Load a saved `.pt` `Cerebellum` checkpoint wrapped in `TwoLayerPolicy(..., AlgorithmicCortex)`."""
    dev = configure_device(device, vram_headroom_gb=vram_headroom_gb)
    ckpt = load_checkpoint(path, device=dev)
    net = ControlNet(ModelConfig(**ckpt["model_cfg"]))
    net.load_state_dict(ckpt["model_state"])
    supports_bomb = net.cfg.goal_dim >= INTENT_DIM
    label = f"two_layer:{Path(path).stem}" + (":det" if deterministic else "")
    return TwoLayerPolicy(
        net,
        lambda: AlgorithmicCortex(bomb_secret_walls=supports_bomb),
        device=dev,
        deterministic=deterministic,
        seed=seed,
        name=label,
        checkpoint=str(path),
    )


def load_llm_two_layer_policy(
    path: str | Path,
    *,
    model: str = "gemma4-26b-a4b",
    registry_path: str | Path | None = None,
    strict_allowlist: bool = False,
    base_url: str | None = None,
    think: bool | None = None,
    include_room_map: bool | None = None,
    room_map_mode: str | None = None,
    include_floor_map: bool | None = None,
    include_notes: bool | None = None,
    history_turns: int | None = None,
    device: str | torch.device | None = None,
    deterministic: bool = False,
    seed: int = 0,
    vram_headroom_gb: float = 4.0,
    register_gguf: bool = True,
) -> TwoLayerPolicy:
    """Load a saved `.pt` `Cerebellum` checkpoint wrapped in `TwoLayerPolicy(..., OllamaCortex)`.

    `model` can be a preset in `configs/cortex_models.yaml`, a local downloaded `.gguf` path,
    or any Ollama tag. Defaults `Cerebellum` to CPU (from registry `cerebellum_device: "cpu"`)
    so heavy 26B-27B models get 100% of GPU VRAM headroom.
    """
    from .llm_cortex import OllamaClient, OllamaCortex, resolve_cortex_model

    overrides: dict[str, Any] = {}
    if base_url is not None:
        overrides["base_url"] = base_url
    if think is not None:
        overrides["think"] = think
        if think is True:
            overrides["num_predict"] = 1024
    if include_room_map is not None:
        overrides["include_room_map"] = include_room_map
    if room_map_mode is not None:
        overrides["room_map_mode"] = room_map_mode
    if include_floor_map is not None:
        overrides["include_floor_map"] = include_floor_map
    if include_notes is not None:
        overrides["include_notes"] = include_notes
    if history_turns is not None:
        overrides["history_turns"] = int(history_turns)

    resolved = resolve_cortex_model(
        model,
        registry_path=registry_path,
        strict_allowlist=strict_allowlist,
        overrides=overrides,
        register_gguf=register_gguf,
    )
    o_cfg = resolved.config
    target_device = device if device is not None else resolved.cerebellum_device
    dev = configure_device(target_device, vram_headroom_gb=vram_headroom_gb)
    ckpt = load_checkpoint(path, device=dev)
    net = ControlNet(ModelConfig(**ckpt["model_cfg"]))
    net.load_state_dict(ckpt["model_state"])
    if net.cfg.goal_dim < INTENT_DIM and o_cfg.enable_bomb:
        from dataclasses import replace
        o_cfg = replace(o_cfg, enable_bomb=False)
    shared_client = OllamaClient(o_cfg.resolved_base_url())
    model_label = resolved.preset or o_cfg.model
    label = f"ollama:{Path(path).stem}:{model_label}" + (":det" if deterministic else "")
    return TwoLayerPolicy(
        net,
        lambda: OllamaCortex(o_cfg, client=shared_client),
        device=dev,
        deterministic=deterministic,
        seed=seed,
        name=label,
        checkpoint=str(path),
        cortex_meta={"backend": "ollama", "cerebellum_device": str(dev), **o_cfg.to_dict()},
    )


def _slice_obs_np(obs: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[idx] for k, v in obs.items()}


def _run_periodic_eval(
    net: ControlNet,
    device: torch.device,
    suites: Sequence[str],
    out_dir: Path,
    *,
    episodes: int | None,
    record: int,
    deterministic: bool,
    num_envs: int,
    workers: int,
    frame_skip: int,
    seed: int,
    label: str,
    progress_bar: bool = True,
) -> dict[str, dict[str, Any]]:
    was_training = net.training
    net.eval()
    results_summary: dict[str, dict[str, Any]] = {}
    try:
        for s_name in suites:
            suite = load_suite(s_name, episodes=episodes)
            if suite.scenario.get("kind") == "full_run":
                supports_bomb = net.cfg.goal_dim >= INTENT_DIM
                pol: Any = TwoLayerPolicy(
                    net,
                    lambda sb=supports_bomb: AlgorithmicCortex(bomb_secret_walls=sb),
                    device=device,
                    deterministic=deterministic,
                    seed=seed,
                    name=f"{label}:2L",
                )
            else:
                pol = TorchPolicy(net, device=device, deterministic=deterministic, seed=seed, name=label)
            s_out = out_dir / s_name
            eval_bar = tqdm(
                total=len(suite.seeds),
                desc=f"eval:{s_name}",
                unit="ep",
                leave=False,
                dynamic_ncols=True,
                disable=None if progress_bar else True,
            )

            def _cb(done: int, _total: int, bar=eval_bar) -> None:
                delta = done - bar.n
                if delta > 0:
                    bar.update(delta)

            try:
                run = evaluate(
                    pol, suite,
                    num_envs=num_envs, workers=workers,
                    record=record, recordings_dir=s_out / "recordings",
                    progress=_cb if not eval_bar.disable else None,
                    frame_skip=frame_skip,
                )
            finally:
                eval_bar.close()
            write_run(run, s_out)
            results_summary[s_name] = run.summary
    finally:
        if was_training:
            net.train()
    return results_summary


def train_ppo(
    ppo_cfg: PPOConfig | None = None,
    model_cfg: ModelConfig | None = None,
    reward_cfg: RewardConfig | None = None,
    task: BaseCombatTask | None = None,
) -> Path:
    """Run recurrent PPO training and return the run output directory."""
    cfg = ppo_cfg or PPOConfig()
    if cfg.rollout_steps % cfg.seq_len != 0:
        raise ValueError(f"rollout_steps ({cfg.rollout_steps}) must be divisible by seq_len ({cfg.seq_len})")

    r_cfg = reward_cfg or RewardConfig(gamma=cfg.gamma)
    if abs(r_cfg.gamma - cfg.gamma) > 1e-6:
        raise ValueError(f"reward_cfg.gamma ({r_cfg.gamma}) must match ppo_cfg.gamma ({cfg.gamma})")

    if cfg.init_weights and cfg.resume:
        raise ValueError("Cannot specify both `init_weights` and `resume`; use `init_weights` for warm-start or `resume` to continue an interrupted run.")

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = configure_device(None, vram_headroom_gb=cfg.vram_headroom_gb)

    train_task = task or make_task(cfg.task, reward_cfg=r_cfg, **cfg.task_kwargs)
    env = BotaVecEnv(
        num_envs=cfg.num_envs,
        task=train_task,
        workers=cfg.workers,
        frame_skip=cfg.frame_skip,
        probe=True,
        max_reset_retries=32,
    )

    pbar: Any = None
    try:
        ckpt: dict[str, Any] | None = None
        if cfg.resume:
            ckpt = load_checkpoint(cfg.resume, device=device)
        elif cfg.init_weights:
            ckpt = load_checkpoint(cfg.init_weights, device=device)

        if model_cfg is not None:
            m_cfg = model_cfg
        elif ckpt is not None and "model_cfg" in ckpt:
            m_cfg = ModelConfig(**ckpt["model_cfg"])
        else:
            m_cfg = ModelConfig.from_vocab(env.obs_vocab)

        net = ControlNet(m_cfg).to(device)
        optimizer = torch.optim.Adam(net.parameters(), lr=cfg.lr, eps=1e-5)

        start_update = 0
        global_decisions = 0
        if cfg.resume:
            assert ckpt is not None
            net.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            start_update = int(ckpt.get("update", 0))
            global_decisions = int(ckpt.get("global_decisions", 0))
        elif cfg.init_weights:
            assert ckpt is not None
            expanded = load_state_dict_compat(net, ckpt["model_state"])
            if expanded:
                print(f"[PPO] Warm-start shape expansion (zero-init): {', '.join(expanded)}", flush=True)
            if cfg.reset_push_head_bias is not None:
                nn.init.orthogonal_(net.head_push.weight, gain=0.01)
                with torch.no_grad():
                    net.head_push.bias.zero_()
                    net.head_push.bias[1] = float(cfg.reset_push_head_bias)
                print(f"[PPO] Re-initialized head_push (bias=[0.0, {cfg.reset_push_head_bias:.2f}])", flush=True)

        stamp = time.strftime("%Y%m%d-%H%M%S")
        run_tag = cfg.run_name or f"{cfg.task}-{m_cfg.core}-{stamp}"
        run_dir = Path(cfg.out_dir) / run_tag
        run_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir = run_dir / "checkpoints"
        eval_dir = run_dir / "evals"

        env_desc = env.describe()
        config_doc = {
            "git_commit": _git_head(),
            "device": str(device),
            "params": net.parameter_breakdown(),
            "ppo": cfg.to_dict(),
            "model": m_cfg.to_dict(),
            "reward": r_cfg.to_dict(),
            "env": env_desc,
        }
        (run_dir / "config.json").write_text(json.dumps(config_doc, indent=2, default=str) + "\n", encoding="utf-8")

        # Prepare rollout buffers on CPU (obs_v2 is ~6.7 KB/env -> ~96 MB for 128 x 112)
        T, N, L = cfg.rollout_steps, cfg.num_envs, cfg.seq_len
        n_chunks = T // L
        total_chunks = n_chunks * N
        if total_chunks < cfg.num_minibatches:
            raise ValueError(f"total_chunks ({total_chunks}) < num_minibatches ({cfg.num_minibatches})")

        obs_keys = (
            list(OBS_KEYS_REQUIRED)
            + (["items", "item_mask"] if m_cfg.use_items else [])
            + (["tile_hazard"] if m_cfg.num_tile_hazards > 0 and "tile_hazard" in env.single_observation_space.spaces else [])
        )
        obs, info = env.reset(seed=cfg.seed)
        has_goal_task = bool(getattr(train_task, "supports_macro_goal", False))
        if has_goal_task and hasattr(train_task, "goal_grid_mode"):
            # Keep task goal_grid encoding aligned with ModelConfig (e.g. "geodesic" vs "onehot").
            train_task.goal_grid_mode = m_cfg.goal_grid_mode  # type: ignore[attr-defined]
        if has_goal_task:
            train_task.on_reset_obs(obs, info["probe"], env.probe_names)  # type: ignore[attr-defined]
        else:
            train_task.on_reset(info["probe"], env.probe_names)

        use_room_clock = bool(m_cfg.room_clock)
        reset_h_on_room = bool(m_cfg.reset_hidden_on_room)
        room_entry_clock = obs["hud"][:, H_CLOCK].astype(np.float64).copy()

        def _net_obs_np(raw_obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
            if not use_room_clock:
                return raw_obs
            out = dict(raw_obs)
            hud_c = raw_obs["hud"].copy()
            hud_c[:, H_CLOCK] = np.maximum(0.0, hud_c[:, H_CLOCK].astype(np.float64) - room_entry_clock).astype(np.float32)
            out["hud"] = hud_c
            return out

        use_goal_vec = m_cfg.goal_dim > 0
        use_goal_grid = m_cfg.use_goal_grid

        def _current_goals(cur_obs: dict[str, np.ndarray]) -> tuple[np.ndarray | None, np.ndarray | None]:
            if has_goal_task:
                gv, gg = train_task.get_macro_goal(cur_obs, goal_dim=m_cfg.goal_dim)  # type: ignore[attr-defined]
                return (gv if use_goal_vec else None), (gg if use_goal_grid else None)
            gv_out: np.ndarray | None = None
            gg_out: np.ndarray | None = None
            if use_goal_vec:
                gv_out = np.zeros((N, m_cfg.goal_dim), dtype=np.float32)
                gv_out[:, 0] = 1.0  # default COMBAT mode
            if use_goal_grid:
                gg_out = np.zeros((N, GRID_ROWS, GRID_COLS), dtype=np.float32)
            return gv_out, gg_out

        obs_buf = {k: np.empty((T, *obs[k].shape), dtype=obs[k].dtype) for k in obs_keys}
        goal_buf = np.empty((T, N, m_cfg.goal_dim), dtype=np.float32) if use_goal_vec else None
        goal_grid_buf = np.empty((T, N, GRID_ROWS, GRID_COLS), dtype=np.float32) if use_goal_grid else None
        actions_buf = np.empty((T, N, 4), dtype=np.int64)
        logp_buf = np.empty((T, N), dtype=np.float32)
        values_buf = np.empty((T, N), dtype=np.float32)
        rewards_buf = np.empty((T, N), dtype=np.float32)
        dones_buf = np.empty((T, N), dtype=bool)
        valids_buf = np.empty((T, N), dtype=bool)
        resets_buf = np.empty((T, N), dtype=bool)
        chunk_h0 = (
            torch.zeros((n_chunks, 1, N, m_cfg.d_trunk), dtype=torch.float32, device=device)
            if m_cfg.core == "gru" else None
        )

        h = net.initial_hidden(N, device=device)
        is_reset_obs = np.ones(N, dtype=bool)

        recent_eps: deque[dict[str, Any]] = deque(maxlen=400)
        num_updates = max(1, math.ceil((cfg.total_decisions - global_decisions) / (T * N)))
        best_eval_score = -1.0
        t_train0 = time.perf_counter()

        metrics_path = run_dir / "metrics.jsonl"
        init_note = f" init={cfg.init_weights}" if cfg.init_weights else (f" resume={cfg.resume}" if cfg.resume else "")
        print(
            f"[PPO] run={run_tag} device={device} params={net.parameter_breakdown()['total']:,} "
            f"envs={N} workers={cfg.workers} T={T} L={L} updates={num_updates} target_dec={cfg.total_decisions:,}{init_note}",
            flush=True,
        )

        pbar = tqdm(
            range(1, num_updates + 1),
            total=num_updates,
            desc=run_tag,
            unit="upd",
            dynamic_ncols=True,
            disable=None if cfg.progress_bar else True,
        )
        for rel_u in pbar:
            update = start_update + rel_u
            frac = min(1.0, global_decisions / max(1, cfg.total_decisions))
            cur_lr = cfg.lr + (cfg.lr_end - cfg.lr) * frac if cfg.anneal_lr else cfg.lr
            cur_ent = cfg.ent_coef + (cfg.ent_coef_end - cfg.ent_coef) * frac if cfg.anneal_ent else cfg.ent_coef
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            # ---- 1. Collect rollout (T steps across N envs) ----
            net.eval()
            t_roll0 = time.perf_counter()
            step_faults = 0
            for t in range(T):
                if chunk_h0 is not None and (t % L == 0):
                    assert h is not None
                    chunk_h0[t // L].copy_(h)

                net_obs = _net_obs_np(obs)
                for k in obs_keys:
                    obs_buf[k][t] = net_obs[k]
                resets_buf[t] = is_reset_obs

                gv_np, gg_np = _current_goals(obs)
                if goal_buf is not None and gv_np is not None:
                    goal_buf[t] = gv_np
                if goal_grid_buf is not None and gg_np is not None:
                    goal_grid_buf[t] = gg_np

                t_obs = obs_to_torch(net_obs, device, include_items=m_cfg.use_items)
                t_goal = torch.from_numpy(gv_np).to(device, non_blocking=True) if gv_np is not None else None
                t_ggrid = torch.from_numpy(gg_np).to(device, non_blocking=True) if gg_np is not None else None
                act_t, lp_t, _, val_t, next_h = net.act_step(t_obs, h, macro_goal=t_goal, goal_grid=t_ggrid)
                act_np = act_t.cpu().numpy()

                next_obs, rew, term, trunc, info = env.step(act_np)
                was_reset = info["reset"]
                valid = ~was_reset

                # Detect room transitions (door/warp crossings + resets) for room-relative clock & GRU reset
                next_clk = next_obs["hud"][:, H_CLOCK].astype(np.float64)
                jumped_room = (
                    (np.abs(next_obs["player"][:, P_X] - obs["player"][:, P_X]) > 280.0)
                    | (np.abs(next_obs["player"][:, P_Y] - obs["player"][:, P_Y]) > 220.0)
                )
                room_entered = was_reset | (next_obs["player"][:, P_FRESH] > 0.5) | jumped_room | (next_clk < room_entry_clock)
                if room_entered.any():
                    room_entry_clock[room_entered] = next_clk[room_entered]

                # Snapshot per-env timeout-bootstrap eligibility BEFORE goal state updates on reset
                if has_goal_task:
                    boot_mask = train_task.should_bootstrap_timeout()  # type: ignore[attr-defined]
                    rew = train_task.step_goal_reward(obs, next_obs, rew, term, trunc, info)  # type: ignore[attr-defined]
                else:
                    boot_mask = np.full(N, r_cfg.timeout_penalty == 0.0, dtype=bool)

                actions_buf[t] = act_np
                logp_buf[t] = lp_t.cpu().numpy()
                values_buf[t] = val_t.cpu().numpy()
                rewards_buf[t] = rew
                valids_buf[t] = valid

                # Truncation bootstrapping on time_limit (only when timeout is not penalized as a terminal failure)
                if boot_mask.any():
                    trunc_boot = valid & trunc & (info["reason"] == TIME_LIMIT_REASON_ID) & boot_mask
                    if trunc_boot.any():
                        b_idx = np.flatnonzero(trunc_boot)
                        b_net_obs = _net_obs_np(next_obs)
                        b_obs = obs_to_torch(_slice_obs_np(b_net_obs, b_idx), device, include_items=m_cfg.use_items)
                        b_h = next_h[:, b_idx] if next_h is not None else None
                        if reset_h_on_room and b_h is not None and room_entered[b_idx].any():
                            b_h = b_h.clone()
                            b_h[:, room_entered[b_idx], :] = 0.0
                        b_gv, b_gg = _current_goals(next_obs)
                        b_goal = torch.from_numpy(b_gv[b_idx]).to(device, non_blocking=True) if b_gv is not None else None
                        b_ggrid = torch.from_numpy(b_gg[b_idx]).to(device, non_blocking=True) if b_gg is not None else None
                        with torch.no_grad():
                            _, b_val, _ = net.forward_step(b_obs, b_h, macro_goal=b_goal, goal_grid=b_ggrid)
                        rewards_buf[t, b_idx] += cfg.gamma * b_val.cpu().numpy()

                dones_buf[t] = valid & (term | trunc)

                # Reset GRU hidden state on episode autoreset (and on room entry when reset_hidden_on_room=True)
                h_reset_mask = (was_reset | room_entered) if reset_h_on_room else was_reset
                if h_reset_mask.any() and next_h is not None:
                    r_idx = np.flatnonzero(h_reset_mask)
                    next_h = next_h.clone()
                    next_h[:, r_idx, :] = 0.0
                is_reset_obs = h_reset_mask.copy()
                h = next_h
                obs = next_obs

                if "_result" in info:
                    for i in np.flatnonzero(info["_result"]):
                        res = info["result"][i]
                        if res.reason in ("fault", "unreviewed"):
                            step_faults += 1
                        recent_eps.append({
                            "success": bool(res.success),
                            "death": res.reason == "death",
                            "timeout": res.reason == "time_limit",
                            "ret": float(res.total_reward),
                            "secs": float(res.play_frames / 60.0),
                            "dmg_in": float(res.events.get("damage_taken", 0.0)),
                            "dmg_out": float(res.events.get("damage_dealt", 0.0)),
                            "kills": float(res.events.get("kills", 0.0)),
                        })

            roll_secs = time.perf_counter() - t_roll0
            valid_decisions = int(valids_buf.sum())
            global_decisions += valid_decisions

            # Bootstrap value at end of rollout for ongoing episodes
            with torch.no_grad():
                last_obs_t = obs_to_torch(_net_obs_np(obs), device, include_items=m_cfg.use_items)
                l_gv, l_gg = _current_goals(obs)
                l_goal = torch.from_numpy(l_gv).to(device, non_blocking=True) if l_gv is not None else None
                l_ggrid = torch.from_numpy(l_gg).to(device, non_blocking=True) if l_gg is not None else None
                _, last_val_t, _ = net.forward_step(last_obs_t, h, macro_goal=l_goal, goal_grid=l_ggrid)
                last_val = last_val_t.cpu().numpy()

            adv_np, ret_np = compute_gae(
                rewards_buf, values_buf, dones_buf, valids_buf, last_val, cfg.gamma, cfg.gae_lambda
            )
            valid_adv = adv_np[valids_buf]
            adv_mean = float(valid_adv.mean()) if len(valid_adv) else 0.0
            adv_std = float(valid_adv.std()) if len(valid_adv) else 1.0
            adv_norm = (adv_np - adv_mean) / (adv_std + 1e-8)

            # Explained variance over valid transitions
            y_true = ret_np[valids_buf]
            y_pred = values_buf[valids_buf]
            var_y = float(np.var(y_true)) if len(y_true) else 0.0
            explained_var = float(1.0 - np.var(y_true - y_pred) / var_y) if var_y > 1e-8 else 0.0

            # ---- 2. Sequence-chunked PPO update ----
            # Reshape (T, N, ...) -> (n_chunks, L, N, ...) -> (C = n_chunks * N, L, ...)
            def _to_chunks(arr: np.ndarray) -> np.ndarray:
                sh = arr.shape[2:]
                return arr.reshape(n_chunks, L, N, *sh).transpose(0, 2, 1, *range(3, 3 + len(sh))).reshape(total_chunks, L, *sh)

            c_obs = {k: _to_chunks(obs_buf[k]) for k in obs_keys}
            c_goal = _to_chunks(goal_buf) if goal_buf is not None else None
            c_ggrid = _to_chunks(goal_grid_buf) if goal_grid_buf is not None else None
            c_act = _to_chunks(actions_buf)
            c_lp = _to_chunks(logp_buf)
            c_val = _to_chunks(values_buf)
            c_adv = _to_chunks(adv_norm)
            c_ret = _to_chunks(ret_np)
            c_valid = _to_chunks(valids_buf)
            c_reset = _to_chunks(resets_buf)
            c_h0 = chunk_h0.permute(1, 0, 2, 3).reshape(1, total_chunks, m_cfg.d_trunk) if chunk_h0 is not None else None

            net.train()
            t_upd0 = time.perf_counter()
            pg_losses, v_losses, entropies, kls, clipfracs, gnorms = [], [], [], [], [], []
            chunk_idx = np.arange(total_chunks)
            mb_size = total_chunks // cfg.num_minibatches

            stop_early = False
            for _ in range(cfg.update_epochs):
                np.random.shuffle(chunk_idx)
                for start in range(0, total_chunks, mb_size):
                    mb = chunk_idx[start : start + mb_size]
                    if len(mb) == 0:
                        continue
                    # Convert (mb, L, ...) -> (L, mb, ...) on GPU
                    mb_obs: dict[str, torch.Tensor] = {}
                    for k in obs_keys:
                        arr = np.ascontiguousarray(np.swapaxes(c_obs[k][mb], 0, 1))
                        t_arr = torch.from_numpy(arr)
                        if k.endswith("_mask"):
                            mb_obs[k] = t_arr.to(device=device, dtype=torch.bool, non_blocking=True)
                        elif arr.dtype == np.uint8:
                            mb_obs[k] = t_arr.to(device=device, dtype=torch.uint8, non_blocking=True)
                        else:
                            mb_obs[k] = t_arr.to(device=device, dtype=torch.float32, non_blocking=True)

                    mb_act = torch.from_numpy(np.ascontiguousarray(c_act[mb].swapaxes(0, 1))).to(device, non_blocking=True)
                    mb_old_lp = torch.from_numpy(np.ascontiguousarray(c_lp[mb].swapaxes(0, 1))).to(device, non_blocking=True)
                    mb_old_v = torch.from_numpy(np.ascontiguousarray(c_val[mb].swapaxes(0, 1))).to(device, non_blocking=True)
                    mb_adv = torch.from_numpy(np.ascontiguousarray(c_adv[mb].swapaxes(0, 1))).to(device, non_blocking=True)
                    mb_ret = torch.from_numpy(np.ascontiguousarray(c_ret[mb].swapaxes(0, 1))).to(device, non_blocking=True)
                    mb_valid = torch.from_numpy(np.ascontiguousarray(c_valid[mb].swapaxes(0, 1))).to(device, dtype=torch.float32, non_blocking=True)
                    mb_reset = torch.from_numpy(np.ascontiguousarray(c_reset[mb].swapaxes(0, 1))).to(device, dtype=torch.bool, non_blocking=True)
                    mb_h0 = c_h0[:, mb, :].contiguous() if c_h0 is not None else None
                    mb_goal = (
                        torch.from_numpy(np.ascontiguousarray(c_goal[mb].swapaxes(0, 1))).to(device, non_blocking=True)
                        if c_goal is not None else None
                    )
                    mb_ggrid = (
                        torch.from_numpy(np.ascontiguousarray(c_ggrid[mb].swapaxes(0, 1))).to(device, non_blocking=True)
                        if c_ggrid is not None else None
                    )

                    denom = mb_valid.sum().clamp(min=1.0)
                    new_lp, ent, new_v = net.evaluate_actions(
                        mb_obs,
                        mb_act,
                        hidden0=mb_h0,
                        resets_seq=mb_reset,
                        macro_goal_seq=mb_goal,
                        goal_grid_seq=mb_ggrid,
                    )

                    log_ratio = new_lp - mb_old_lp
                    ratio = log_ratio.exp()
                    with torch.no_grad():
                        approx_kl = (((ratio - 1.0) - log_ratio) * mb_valid).sum() / denom
                        clipfrac = (((ratio - 1.0).abs() > cfg.clip_coef).float() * mb_valid).sum() / denom

                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * ratio.clamp(1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                    pg_loss = (torch.maximum(pg1, pg2) * mb_valid).sum() / denom

                    if cfg.vf_clip_coef > 0:
                        v_unclipped = (new_v - mb_ret) ** 2
                        v_clipped = mb_old_v + (new_v - mb_old_v).clamp(-cfg.vf_clip_coef, cfg.vf_clip_coef)
                        v_loss = 0.5 * (torch.maximum(v_unclipped, (v_clipped - mb_ret) ** 2) * mb_valid).sum() / denom
                    else:
                        v_loss = 0.5 * (((new_v - mb_ret) ** 2) * mb_valid).sum() / denom

                    ent_mean = (ent * mb_valid).sum() / denom
                    loss = pg_loss + cfg.vf_coef * v_loss - cur_ent * ent_mean

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    gn = float(nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm).item())
                    optimizer.step()

                    pg_losses.append(float(pg_loss.item()))
                    v_losses.append(float(v_loss.item()))
                    entropies.append(float(ent_mean.item()))
                    kls.append(float(approx_kl.item()))
                    clipfracs.append(float(clipfrac.item()))
                    gnorms.append(gn)

                    if cfg.target_kl is not None and float(approx_kl.item()) > cfg.target_kl:
                        stop_early = True
                        break
                if stop_early:
                    break

            upd_secs = time.perf_counter() - t_upd0
            total_secs = time.perf_counter() - t_train0
            step_secs = roll_secs + upd_secs
            dec_per_sec = valid_decisions / max(step_secs, 1e-6)

            ep_stats: dict[str, float] = {}
            if recent_eps:
                ep_stats = {
                    "ep_n": float(len(recent_eps)),
                    "win_rate": float(np.mean([e["success"] for e in recent_eps])),
                    "death_rate": float(np.mean([e["death"] for e in recent_eps])),
                    "timeout_rate": float(np.mean([e["timeout"] for e in recent_eps])),
                    "return_mean": float(np.mean([e["ret"] for e in recent_eps])),
                    "secs_mean": float(np.mean([e["secs"] for e in recent_eps])),
                    "dmg_in_mean": float(np.mean([e["dmg_in"] for e in recent_eps])),
                    "dmg_out_mean": float(np.mean([e["dmg_out"] for e in recent_eps])),
                }

            row: dict[str, Any] = {
                "update": update,
                "decisions": global_decisions,
                "frames": global_decisions * cfg.frame_skip,
                "wall_secs": round(total_secs, 2),
                "roll_secs": round(roll_secs, 3),
                "upd_secs": round(upd_secs, 3),
                "dec_per_sec": round(dec_per_sec, 1),
                "frames_per_sec": round(dec_per_sec * cfg.frame_skip, 1),
                "lr": cur_lr,
                "ent_coef": cur_ent,
                "pg_loss": float(np.mean(pg_losses)),
                "v_loss": float(np.mean(v_losses)),
                "entropy": float(np.mean(entropies)),
                "approx_kl": float(np.mean(kls)),
                "clipfrac": float(np.mean(clipfracs)),
                "grad_norm": float(np.mean(gnorms)),
                "explained_var": explained_var,
                "faults": step_faults,
                "vram_mb": round(torch.cuda.max_memory_allocated(device) / 1e6, 1) if device.type == "cuda" else 0.0,
                **ep_stats,
            }

            # ---- 3. Periodic checkpointing & evaluation ----
            is_last = rel_u == num_updates
            if cfg.save_every_updates > 0 and (rel_u % cfg.save_every_updates == 0 or is_last):
                save_checkpoint(
                    ckpt_dir / f"ckpt_u{update:04d}.pt",
                    net=net, optimizer=optimizer, ppo_cfg=cfg, reward_cfg=r_cfg,
                    update=update, global_decisions=global_decisions, env_describe=env_desc,
                )
                save_checkpoint(
                    ckpt_dir / "latest.pt",
                    net=net, optimizer=optimizer, ppo_cfg=cfg, reward_cfg=r_cfg,
                    update=update, global_decisions=global_decisions, env_describe=env_desc,
                )

            if cfg.eval_suites and cfg.eval_every_updates > 0 and (rel_u % cfg.eval_every_updates == 0 or is_last):
                ev_eps = cfg.eval_final_episodes if is_last else cfg.eval_episodes
                ev_out = eval_dir / f"u{update:04d}"
                ev_sum = _run_periodic_eval(
                    net, device, cfg.eval_suites, ev_out,
                    episodes=ev_eps, record=cfg.eval_record,
                    deterministic=cfg.eval_deterministic,
                    num_envs=cfg.eval_envs, workers=cfg.eval_workers,
                    frame_skip=cfg.frame_skip, seed=cfg.seed,
                    label=f"{run_tag}:u{update}",
                    progress_bar=cfg.progress_bar,
                )
                row["eval"] = {
                    s_name: {
                        "win": s["success"]["rate"] if s["success"] else 0.0,
                        "death": s["death"]["rate"],
                        "dmg_in": s["per_episode_mean"]["damage_taken"],
                        "win_med_s": s["seconds_to_success"]["median"] if s["seconds_to_success"] else None,
                    }
                    for s_name, s in ev_sum.items()
                }
                mean_win = float(np.mean([v["win"] for v in row["eval"].values()]))
                if mean_win >= best_eval_score:
                    best_eval_score = mean_win
                    save_checkpoint(
                        ckpt_dir / "best.pt",
                        net=net, optimizer=optimizer, ppo_cfg=cfg, reward_cfg=r_cfg,
                        update=update, global_decisions=global_decisions, env_describe=env_desc,
                        extra={"eval": row["eval"]},
                    )

            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

            if not pbar.disable:
                pf: dict[str, str] = {
                    "dec": f"{global_decisions / 1e6:.2f}M",
                    "sps": f"{dec_per_sec / 1e3:.1f}k/s",
                    "ent": f"{row['entropy']:.2f}",
                }
                if "win_rate" in row:
                    pf["win"] = f"{100 * row['win_rate']:.0f}%"
                    pf["ret"] = f"{row['return_mean']:+.2f}"
                pbar.set_postfix(pf, refresh=False)

            # In TTY mode (tqdm active), keep the bar clean and print full lines on evals / final update.
            # In non-TTY or --no-progress mode, emit the full line every `log_every_updates`.
            should_log = (
                ("eval" in row or is_last)
                if not pbar.disable
                else (cfg.log_every_updates > 0 and (rel_u % cfg.log_every_updates == 0 or is_last or "eval" in row))
            )
            if should_log:
                win_s = f"win={100*row['win_rate']:5.1f}% die={100*row['death_rate']:4.1f}% ret={row['return_mean']:+5.2f} dmg={row['dmg_in_mean']:.2f}" if "win_rate" in row else "warming up"
                ev_s = ""
                if "eval" in row:
                    ev_s = " | EVAL " + " ".join(f"{k}:{100*v['win']:.1f}%" for k, v in row["eval"].items())
                line = (
                    f"[u{update:04d} dec={global_decisions:8,d}] {dec_per_sec:6.0f} dec/s "
                    f"(roll {roll_secs:.2f}s upd {upd_secs:.2f}s) | {win_s} | "
                    f"ent={row['entropy']:.2f} kl={row['approx_kl']:.4f} ev={explained_var:+.2f}{ev_s}"
                )
                if not pbar.disable:
                    tqdm.write(line)
                else:
                    print(line, flush=True)

        return run_dir
    finally:
        if pbar is not None:
            pbar.close()
        env.close()
