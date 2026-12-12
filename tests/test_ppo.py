"""Unit tests for Goal 0 tasks, potential-based reward shaping, GAE masking, and PPO training."""
from __future__ import annotations

import json

import numpy as np

from bota_agent import evaluate, load_suite, make_policy
from bota_agent.model import ModelConfig, load_obs_vocab
from bota_agent.ppo import PPOConfig, compute_gae, load_checkpoint_policy, train_ppo
from bota_agent.tasks import BaseCombatTask, Goal0MixTask, Goal0cMixTask, RewardConfig, SingleBugTask, make_task
from bota_harness import BotaVecEnv, Columns, REASONS, StepData

EVENT_NAMES = ("damage_taken", "damage_dealt", "kills")
PROBE_NAMES = ("enemy_hp", "health", "max_health")


def _step(
    enemy_hp: float,
    health: float = 6.0,
    max_health: float = 6.0,
    dmg_taken: float = 0.0,
    dmg_dealt: float = 0.0,
    kills: float = 0.0,
    reason: str = "",
    reset: bool = False,
) -> StepData:
    r_idx = REASONS.index(reason) if reason else 0
    term = reason in ("death", "room_clear", "boss_kill", "floor_exit", "cycle_end")
    trunc = reason in ("time_limit", "fault", "unreviewed")
    ev = Columns(np.array([[dmg_taken, dmg_dealt, kills]], np.float32), EVENT_NAMES)
    pr = Columns(np.array([[enemy_hp, health, max_health]], np.float32), PROBE_NAMES)
    return StepData(
        events=ev,
        probe=pr,
        terminated=np.array([term]),
        truncated=np.array([trunc]),
        reason=np.array([r_idx], np.uint8),
        reset=np.array([reset]),
    )


def test_potential_shaping_zero_hiding_subsidy_and_zero_farming_cycle():
    rc = RewardConfig(gamma=0.996, time_penalty=0.0)
    task = BaseCombatTask(rc)
    task.on_reset(np.array([[100.0, 6.0, 6.0]], np.float32), PROBE_NAMES)

    # 1. Hiding for 100 steps at full enemy HP -> exact 0.0 shaping every step
    for _ in range(100):
        r = task.reward(_step(enemy_hp=100.0))[0]
        assert abs(r) < 1e-7, f"hiding must not produce shaping subsidy, got {r}"

    # 2. Spawner/healing cycle: wound 100 -> 50, then heal/spawn back 50 -> 100
    r1 = float(task.reward(_step(enemy_hp=50.0, dmg_dealt=50.0))[0])
    r2 = float(task.reward(_step(enemy_hp=100.0))[0])
    disc_cycle = r1 + rc.gamma * r2
    assert abs(disc_cycle) < 1e-5, f"cycle must net to 0 discounted, got {disc_cycle}"

    # 3. Dying at 0 damage -> exact -death_penalty (-4.0), no free death shaping bonus
    r_die = float(task.reward(_step(enemy_hp=100.0, health=0.0, dmg_taken=0.0, reason="death"))[0])
    assert abs(r_die - (-rc.death_penalty)) < 1e-5


def test_reward_scale_invariant_across_10hp_and_150hp_rooms_and_outcome_ordering():
    rc = RewardConfig(gamma=0.996)

    def _run_clean_win(init_hp: float) -> float:
        t = BaseCombatTask(rc)
        t.on_reset(np.array([[init_hp, 6.0, 6.0]], np.float32), PROBE_NAMES)
        r_mid = float(t.reward(_step(enemy_hp=init_hp * 0.5, dmg_dealt=init_hp * 0.5))[0])
        r_end = float(t.reward(_step(enemy_hp=0.0, dmg_dealt=init_hp * 0.5, kills=1, reason="room_clear"))[0])
        return r_mid + r_end

    win_bug = _run_clean_win(10.0)
    win_boss = _run_clean_win(150.0)
    assert abs(win_bug - win_boss) < 1e-5, (win_bug, win_boss)

    # Messy win (4 half-hearts lost, 2/6 remaining)
    t_messy = BaseCombatTask(rc)
    t_messy.on_reset(np.array([[10.0, 6.0, 6.0]], np.float32), PROBE_NAMES)
    r_messy = float(t_messy.reward(_step(enemy_hp=0.0, health=2.0, dmg_taken=4.0, reason="room_clear"))[0])

    # Hide to 900-decision timeout
    t_hide = BaseCombatTask(rc)
    t_hide.on_reset(np.array([[10.0, 6.0, 6.0]], np.float32), PROBE_NAMES)
    r_hide = sum(float(t_hide.reward(_step(enemy_hp=10.0))[0]) for _ in range(900))

    # Death from 1 half-heart
    t_low_die = BaseCombatTask(rc)
    t_low_die.on_reset(np.array([[10.0, 1.0, 6.0]], np.float32), PROBE_NAMES)
    r_low_die = float(t_low_die.reward(_step(enemy_hp=10.0, health=0.0, dmg_taken=1.0, reason="death"))[0])

    assert win_bug > r_messy > r_hide > r_low_die
    assert r_messy - r_hide > 2.5
    assert r_hide - r_low_die > 2.5


def test_goal0_mix_task_runs_in_vec_env_without_faults():
    task = Goal0MixTask()
    env = BotaVecEnv(num_envs=8, task=task, workers=2, probe=True, max_reset_retries=32)
    try:
        obs, info = env.reset(seed=123)
        task.on_reset(info["probe"], env.probe_names)
        for _ in range(40):
            obs, rew, term, trunc, info = env.step(env.action_space.sample())
            assert np.isfinite(rew).all()
            if "_fault" in info:
                assert not info["_fault"].any(), info["fault"]
    finally:
        env.close()


def test_goal0c_mix_task_buckets_and_obs_v3_rollout():
    task = make_task("goal0c_mix")
    assert isinstance(task, Goal0cMixTask)
    rng = np.random.default_rng(42)
    seen_ranged, seen_boss_std, seen_boss_buf, seen_melee_only = 0, 0, 0, 0
    for ep in range(250):
        sc = task.scenario(rng, 0, ep)
        if sc.boss == "monolith":
            assert sc.end_on == ("boss_kill",)
            assert sc.depth == 1
            if sc.player is None:
                seen_boss_std += 1
            else:
                seen_boss_buf += 1
        else:
            ranged = {"flaky_test", "spaghetti_code"}
            if any(e in ranged for e in sc.enemies):
                seen_ranged += 1
            else:
                seen_melee_only += 1
    assert seen_melee_only > 20 and seen_ranged > 50 and seen_boss_std > 10 and seen_boss_buf > 3

    # Verify live execution in BotaVecEnv under fair obs_v3 with zero faults / unreviewed
    unrev_id = REASONS.index("unreviewed")
    fault_id = REASONS.index("fault")
    env = BotaVecEnv(num_envs=12, task=task, workers=2, probe=True, max_reset_retries=32)
    try:
        obs, info = env.reset(seed=777)
        task.on_reset(info["probe"], env.probe_names)
        assert obs["enemies"].shape[-1] == 20  # obs_v3
        for _ in range(60):
            obs, rew, term, trunc, info = env.step(env.action_space.sample())
            assert np.isfinite(rew).all()
            assert not (info["reason"] == unrev_id).any(), "unreviewed content leaked into goal0c_mix"
            assert not (info["reason"] == fault_id).any(), f"fault in goal0c_mix: {info.get('fault')}"
    finally:
        env.close()


def test_boss_monolith_initial_hp_probe_on_reset():
    task = make_task("boss_monolith")
    env = BotaVecEnv(num_envs=2, task=task, workers=1, probe=True, max_reset_retries=32)
    try:
        obs, info = env.reset(seed=99)
        task.on_reset(info["probe"], env.probe_names)
        idx_hp = list(env.probe_names).index("enemy_hp")
        idx_boss_max = list(env.probe_names).index("boss_hp_max")
        assert np.all(info["probe"][:, idx_hp] >= 359.0), info["probe"][:, idx_hp]
        assert np.all(info["probe"][:, idx_boss_max] >= 359.0), info["probe"][:, idx_boss_max]
        assert np.all(task._init_hp >= 359.0)
    finally:
        env.close()


def test_compute_gae_masks_dummy_autoreset_and_preserves_truncation_bootstrap():
    # 5 steps, 1 env:
    # t=0: real step, r=1, V=0
    # t=1: truncated step with bootstrap already folded in: r_eff = 2 + gamma * V_boot(10) = 11.0, done=True
    # t=2: dummy NEXT_STEP autoreset (valid=False, r=0, done=False)
    # t=3: new episode step 0, r=0.5, V=1.0
    # t=4: ongoing, r=0.5, V=1.0, last_value=2.0
    gamma, lam = 0.9, 0.95
    rewards = np.array([[1.0], [2.0 + gamma * 10.0], [0.0], [0.5], [0.5]], np.float32)
    values = np.array([[0.0], [1.0], [99.0], [1.0], [1.0]], np.float32)
    dones = np.array([[False], [True], [False], [False], [False]])
    valids = np.array([[True], [True], [False], [True], [True]])
    last_val = np.array([2.0], np.float32)

    adv, ret = compute_gae(rewards, values, dones, valids, last_val, gamma, lam)
    # Dummy step t=2 must have exact 0 advantage
    assert adv[2, 0] == 0.0
    # Truncation step t=1 must equal (2 + 0.9*10) - 1 = 10.0 (zero leakage from episode 2)
    assert np.isclose(adv[1, 0], 10.0, atol=1e-5)
    assert np.isclose(ret[1, 0], 11.0, atol=1e-5)
    # Step t=0 must see delta_0 + gamma*lam*adv_1 = (1 + 0.9*1 - 0) + 0.9*0.95*10 = 1.9 + 8.55 = 10.45
    assert np.isclose(adv[0, 0], 1.9 + gamma * lam * 10.0, atol=1e-5)


def test_ppo_end_to_end_smoke_and_checkpoint_eval(tmp_path):
    cfg = PPOConfig(
        task="single_bug",
        num_envs=4,
        workers=2,
        rollout_steps=16,
        seq_len=8,
        num_minibatches=2,
        update_epochs=2,
        total_decisions=128,
        out_dir=str(tmp_path),
        run_name="smoke_unit",
        save_every_updates=1,
        eval_every_updates=2,
        eval_suites=("single_bug",),
        eval_episodes=2,
        eval_final_episodes=2,
        eval_record=1,
        eval_envs=2,
        eval_workers=1,
    )
    run_dir = train_ppo(ppo_cfg=cfg, model_cfg=ModelConfig.from_vocab(load_obs_vocab("v3")))
    assert (run_dir / "config.json").is_file()
    metrics = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert len(metrics) >= 2 and "eval" in metrics[-1]
    latest = run_dir / "checkpoints" / "latest.pt"
    best = run_dir / "checkpoints" / "best.pt"
    assert latest.is_file() and best.is_file()

    # Load checkpoint through make_policy and evaluate cleanly
    pol = make_policy(f"ckpt:{best}", seed=0)
    ev = evaluate(pol, load_suite("single_bug", episodes=2), num_envs=2, workers=1)
    assert ev.summary["episodes"] == 2
    pol2 = load_checkpoint_policy(latest, deterministic=True)
    ev2 = evaluate(pol2, load_suite("single_bug", episodes=2), num_envs=2, workers=1)
    assert ev2.summary["episodes"] == 2

    # Export weights-only dump (no optimizer_state) and warm-start from YAML + `--init` via CLI
    import torch
    from bota_agent.cli import main as cli_main
    from bota_agent.config import build_train_configs

    weights_only = tmp_path / "weights_only.pt"
    raw = torch.load(latest, map_location="cpu", weights_only=False)
    raw.pop("optimizer_state", None)
    torch.save(raw, weights_only)

    yaml_path = tmp_path / "curriculum.yaml"
    yaml_path.write_text(
        "name: yaml_run\n"
        "task: goal0c_mix\n"
        "task_kwargs:\n"
        "  weights: [0.4, 0.2, 0.2, 0.15, 0.05]\n"
        "reward:\n"
        "  clear_bonus: 3.5\n"
        "ppo:\n"
        "  envs: 4\n"
        "  workers: 1\n"
        "  rollout_steps: 16\n"
        "  seq_len: 8\n"
        "  minibatches: 2\n"
        "  epochs: 2\n"
        "  total_decisions: 64\n"
        "  save_every: 1\n"
        "  eval_every: 1\n"
        "  eval_suites: [single_bug]\n"
        "  eval_episodes: 2\n"
        "  eval_final_episodes: 2\n"
        "  eval_record: 0\n",
        encoding="utf-8",
    )
    ppo_cfg, _, rew_cfg, model_explicit = build_train_configs(
        config_path=yaml_path,
        ppo_overrides={"run_name": "cli_override_name", "gamma": 0.99},
    )
    assert ppo_cfg.run_name == "cli_override_name"
    assert ppo_cfg.gamma == 0.99 and rew_cfg.gamma == 0.99
    assert rew_cfg.clear_bonus == 3.5
    assert ppo_cfg.task_kwargs == {"weights": [0.4, 0.2, 0.2, 0.15, 0.05]}
    assert not model_explicit

    # Unknown YAML keys must fail loudly
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("ppo:\n  lrr: 0.001\n", encoding="utf-8")
    try:
        build_train_configs(config_path=bad_yaml)
        raise AssertionError("expected ValueError on unknown key")
    except ValueError as err:
        assert "lrr" in str(err)

    # Full CLI invocation with `--config` + weights-only `--init` + CLI override `--name`
    rc = cli_main([
        "train",
        "--config", str(yaml_path),
        "--init", str(weights_only),
        "--name", "warm_cli",
        "--out", str(tmp_path),
    ])
    assert rc == 0
    warm_dir = tmp_path / "warm_cli"
    warm_cfg = json.loads((warm_dir / "config.json").read_text())
    assert warm_cfg["ppo"]["init_weights"] == str(weights_only)
    assert warm_cfg["ppo"]["task_kwargs"]["weights"] == [0.4, 0.2, 0.2, 0.15, 0.05]
    assert warm_cfg["reward"]["clear_bonus"] == 3.5
    warm_metrics = [json.loads(l) for l in (warm_dir / "metrics.jsonl").read_text().splitlines()]
    assert warm_metrics[0]["update"] == 1  # fresh schedule/counter on --init


def test_repo_goal0c_yaml_loads_cleanly():
    from pathlib import Path
    from bota_agent.config import build_train_configs

    cfg_file = Path(__file__).resolve().parents[1] / "configs" / "goal0c_mix.yaml"
    ppo_cfg, model_cfg, rew_cfg, model_explicit = build_train_configs(config_path=cfg_file)
    assert ppo_cfg.task == "goal0c_mix"
    assert ppo_cfg.total_decisions == 4_000_000
    assert len(ppo_cfg.eval_suites) == 6
    assert model_cfg.core == "gru"
    assert rew_cfg.gamma == ppo_cfg.gamma == 0.996
    assert model_explicit

    cfg_v2 = Path(__file__).resolve().parents[1] / "configs" / "goal0c_v2.yaml"
    ppo_v2, _, rew_v2, model_explicit_v2 = build_train_configs(config_path=cfg_v2)
    assert rew_v2.version == 2 and rew_v2.boss_hp_potential == 4.0
    assert ppo_v2.init_weights == "runs/train/goal0c_mix_v1/checkpoints/latest.pt"
    assert not model_explicit_v2

    cfg_v3 = Path(__file__).resolve().parents[1] / "configs" / "goal0c_v3.yaml"
    ppo_v3, _, rew_v3, model_explicit_v3 = build_train_configs(config_path=cfg_v3)
    assert rew_v3.version == 3 and rew_v3.boss_hp_potential == 4.0 and rew_v3.timeout_penalty == 3.0
    assert ppo_v3.task_kwargs.get("boss_scaffold_dps") is True
    assert ppo_v3.init_weights == "checkpoints/goal0c_v2_obs_v3.pt"
    assert not model_explicit_v3


def test_timeout_penalty_and_dps_scaffolding_obs_v3():
    rc = RewardConfig(version=3, gamma=0.996, hp_potential=1.0, boss_hp_potential=4.0, timeout_penalty=3.0)
    task = BaseCombatTask(rc)
    task.on_reset(np.array([[360.0, 6.0, 6.0]], np.float32), PROBE_NAMES)
    r_to = float(task.reward(_step(enemy_hp=360.0, reason="time_limit"))[0])
    assert np.isclose(r_to, -(rc.timeout_penalty + rc.time_penalty), atol=1e-5)

    # Verify Bucket 4 DPS items run cleanly under fair obs_v3 with zero unreviewed/faults
    dps_task = Goal0cMixTask(
        reward_cfg=rc,
        weights=(0.0, 0.0, 0.0, 0.0, 1.0),
        boss_scaffold_dps=True,
    )
    unrev_id = REASONS.index("unreviewed")
    fault_id = REASONS.index("fault")
    env = BotaVecEnv(num_envs=4, task=dps_task, workers=1, probe=True, max_reset_retries=32)
    try:
        obs, info = env.reset(seed=321)
        dps_task.on_reset(info["probe"], env.probe_names)
        for _ in range(15):
            obs, rew, term, trunc, info = env.step(env.action_space.sample())
            assert np.isfinite(rew).all()
            assert not (info["reason"] == unrev_id).any()
            assert not (info["reason"] == fault_id).any()
    finally:
        env.close()


def test_boss_hp_potential_latches_on_reset_and_stays_farming_proof():
    rc = RewardConfig(version=2, gamma=0.996, hp_potential=1.0, boss_hp_potential=4.0, time_penalty=0.0)
    task = BaseCombatTask(rc)
    pnames = ("enemy_hp", "health", "max_health", "boss_hp_max")

    # Env 0 = boss (360 HP), Env 1 = normal room (10 HP)
    task.on_reset(np.array([[360.0, 6.0, 6.0, 360.0], [10.0, 6.0, 6.0, 0.0]], np.float32), pnames)

    def _two(hp0, hp1, bmax0, bmax1, reason0="", reason1="", reset0=False, reset1=False):
        r0 = REASONS.index(reason0) if reason0 else 0
        r1 = REASONS.index(reason1) if reason1 else 0
        ev = Columns(np.zeros((2, 3), np.float32), EVENT_NAMES)
        pr = Columns(np.array([[hp0, 6.0, 6.0, bmax0], [hp1, 6.0, 6.0, bmax1]], np.float32), pnames)
        return StepData(
            events=ev,
            probe=pr,
            terminated=np.array([bool(reason0), bool(reason1)]),
            truncated=np.array([False, False]),
            reason=np.array([r0, r1], np.uint8),
            reset=np.array([reset0, reset1]),
        )

    # 50% damage on both: boss gets 4x the shaping of normal room
    r_half = task.reward(_two(180.0, 5.0, 360.0, 0.0))
    assert np.isclose(r_half[0], 4.0 * r_half[1], atol=1e-5)

    # Spawner cycle on boss (+7 HP microservice, then killed back to 180):
    # r_spawn + gamma * r_kill_m == (gamma^2 - 1) * phi_0 < 0 (exact Ng et al. anti-farming identity)
    r_spawn = float(task.reward(_two(187.0, 5.0, 360.0, 0.0))[0])
    r_kill_m = float(task.reward(_two(180.0, 5.0, 360.0, 0.0))[0])
    disc_cycle = r_spawn + rc.gamma * r_kill_m
    assert abs(disc_cycle - (rc.gamma ** 2 - 1.0) * 2.0) < 1e-5
    assert disc_cycle <= 0.0

    # Boss death frame: boss_hp_max drops to 0, latched scale MUST stay 4.0 (not collapse to 1.0!)
    r_fin = task.reward(_two(0.0, 0.0, 0.0, 0.0, reason0="boss_kill", reason1="room_clear"))
    assert r_fin[0] > r_fin[1] + 1.0  # boss gets the remaining ~2.0 potential vs ~0.5 for normal room

    # Autoreset swaps roles: env 0 becomes normal room (scale 1.0), env 1 becomes boss (scale 4.0)
    r_rst = task.reward(_two(10.0, 360.0, 0.0, 360.0, reset0=True, reset1=True))
    assert np.all(r_rst == 0.0)
    r_next = task.reward(_two(5.0, 180.0, 0.0, 360.0))
    assert np.isclose(r_next[1], 4.0 * r_next[0], atol=1e-5)
