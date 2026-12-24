"""Tests for the Goal 1 Two-Layer Architecture (`Intent`, `Hippocampus`, `AlgorithmicCortex`, `TwoLayerPolicy`)."""
from __future__ import annotations

import json
import math
from collections import deque

import numpy as np
import pytest
import torch

from bota_agent import evaluate, load_suite
from bota_agent.cortex import AlgorithmicCortex, CortexDecision, TwoLayerPolicy
from bota_agent.hippocampus import Hippocampus, WakeTrigger
from bota_agent.intent import (
    DOOR_TARGET_XY,
    INTENT_DIM,
    Intent,
    IntentMode,
    encode_intent_batch_np,
    encode_intent_grid_np,
    encode_intent_np,
)
from bota_agent.model import ControlNet, ModelConfig, P_X, P_Y, load_obs_vocab
from bota_harness import BotaEnv, FullRun, Player, ScenarioTask, TestRoom


def _dir_action(dx: float, dy: float) -> int:
    """Simple 8-way move index from (dx, dy) for test-only clear-room walking."""
    # bota_harness move: 0=none, 1=U, 2=D, 3=L, 4=R, 5=UL, 6=UR, 7=DL, 8=DR
    if abs(dx) < 8.0 and abs(dy) < 8.0:
        return 0
    ux = -1 if dx < -8.0 else (1 if dx > 8.0 else 0)
    uy = -1 if dy < -8.0 else (1 if dy > 8.0 else 0)
    table = {
        (0, 0): 0,
        (0, -1): 1,
        (0, 1): 2,
        (-1, 0): 3,
        (1, 0): 4,
        (-1, -1): 5,
        (1, -1): 6,
        (-1, 1): 7,
        (1, 1): 8,
    }
    return table[(ux, uy)]


def _bfs_walk_action(tiles: np.ndarray, px: float, py: float, tx: float, ty: float) -> int:
    """Tiny tile-grid BFS walker used ONLY in tests to drive Layer 2 end-to-end without a trained Layer 1."""
    sc, sr = int(np.clip(px // 64, 0, 14)), int(np.clip(py // 64, 0, 8))
    tc, tr = int(np.clip(tx // 64, 0, 14)), int(np.clip(ty // 64, 0, 8))
    if (sc, sr) == (tc, tr):
        return _dir_action(tx - px, ty - py)
    # Walkable tiles: floor(0), spikes(5), door(6) — avoid walls(1), rocks(2), blocks(3), pits(4), props(7), cacti(8)
    walkable = {0, 5, 6}
    q = deque([(sc, sr, None)])
    seen = {(sc, sr)}
    first_tile = None
    while q:
        c, r, first = q.popleft()
        if (c, r) == (tc, tr):
            first_tile = first
            break
        for dc, dr in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            nc, nr = c + dc, r + dr
            if not (0 <= nc < 15 and 0 <= nr < 9) or (nc, nr) in seen:
                continue
            if (nc, nr) != (tc, tr) and int(tiles[nr, nc]) not in walkable:
                continue
            seen.add((nc, nr))
            q.append((nc, nr, (nc, nr) if first is None else first))
    if first_tile is None:
        return _dir_action(tx - px, ty - py)
    wx, wy = (first_tile[0] + 0.5) * 64.0, (first_tile[1] + 0.5) * 64.0
    return _dir_action(wx - px, wy - py)


def test_intent_encoding_and_serialization():
    c = Intent.combat(label="fight_boss", reason="boss alive")
    vc = encode_intent_np(c, (480.0, 288.0))
    assert vc.shape == (INTENT_DIM,) and vc[0] == 1.0 and vc[1] == 0.0
    assert np.all(vc[2:] == 0.0), "COMBAT must zero all spatial target channels"
    assert encode_intent_grid_np(c).sum() == 0.0
    assert Intent.from_dict(c.to_dict()) == c

    g = Intent.exit_door("right", reason="explore")
    assert (g.target_x, g.target_y) == DOOR_TARGET_XY["right"]
    vg = encode_intent_np(g, (480.0, 288.0))
    assert vg[0] == 0.0 and vg[1] == 1.0
    expected_dx = (928.0 - 480.0) / 960.0
    assert math.isclose(vg[2], expected_dx, rel_tol=1e-5)
    assert math.isclose(vg[3], 0.0, abs_tol=1e-6)
    assert math.isclose(vg[4], expected_dx, rel_tol=1e-5)
    assert math.isclose(vg[5], 1.0, rel_tol=1e-5) and math.isclose(vg[6], 0.0, abs_tol=1e-6)
    grid = encode_intent_grid_np(g)
    assert grid.shape == (9, 15) and grid[4, 14] == 1.0 and grid.sum() == 1.0
    assert Intent.from_dict(g.to_dict()) == g

    batch = encode_intent_batch_np([c, g], np.array([[480.0, 288.0], [480.0, 288.0]], dtype=np.float32))
    assert batch.shape == (2, INTENT_DIM)
    assert np.allclose(batch[0], vc) and np.allclose(batch[1], vg)


def test_hippocampus_triggers_memory_and_history():
    """Verify EPISODE_START, DAMAGE_SPIKE, THREAT_APPEARED, ROOM_CLEARED, INTENT_COMPLETED, STALLED, and JSON snapshot."""
    hip = Hippocampus(load_obs_vocab("v5"), decisions_per_sec=15.0, damage_spike_threshold=2.0, stall_seconds=1.0)

    # 1. Hallucination reveal -> THREAT_APPEARED, then kill -> ROOM_CLEARED
    env = BotaEnv(
        ScenarioTask(TestRoom(enemies=("hallucination",), end_on=(), player=Player(god=True))),
        frame_skip=4,
    )
    try:
        obs, _ = env.reset(seed=0)
        # Ensure hallucination starts far so it's disguised first
        trig = hip.observe(obs)
        assert trig == WakeTrigger.EPISODE_START
        snap0 = hip.snapshot()
        assert snap0.current_enemies_total == 0
        assert len(snap0.current_pickups) == 1
        # JSON serialization works cleanly (for LLM Cortex v2)
        payload = json.dumps(snap0.to_json_dict())
        assert '"floor"' in payload and '"recent_history"' in payload

        # Issue a GOTO_POINT toward the disguised pickup -> walk into reveal range (<120px) -> THREAT_APPEARED
        pk = snap0.current_pickups[0]
        hip.record_plan(Intent.goto_point(pk["x"], pk["y"], label="mimic_bait", target_kind="pickup"), trig, notes="test note")
        assert hip.snapshot().notes == "test note"

        saw_threat = False
        for _ in range(80):
            px, py = float(obs["player"][P_X]), float(obs["player"][P_Y])
            mv = _bfs_walk_action(obs["tiles"], px, py, pk["x"], pk["y"])
            obs, _, _, _, _ = env.step(np.array([mv, 0, 0, 0], dtype=np.int64))
            t = hip.observe(obs)
            if t == WakeTrigger.THREAT_APPEARED:
                saw_threat = True
                assert hip.snapshot().recent_history[-1].outcome == "threat_appeared"
                hip.record_plan(Intent.combat(label="kill_mimic"), t)
                break
        assert saw_threat, "approaching disguised hallucination must trigger THREAT_APPEARED"

        # Clear the room via privileged debug call (just for testing trigger wiring) -> ROOM_CLEARED
        env.call("killAll")
        obs, _, _, _, _ = env.step(np.array([0, 0, 0, 0], dtype=np.int64))
        t_clear = hip.observe(obs)
        assert t_clear == WakeTrigger.ROOM_CLEARED
        assert hip.snapshot().rooms[hip.snapshot().current_room].cleared is True
        assert hip.snapshot().recent_history[-1].outcome == "room_cleared"
    finally:
        env.close()

    # 2. DAMAGE_SPIKE (>= 2 half-hearts taken in room) + STALLED watchdog
    hip2 = Hippocampus(load_obs_vocab("v5"), decisions_per_sec=15.0, damage_spike_threshold=2.0, stall_seconds=0.5)
    env2 = BotaEnv(ScenarioTask(TestRoom(enemies=("bug",), end_on=(), player=Player(health=6, max_health=6))), frame_skip=4)
    try:
        obs, _ = env2.reset(seed=1)
        t0 = hip2.observe(obs)
        assert t0 == WakeTrigger.EPISODE_START
        hip2.record_plan(Intent.combat(), t0)

        # Simulate taking 2 half-hearts of visible damage on a subsequent frame in obs
        obs_dmg = {k: v.copy() for k, v in obs.items()}
        obs_dmg["player"][4] = 0.0  # fresh = 0 (same room)
        obs_dmg["player"][9] = 4.0  # health 6 -> 4 (delta = 2)
        t_dmg = hip2.observe(obs_dmg)
        assert t_dmg == WakeTrigger.DAMAGE_SPIKE
        rec = hip2.snapshot().recent_history[-1]
        assert rec.outcome == "damage_spike" and rec.dmg_delta == 2.0 and rec.hp_after == 4.0

        # Issue a GOTO_POINT and stand still for 0.6s -> STALLED
        hip2.record_plan(Intent.goto_point(850.0, 288.0, label="unreachable", target_kind="pickup"), t_dmg)
        saw_stall = False
        for _ in range(15):
            if hip2.observe(obs_dmg) == WakeTrigger.STALLED:
                saw_stall = True
                break
        assert saw_stall, "standing still under GOTO_POINT must trigger STALLED"
        # AlgorithmicCortex must skip the stalled pickup instead of looping forever
        cortex = AlgorithmicCortex()
        dec = cortex.plan(hip2.snapshot(), WakeTrigger.STALLED)
        assert dec.intent.label != "unreachable"
    finally:
        env2.close()


def test_algorithmic_cortex_clears_full_floor1_fairly():
    """End-to-end Layer-2 verification: using ONLY fair obs_v5, Hippocampus + AlgorithmicCortex explores
    unmodified Floor 1, visits the Treasure Room, reaches the Boss Room, and takes the Trapdoor (`floor_exit`).
    (Uses god-mode + instant clear on COMBAT purely to isolate Layer 2's navigation & memory logic.)
    """
    seeds_cleared = 0
    for seed_i in range(4):
        env = BotaEnv(
            ScenarioTask(FullRun(seed=f"T-L2-F1-{seed_i}", depth=1, player=Player(god=True), end_on=("floor_exit",), max_play_frames=36000)),
            frame_skip=4,
        )
        hip = Hippocampus(load_obs_vocab("v5"), decisions_per_sec=15.0, stall_seconds=4.0)
        cortex = AlgorithmicCortex(seek_treasure_first=True, bomb_secret_walls=False)
        try:
            obs, _ = env.reset()
            intent = Intent.combat()
            cortex_calls = 0
            visited_treasure = False
            reached_exit = False
            for _ in range(1500):
                trig = hip.observe(obs)
                if trig is not None:
                    snap = hip.snapshot()
                    if snap.rooms[snap.current_room].icon == "treasure":
                        visited_treasure = True
                    dec = cortex.plan(snap, trig)
                    hip.record_plan(dec.intent, trig, notes=dec.notes)
                    intent = dec.intent
                    cortex_calls += 1

                if intent.mode == IntentMode.COMBAT:
                    # Isolate Layer 2 from Layer 1 combat skill in this unit test
                    env.call("killAll")
                    act = np.array([0, 0, 0, 0], dtype=np.int64)
                else:
                    px, py = float(obs["player"][P_X]), float(obs["player"][P_Y])
                    mv = _bfs_walk_action(obs["tiles"], px, py, intent.target_x, intent.target_y)
                    act = np.array([mv, 0, 0, 0], dtype=np.int64)

                obs, _, terminated, truncated, info = env.step(act)
                if terminated or truncated:
                    res = info["result"]
                    assert res.reason == "floor_exit", f"seed {seed_i} ended with {res.reason}"
                    reached_exit = True
                    break

            assert reached_exit, f"seed {seed_i} did not reach floor_exit within 1500 decisions"
            assert visited_treasure, f"seed {seed_i}: AlgorithmicCortex should visit the Treasure Room before Boss"
            assert 5 <= cortex_calls <= 120, f"unexpected Cortex call count: {cortex_calls}"
            seeds_cleared += 1
        finally:
            env.close()
    assert seeds_cleared == 4


def test_two_layer_policy_evaluates_layout_invariantly():
    """TwoLayerPolicy plugs directly into `bota_agent.evaluate()` with goal-conditioned ControlNet (`goal_dim=9`)."""
    torch.manual_seed(0)
    cfg = ModelConfig.from_vocab(load_obs_vocab("v5"), goal_dim=INTENT_DIM)
    net = ControlNet(cfg)
    suite = load_suite("full_run_floor1", episodes=2)

    p_a = TwoLayerPolicy(net, AlgorithmicCortex, device="cpu", deterministic=False, seed=7)
    p_b = TwoLayerPolicy(net, AlgorithmicCortex, device="cpu", deterministic=False, seed=7)
    # Run short horizon via single_bug to keep test fast while verifying layout invariance
    sb = load_suite("single_bug", episodes=4)
    r_a = evaluate(p_a, sb, num_envs=2, workers=1)
    r_b = evaluate(p_b, sb, num_envs=4, workers=2)
    key = lambda r: (r.seed, r.reason, r.decisions, r.play_frames, tuple(sorted(r.events.items())))
    assert [key(r) for r in r_a.results] == [key(r) for r in r_b.results]
    assert r_a.policy["architecture"] == "two_layer" and r_a.policy["goal_dim"] == INTENT_DIM

    # Confirm full_run_floor1 suite loads and starts cleanly under obs_v5
    assert suite.name == "full_run_floor1" and suite.success == ("floor_exit",)


def test_warm_start_compat_preserves_exact_step0_combat_outputs():
    """Expanding a v3 checkpoint into obs_v5 + goal_dim=9 + use_goal_grid=True must be bit-exact at step 0."""
    from bota_agent.model import load_state_dict_compat, obs_to_torch

    torch.manual_seed(0)
    old_net = ControlNet(ModelConfig.from_vocab(load_obs_vocab("v3"), goal_dim=0, use_goal_grid=False))
    old_net.eval()

    new_net = ControlNet(ModelConfig.from_vocab(load_obs_vocab("v5"), goal_dim=INTENT_DIM, use_goal_grid=True))
    expanded = load_state_dict_compat(new_net, old_net.state_dict())
    new_net.eval()
    assert len(expanded) == 3

    env = BotaEnv(ScenarioTask(TestRoom(enemies=("bug",), layout="pillars")), frame_skip=4)
    try:
        obs, _ = env.reset(seed=0)
        b_obs = {k: v[None] for k, v in obs.items()}
        t_obs = obs_to_torch(b_obs, torch.device("cpu"))
        goal = torch.tensor([[1.0] + [0.0] * (INTENT_DIM - 1)], dtype=torch.float32)
        ggrid = torch.zeros((1, 9, 15), dtype=torch.float32)
        with torch.no_grad():
            l_old, v_old, h_old = old_net.forward_step(t_obs, None)
            l_new, v_new, h_new = new_net.forward_step(t_obs, None, macro_goal=goal, goal_grid=ggrid)
        for lo, ln in zip(l_old, l_new):
            assert torch.allclose(lo, ln, atol=1e-5)
        assert torch.allclose(v_old, v_new, atol=1e-5)
        assert h_old is not None and h_new is not None and torch.allclose(h_old, h_new, atol=1e-5)
    finally:
        env.close()


def test_goal1_cerebellum_ppo_smoke(tmp_path):
    """Verify Goal1CerebellumTask + goal_dim=9 + use_goal_grid=True + warm-start runs cleanly in train_ppo."""
    from pathlib import Path
    from bota_agent.config import build_train_configs
    from bota_agent.intent import LEGACY_INTENT_DIM
    from bota_agent.ppo import PPOConfig, train_ppo
    from bota_agent.tasks import RewardConfig

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "goal1_cerebellum_v1.yaml"
    ppo_y, mod_y, rew_y, explicit = build_train_configs(config_path=cfg_path)
    assert explicit and mod_y.goal_dim == LEGACY_INTENT_DIM and mod_y.use_goal_grid is True
    assert ppo_y.task == "goal1_cerebellum" and rew_y.timeout_penalty == 3.0

    ckpt_path = Path(__file__).resolve().parents[1] / "checkpoints" / "goal0c_v4_obs_v3.pt"
    ppo_cfg = PPOConfig(
        task="goal1_cerebellum",
        num_envs=8,
        workers=2,
        total_decisions=256,
        rollout_steps=32,
        seq_len=16,
        update_epochs=1,
        num_minibatches=2,
        out_dir=str(tmp_path),
        run_name="g1_smoke",
        init_weights=str(ckpt_path) if ckpt_path.is_file() else None,
        save_every_updates=1,
        eval_every_updates=0,
        eval_suites=(),
        progress_bar=False,
    )
    run_dir = train_ppo(ppo_cfg=ppo_cfg, model_cfg=mod_y, reward_cfg=RewardConfig(version=3, gamma=0.996, boss_hp_potential=4.0, timeout_penalty=3.0))
    assert (run_dir / "checkpoints" / "latest.pt").is_file()
    assert (run_dir / "metrics.jsonl").is_file()


def test_reward_v5_hitless_denied_and_standoff():
    """Reward v5 awards hitless_bonus only on 0-damage clears, penalizes denied, and shapes COMBAT standoff."""
    from bota_agent.tasks import BaseCombatTask, Goal1CerebellumTask, RewardConfig
    from bota_harness.protocol import REASONS
    from bota_harness.task import Columns, StepData

    rc = RewardConfig(
        version=5,
        gamma=0.996,
        hp_potential=1.0,
        clear_bonus=3.0,
        clean_hp_bonus=2.4,
        hitless_bonus=1.2,
        damage_taken_penalty=1.1,
        denied_penalty=0.05,
        time_penalty=0.0,
    )
    task = BaseCombatTask(reward_cfg=rc)
    ev_names = ("damage_taken", "damage_dealt", "kills", "denied")
    pr_names = ("enemy_hp", "health", "max_health", "boss_hp_max")

    # 2 envs: env 0 stays hitless, env 1 takes 1 damage + 2 denied events before clearing
    task.on_reset(np.array([[10.0, 6.0, 6.0, 0.0], [10.0, 6.0, 6.0, 0.0]]), pr_names)

    # Step 1: env 1 takes 1 dmg & 2 denied; neither wins
    ev1 = Columns(np.array([[0.0, 5.0, 0.0, 0.0], [1.0, 5.0, 0.0, 2.0]]), ev_names)
    pr1 = Columns(np.array([[5.0, 6.0, 6.0, 0.0], [5.0, 5.0, 6.0, 0.0]]), pr_names)
    r1 = task.reward(StepData(ev1, pr1, np.zeros(2, bool), np.zeros(2, bool), np.zeros(2, np.uint8), np.zeros(2, bool)))
    # Env 1 loses 1.1 (dmg) + 0.10 (2 * denied) relative to env 0
    assert np.isclose(r1[0] - r1[1], 1.20, atol=1e-4)

    # Step 2: both clear the room; env 0 gets hitless_bonus (1.2) + full clean_hp (2.4), env 1 gets 0 hitless + 5/6 clean_hp (2.0)
    ev2 = Columns(np.array([[0.0, 5.0, 1.0, 0.0], [0.0, 5.0, 1.0, 0.0]]), ev_names)
    pr2 = Columns(np.array([[0.0, 6.0, 6.0, 0.0], [0.0, 5.0, 6.0, 0.0]]), pr_names)
    rc_idx = REASONS.index("room_clear")
    r2 = task.reward(
        StepData(ev2, pr2, np.ones(2, bool), np.zeros(2, bool), np.array([rc_idx, rc_idx], np.uint8), np.zeros(2, bool))
    )
    assert np.isclose(r2[0] - r2[1], 1.2 + (2.4 - 2.0), atol=1e-4)

    # Verify COMBAT standoff penalty in Goal1CerebellumTask (applied in COMBAT, 0 when far or invulnerable or GOTO_POINT)
    gtask = Goal1CerebellumTask(reward_cfg=rc, danger_close_px=88.0, danger_close_penalty=0.02)
    gtask._ensure_nav_buffers(3)
    gtask._intents = [Intent.combat(), Intent.combat(), Intent.goto_point(480.0, 288.0)]
    obs = {
        "player": np.zeros((3, 29), dtype=np.float32),
        "hud": np.zeros((3, 11), dtype=np.float32),
        "enemies": np.zeros((3, 32, 20), dtype=np.float32),
        "tiles": np.zeros((3, 9, 15), dtype=np.int32),
        "doors": np.zeros((3, 4, 5), dtype=np.float32),
    }
    obs["player"][:, 0] = 300.0
    obs["player"][:, 1] = 200.0
    obs["hud"][:, 7] = 1.0
    # Env 0: enemy at dist=52 px, r=16 -> thresh=104, prox=0.5 -> penalty=0.01
    obs["enemies"][0, 0, 0] = 1.0
    obs["enemies"][0, 0, 1] = 352.0
    obs["enemies"][0, 0, 2] = 200.0
    obs["enemies"][0, 0, 6] = 16.0
    # Env 1: enemy far away (200 px) -> penalty=0
    obs["enemies"][1, 0, 0] = 1.0
    obs["enemies"][1, 0, 1] = 500.0
    obs["enemies"][1, 0, 2] = 200.0
    obs["enemies"][1, 0, 6] = 16.0
    # Env 2: GOTO_POINT (not COMBAT), same close enemy -> no standoff penalty (only nav shaping)
    obs["enemies"][2, 0] = obs["enemies"][0, 0]
    out = gtask.step_goal_reward(
        obs, obs, np.zeros(3, np.float32), np.zeros(3, bool), np.zeros(3, bool), {"reset": np.zeros(3, bool)}
    )
    assert np.isclose(out[0], -0.01, atol=1e-5)
    assert np.isclose(out[1], 0.0, atol=1e-5)

    # Verify boss_engage_penalty fires ONLY when boss_bar==1 and boss body is beyond player.range + boss.r - 24
    btask = Goal1CerebellumTask(reward_cfg=rc, boss_engage_penalty=0.025)
    btask._ensure_nav_buffers(2)
    btask._intents = [Intent.combat(), Intent.combat()]
    bobs = {
        "player": np.zeros((2, 29), dtype=np.float32),
        "hud": np.zeros((2, 11), dtype=np.float32),
        "enemies": np.zeros((2, 32, 20), dtype=np.float32),
        "tiles": np.zeros((2, 9, 15), dtype=np.int32),
        "doors": np.zeros((2, 4, 5), dtype=np.float32),
    }
    bobs["player"][:, 0] = 200.0; bobs["player"][:, 1] = 288.0
    bobs["player"][:, 15] = 1.0; bobs["player"][:, 19] = 320.0  # stats_visible=1, range=320
    bobs["hud"][:, 3] = 1.0; bobs["hud"][:, 7] = 1.0  # boss_bar=1, enemies_total=1
    octo_id = float(load_obs_vocab("v7")["sprites"].index("boss_octopus_merge") + 1)
    # Env 0: boss hub at d=424 (r=38 -> eff_range=334 -> excess=90 -> penalty=0.025*0.5=0.0125)
    bobs["enemies"][0, 0, 0] = octo_id; bobs["enemies"][0, 0, 1] = 624.0; bobs["enemies"][0, 0, 2] = 288.0; bobs["enemies"][0, 0, 6] = 38.0
    # Env 1: boss hub at d=280 (inside eff_range=334 -> penalty=0.0)
    bobs["enemies"][1, 0, 0] = octo_id; bobs["enemies"][1, 0, 1] = 480.0; bobs["enemies"][1, 0, 2] = 288.0; bobs["enemies"][1, 0, 6] = 38.0
    bout = btask.step_goal_reward(
        bobs, bobs, np.zeros(2, np.float32), np.zeros(2, bool), np.zeros(2, bool), {"reset": np.zeros(2, bool)}
    )
    assert np.isclose(bout[0], -0.0125, atol=1e-5)
    assert np.isclose(bout[1], 0.0, atol=1e-5)


def test_cerebellum_v4_config_and_active_items():
    """Verify goal1_cerebellum_v4.yaml loads cleanly and equips active items in live BotaEnv."""
    from pathlib import Path
    from bota_agent.config import build_train_configs
    from bota_agent.tasks import ACTIVE_ITEMS, Goal1CerebellumTask, make_task

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "goal1_cerebellum_v4.yaml"
    ppo_y, mod_y, rew_y, explicit = build_train_configs(config_path=cfg_path)
    assert explicit and rew_y.version == 5 and rew_y.hitless_bonus == 1.2 and rew_y.denied_penalty == 0.015
    assert ppo_y.task_kwargs["active_item_prob"] == 0.30 and ppo_y.task_kwargs["danger_close_px"] == 88.0

    task = make_task(ppo_y.task, reward_cfg=rew_y, **ppo_y.task_kwargs)
    assert isinstance(task, Goal1CerebellumTask)

    # Confirm all 5 active items appear in sampled scenarios and step cleanly in live BotaEnv
    rng = np.random.default_rng(0)
    seen_actives: set[str] = set()
    for ep in range(80):
        sc = task.scenario(rng, ep % 4, ep)
        if isinstance(sc, TestRoom) and isinstance(sc.player, Player):
            for it in sc.player.items:
                if it in ACTIVE_ITEMS:
                    seen_actives.add(it)
    assert seen_actives == set(ACTIVE_ITEMS), f"expected all 5 active items, got {seen_actives}"

    # Verify live BotaEnv starts and observes active_item > 0 when equipped
    env = BotaEnv(ScenarioTask(TestRoom(enemies=("bug",), player=Player(items=("stop_generating", "cold_brew")))), frame_skip=4)
    try:
        obs, _ = env.reset(seed=0)
        assert float(obs["player"][23]) > 0.5, "expected active_item index > 0 in obs_v5 player[23]"
        obs2, _, _, _, _ = env.step(np.array([0, 0, 0, 1], dtype=np.int64))
        assert obs2["player"].shape == (29,)
    finally:
        env.close()


def test_geodesic_goal_grid_routes_around_walls_and_pits():
    """Fair geodesic goal_grid encodes monotonic exp(-d/8) paths around rocks/pits and respects flight."""
    from bota_agent.intent import GRID_COLS, GRID_ROWS, encode_geodesic_grid_np

    tiles = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.int32)
    tiles[0, :] = 1; tiles[-1, :] = 1; tiles[:, 0] = 1; tiles[:, -1] = 1
    tiles[4, 14] = 6  # right door
    # Vertical rock wall at col 7 rows 2..6 (leaving rows 1 & 7 open) and a pit at col 5 row 4
    tiles[2:7, 7] = 2
    tiles[4, 5] = 4

    # COMBAT -> exact zeros
    g_comb = encode_geodesic_grid_np(Intent.combat(), tiles)
    assert np.all(g_comb == 0.0)

    # GOTO_POINT right door -> target is 1.0, rock/pit are 0.0, corridor around wall (row 1) > blocked dead-end
    it = Intent.exit_door("right")
    g_walk = encode_geodesic_grid_np(it, tiles, floating=False)
    assert np.isclose(g_walk[4, 14], 1.0)
    assert g_walk[4, 7] == 0.0  # rock impassable
    assert g_walk[4, 5] == 0.0  # pit impassable while walking
    # Standing just left of the rock wall at (6, 4), moving UP toward row 1 gap must be higher potential than staying at (6, 4)
    assert g_walk[3, 6] > g_walk[4, 6] > 0.0
    assert g_walk[1, 7] > g_walk[2, 6]

    # With floating=True, pit at (5, 4) becomes passable (> 0)
    g_fly = encode_geodesic_grid_np(it, tiles, floating=True)
    assert g_fly[4, 5] > 0.0
    assert g_fly[4, 7] == 0.0  # rocks still impassable when floating


def test_hippocampus_warp_pipe_relocalization_and_doorway_oscillation():
    """Hippocampus relocalizes Warp Pipe teleports via fair 7x5 minimap and breaks A<->B doorway loops."""
    vocab = load_obs_vocab("v5")
    hip = Hippocampus(vocab, decisions_per_sec=15.0)

    def _obs(px, py, *, fresh=0.0, doors_present=("up", "left"), mm_cells=()):
        o = {
            "player": np.zeros(29, dtype=np.float32),
            "hud": np.zeros(11, dtype=np.float32),
            "doors": np.zeros((4, 5), dtype=np.float32),
            "pickups": np.zeros((16, 11), dtype=np.float32),
            "pickup_mask": np.zeros(16, dtype=bool),
            "enemies": np.zeros((32, 20), dtype=np.float32),
            "enemy_mask": np.zeros(32, dtype=bool),
            "tiles": np.zeros((9, 15), dtype=np.int32),
            "minimap": np.zeros((5, 7, 8), dtype=np.float32),
            "items": np.zeros(64, dtype=np.int32),
            "item_mask": np.zeros(64, dtype=bool),
        }
        o["player"][0] = px; o["player"][1] = py; o["player"][4] = fresh
        o["player"][8] = 1.0; o["player"][9] = 6.0; o["player"][10] = 6.0
        o["hud"][0] = 1.0; o["hud"][2] = 1.0  # depth=1, minimap_visible=1
        d_order = ("up", "right", "down", "left")
        for idx, d in enumerate(d_order):
            if d in doors_present:
                o["doors"][idx, 0] = 1.0; o["doors"][idx, 1] = 1.0
        for dr, dc, st_id, links in mm_cells:
            r, c = 2 + dr, 3 + dc
            o["minimap"][r, c, 0] = st_id
            for l_d in links:
                o["minimap"][r, c, 2 + d_order.index(l_d)] = 1.0
        return o

    # 1. Start at (0,0) with up+left doors -> go left to (-1,0) with right+down+left -> back to (0,0) -> up to (0,-1) with right+down
    hip.observe(_obs(480, 288, fresh=1.0, doors_present=("up", "left"),
                     mm_cells=[(0, 0, 3, ("up", "left")), (-1, 0, 1, ("down",)), (0, -1, 1, ("right",))]))
    hip.observe(_obs(60, 288, doors_present=("up", "left")))
    hip.observe(_obs(880, 288, fresh=1.0, doors_present=("right", "down", "left"),
                     mm_cells=[(0, 0, 3, ("right", "down", "left")), (0, 1, 2, ("up", "left"))]))
    assert hip.current_room == (-1, 0)
    hip.observe(_obs(880, 288, doors_present=("right", "down", "left")))
    hip.observe(_obs(80, 288, fresh=1.0, doors_present=("up", "left"),
                     mm_cells=[(0, 0, 3, ("up", "left")), (0, -1, 2, ("right", "down", "left"))]))
    assert hip.current_room == (0, 0)
    hip.observe(_obs(480, 50, doors_present=("up", "left")))
    hip.observe(_obs(480, 490, fresh=1.0, doors_present=("right", "down"),
                     mm_cells=[(0, 0, 3, ("right", "down")), (1, 0, 2, ("up", "left")), (1, -1, 2, ("right", "down", "left"))]))
    assert hip.current_room == (0, -1)

    # 2. Simulate Warp Pipe jump from (832, 475) in (0,-1) -> (480, 416) fresh=1 in (-1,0)!
    # Previously dx = -352 tricked Hippocampus into stepping (+1, 0) -> (1, -1). Now minimap relocalizes to (-1, 0)!
    hip.observe(_obs(832, 475, doors_present=("right", "down")))
    trig = hip.observe(_obs(480, 416, fresh=1.0, doors_present=("right", "down", "left"),
                            mm_cells=[(0, 0, 3, ("right", "down", "left")), (0, 1, 2, ("up", "left")), (-1, 1, 2, ("right", "down"))]))
    assert trig == WakeTrigger.ROOM_ENTERED
    assert hip.current_room == (-1, 0), f"Warp Pipe should relocalize to (-1, 0), got {hip.current_room}"

    # 3. Verify A <-> B doorway oscillation fires STALLED after 3 round-trips without progress
    hip2 = Hippocampus(vocab, decisions_per_sec=15.0)
    hip2.observe(_obs(480, 288, fresh=1.0, doors_present=("right",)))
    saw_osc_stall = False
    for _ in range(4):
        hip2.observe(_obs(890, 288, doors_present=("right",)))
        t_ab = hip2.observe(_obs(70, 288, fresh=1.0, doors_present=("left", "up")))
        if t_ab == WakeTrigger.STALLED:
            saw_osc_stall = True
            break
        hip2.observe(_obs(70, 288, doors_present=("left", "up")))
        t_ba = hip2.observe(_obs(890, 288, fresh=1.0, doors_present=("right",)))
        if t_ba == WakeTrigger.STALLED:
            saw_osc_stall = True
            break
    assert saw_osc_stall, "A<->B doorway oscillation must trigger WakeTrigger.STALLED"


def test_late_clock_low_hp_cleared_nav_invariance_and_v5_config():
    """Regression test: with room_clock=True & reset_hidden_on_room=True, Cerebellum logits after room entry
    are invariant to raw run clock (5s vs 450s) and long prior hidden state, and v5 YAML loads cleanly.
    """
    from pathlib import Path
    from bota_agent.config import build_train_configs
    from bota_agent.tasks import Goal1CerebellumTask, make_task

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "goal1_cerebellum_v5.yaml"
    ppo_y, mod_y, rew_y, explicit = build_train_configs(config_path=cfg_path)
    assert explicit and mod_y.goal_grid_mode == "geodesic" and mod_y.room_clock is True and mod_y.reset_hidden_on_room is True
    assert ppo_y.task_kwargs["nav_randomize_state"] is True

    # Verify Bucket-4 randomizes HP & resources (no full-HP bucket shortcut)
    task = make_task(ppo_y.task, reward_cfg=rew_y, **ppo_y.task_kwargs)
    assert isinstance(task, Goal1CerebellumTask)
    rng = np.random.default_rng(7)
    nav_hps: set[int] = set()
    for ep in range(120):
        sc = task.scenario(rng, 0, ep)
        if isinstance(sc, TestRoom) and not sc.enemies and not sc.boss and isinstance(sc.player, Player) and sc.player.health is not None:
            nav_hps.add(int(sc.player.health))
    assert len(nav_hps) >= 4 and min(nav_hps) <= 2, f"expected randomized low HP in Bucket 4, got {nav_hps}"

    # Verify TwoLayerPolicy produces identical deterministic action at clock=5s vs clock=450s on room entry
    torch.manual_seed(0)
    net = ControlNet(mod_y)
    pol_early = TwoLayerPolicy(net, AlgorithmicCortex, device="cpu", deterministic=True, seed=0)
    pol_late = TwoLayerPolicy(net, AlgorithmicCortex, device="cpu", deterministic=True, seed=0)

    env = BotaEnv(ScenarioTask(TestRoom(enemies=(), layout="four_rocks", door="right", player=Player(health=2, max_health=6), end_on=())), frame_skip=4)
    try:
        obs0, _ = env.reset(seed=0)
        b_early = {k: v[None].copy() for k, v in obs0.items()}
        b_late = {k: v[None].copy() for k, v in obs0.items()}
        b_early["hud"][0, 1] = 5.0
        b_late["hud"][0, 1] = 450.0

        st_e = pol_early.initial_state(1); pol_early.reset(st_e, np.ones(1, bool), ["early"])
        st_l = pol_late.initial_state(1); pol_late.reset(st_l, np.ones(1, bool), ["late"])

        act_e, st_e = pol_early.act(b_early, st_e)
        act_l, st_l = pol_late.act(b_late, st_l)
        assert np.array_equal(act_e, act_l), f"expected clock-invariant action, got early={act_e} late={act_l}"
        assert st_l.room_entry_clock[0] == 450.0

        # Simulate a room transition after corrupting hidden state -> reset_hidden_on_room clears h & matches fresh h=0
        assert st_e.hidden is not None and st_l.hidden is not None
        st_e.hidden.zero_()
        st_l.hidden.fill_(3.5)
        b_e2 = {k: v.copy() for k, v in b_early.items()}; b_e2["hud"][0, 1] = 20.0; b_e2["player"][0, 4] = 1.0
        b_l2 = {k: v.copy() for k, v in b_late.items()}; b_l2["hud"][0, 1] = 510.0; b_l2["player"][0, 4] = 1.0
        act_e2, st_e = pol_early.act(b_e2, st_e)
        act_l2, st_l = pol_late.act(b_l2, st_l)
        assert np.array_equal(act_e2, act_l2), f"expected identical post-room-entry action, got {act_e2} vs {act_l2}"
        assert st_l.room_entry_clock[0] == 510.0
    finally:
        env.close()


def test_bomb_point_encoding_warm_start_and_hippocampus_lifecycle():
    """Verify BOMB_POINT encoding (9-d legacy vs 10-d), zero-init warm-start from 9-d, and Hippocampus lifecycle."""
    from bota_agent.intent import LEGACY_INTENT_DIM, encode_geodesic_grid_np, encode_intent_np
    from bota_agent.model import load_state_dict_compat, obs_to_torch

    # 1. Backwards-compatible encoding: column 9 is is_bomb; columns 2:9 match GOTO_POINT geometry
    b_it = Intent.bomb_secret_wall("up", reason="open secret")
    g_it = Intent.goto_point(b_it.target_x, b_it.target_y)
    vb = encode_intent_np(b_it, (480.0, 288.0), goal_dim=INTENT_DIM)
    vg = encode_intent_np(g_it, (480.0, 288.0), goal_dim=INTENT_DIM)
    assert vb.shape == (10,) and vb[0] == 0.0 and vb[1] == 1.0 and vb[9] == 1.0
    assert vg[0] == 0.0 and vg[1] == 1.0 and vg[9] == 0.0
    assert np.allclose(vb[2:9], vg[2:9])
    # Legacy 9-d checkpoint fallback still encodes without error
    vb_leg = encode_intent_np(b_it, (480.0, 288.0), goal_dim=LEGACY_INTENT_DIM)
    assert vb_leg.shape == (9,) and vb_leg[1] == 1.0 and np.allclose(vb_leg[2:9], vg[2:9])

    # Geodesic grid works seamlessly on outer wall secret-wall target (7, 0)
    tiles = np.zeros((9, 15), dtype=np.uint8)
    tiles[0, :] = 1; tiles[8, :] = 1; tiles[:, 0] = 1; tiles[:, 14] = 1
    gg = encode_geodesic_grid_np(b_it, tiles)
    assert gg[0, 7] == pytest.approx(1.0)
    assert gg[1, 7] == pytest.approx(np.exp(-1.0 / 8.0), rel=1e-4)
    assert gg[1, 7] > gg[2, 7] > gg[4, 7] > 0.0

    # 2. Zero-init warm-start 9-d -> 10-d preserves bit-exact step-0 GOTO_POINT & COMBAT outputs
    torch.manual_seed(0)
    net9 = ControlNet(ModelConfig.from_vocab(load_obs_vocab("v5"), goal_dim=LEGACY_INTENT_DIM, use_goal_grid=True, goal_grid_mode="geodesic"))
    net9.eval()
    net10 = ControlNet(ModelConfig.from_vocab(load_obs_vocab("v5"), goal_dim=INTENT_DIM, use_goal_grid=True, goal_grid_mode="geodesic"))
    expanded = load_state_dict_compat(net10, net9.state_dict())
    net10.eval()
    assert any("self_enc.net.0.weight" in e for e in expanded)

    env = BotaEnv(ScenarioTask(TestRoom(enemies=(), layout="four_rocks", door="right", end_on=())), frame_skip=4)
    try:
        obs, _ = env.reset(seed=0)
        b_obs = {k: v[None] for k, v in obs.items()}
        t_obs = obs_to_torch(b_obs, torch.device("cpu"))
        px, py = float(obs["player"][P_X]), float(obs["player"][P_Y])
        g9 = torch.from_numpy(encode_intent_np(g_it, (px, py), goal_dim=9)[None])
        g10 = torch.from_numpy(encode_intent_np(g_it, (px, py), goal_dim=10)[None])
        gg_t = torch.from_numpy(encode_geodesic_grid_np(g_it, obs["tiles"])[None])
        with torch.no_grad():
            l9, v9, _ = net9.forward_step(t_obs, None, macro_goal=g9, goal_grid=gg_t)
            l10, v10, _ = net10.forward_step(t_obs, None, macro_goal=g10, goal_grid=gg_t)
        for a, b in zip(l9, l10):
            assert torch.allclose(a, b, atol=1e-5)
        assert torch.allclose(v9, v10, atol=1e-5)
    finally:
        env.close()

    # 3. Hippocampus + AlgorithmicCortex cracked-wall detection, live-bomb non-stall, and completion
    vocab = load_obs_vocab("v5")
    bomb_id = vocab["sprites"].index("bomb") + 1
    hip = Hippocampus(vocab, decisions_per_sec=15.0, stall_seconds=1.0)
    cortex = AlgorithmicCortex(bomb_secret_walls=True)

    def _mk_obs(px: float, py: float, *, crack_up: bool = True, present_up: bool = False, pushes: int = 2, bomb_live: bool = False):
        o = {
            "player": np.zeros(29, dtype=np.float32),
            "hud": np.zeros(11, dtype=np.float32),
            "doors": np.zeros((4, 5), dtype=np.uint8),
            "pickups": np.zeros((16, 11), dtype=np.float32),
            "pickup_mask": np.zeros(16, dtype=np.uint8),
            "enemies": np.zeros((32, 20), dtype=np.float32),
            "enemy_mask": np.zeros(32, dtype=np.uint8),
            "shots": np.zeros((96, 8), dtype=np.float32),
            "shot_mask": np.zeros(96, dtype=np.uint8),
            "tiles": tiles.copy(),
            "minimap": np.zeros((5, 7, 8), dtype=np.uint8),
        }
        o["player"][0] = px; o["player"][1] = py; o["player"][8] = 1.0
        o["player"][9] = 6.0; o["player"][10] = 6.0; o["player"][13] = float(pushes)
        o["hud"][0] = 1.0; o["hud"][2] = 1.0
        o["doors"][1, 0] = 1; o["doors"][1, 1] = 1  # open right door
        if present_up:
            o["doors"][0, 0] = 1; o["doors"][0, 1] = 6  # secret door blown open!
        elif crack_up:
            o["doors"][0, 4] = 1  # visible crack on up wall
        if bomb_live:
            o["shots"][0, 0] = float(bomb_id); o["shots"][0, 1] = 480.0; o["shots"][0, 2] = 96.0
            o["shot_mask"][0] = 1
        return o

    t0 = hip.observe(_mk_obs(480.0, 288.0, crack_up=True, pushes=2))
    assert t0 == WakeTrigger.EPISODE_START
    snap0 = hip.snapshot()
    assert "S" in snap0.room_ascii
    dec0 = cortex.plan(snap0, t0)
    assert dec0.intent.mode == IntentMode.BOMB_POINT and dec0.intent.door_dir == "up"
    hip.record_plan(dec0.intent, t0)

    # Retreating while bomb is ticking must NOT trigger STALLED (even past stall_seconds=1.0 = 15 dec)
    for step_k in range(20):
        t_tick = hip.observe(_mk_obs(480.0, 350.0 + step_k, crack_up=True, pushes=1, bomb_live=True))
        assert t_tick is None, f"live bomb retreat should not fire trigger, got {t_tick}"

    # Once bomb explodes and secret door opens -> INTENT_COMPLETED -> Cortex enters the secret room!
    t_open = hip.observe(_mk_obs(480.0, 360.0, crack_up=False, present_up=True, pushes=1, bomb_live=False))
    assert t_open == WakeTrigger.INTENT_COMPLETED
    dec1 = cortex.plan(hip.snapshot(), t_open)
    assert dec1.intent.mode == IntentMode.GOTO_POINT and dec1.intent.door_dir == "up"


def test_bomb_point_training_bucket_and_ppo_smoke(tmp_path):
    """Verify Bucket 6 (BOMB_POINT) config loads, rewards good placement + clean detonation, and trains in PPO."""
    from pathlib import Path
    from bota_agent.config import build_train_configs
    from bota_agent.ppo import PPOConfig, train_ppo
    from bota_agent.tasks import Goal1CerebellumTask, make_task

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "goal1_bomb_point_v1.yaml"
    ppo_y, mod_y, rew_y, explicit = build_train_configs(config_path=cfg_path)
    assert explicit and mod_y.goal_dim == INTENT_DIM == 10 and mod_y.goal_grid_mode == "geodesic"
    assert len(ppo_y.task_kwargs["weights"]) == 7

    task = make_task(ppo_y.task, reward_cfg=rew_y, **ppo_y.task_kwargs)
    assert isinstance(task, Goal1CerebellumTask)

    ckpt_path = Path(__file__).resolve().parents[1] / "checkpoints" / "goal1_v4_obs_v5.pt"
    ppo_cfg = PPOConfig(
        task="goal1_cerebellum",
        task_kwargs=dict(ppo_y.task_kwargs),
        num_envs=8,
        workers=2,
        total_decisions=256,
        rollout_steps=32,
        seq_len=16,
        update_epochs=1,
        num_minibatches=2,
        out_dir=str(tmp_path),
        run_name="bomb_smoke",
        init_weights=str(ckpt_path) if ckpt_path.is_file() else None,
        save_every_updates=1,
        eval_every_updates=0,
        eval_suites=(),
        progress_bar=False,
    )
    run_dir = train_ppo(ppo_cfg, mod_y, rew_y)
    assert (run_dir / "checkpoints" / "latest.pt").is_file()


def test_obs_v6_warm_start_pipe_avoidance_and_terms_handling():
    """Verify obs_v5->obs_v6 warm-start exactness, geodesic Warp-Pipe avoidance, and Terms pedestal skipping."""
    from bota_agent.intent import GRID_COLS, GRID_ROWS, encode_geodesic_grid_np, encode_intent_np
    from bota_agent.model import load_state_dict_compat, obs_to_torch

    # 1. Geodesic Warp-Pipe avoidance raises cost on live pipe tiles so paths route around them
    tiles = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.int32)
    tiles[0, :] = 1; tiles[-1, :] = 1; tiles[:, 0] = 1; tiles[:, -1] = 1
    tiles[4, 14] = 6  # right door
    it = Intent.exit_door("right")
    g_plain = encode_geodesic_grid_np(it, tiles)
    g_avoid = encode_geodesic_grid_np(it, tiles, avoid_tiles={(10, 4)})
    # Pipe tile (10, 4) becomes much less attractive than stepping around via (10, 3) or (10, 5)
    assert g_avoid[4, 10] < g_plain[4, 10]
    assert g_avoid[3, 10] > g_avoid[4, 10] and g_avoid[5, 10] > g_avoid[4, 10]

    # 2. obs_v5 (num_sprites=37) -> obs_v6 (num_sprites=47) zero-init warm-start preserves bit-exact step-0 outputs
    torch.manual_seed(0)
    net5 = ControlNet(ModelConfig.from_vocab(load_obs_vocab("v5"), goal_dim=INTENT_DIM, use_goal_grid=True, goal_grid_mode="geodesic"))
    net5.eval()
    net6 = ControlNet(ModelConfig.from_vocab(load_obs_vocab("v6"), goal_dim=INTENT_DIM, use_goal_grid=True, goal_grid_mode="geodesic"))
    expanded = load_state_dict_compat(net6, net5.state_dict())
    net6.eval()
    assert any("entity_enc.sprite_emb.weight" in e for e in expanded)

    env = BotaEnv(ScenarioTask(TestRoom(enemies=("bug",), layout="pillars")), frame_skip=4)
    try:
        obs, _ = env.reset(seed=0)
        b_obs = {k: v[None] for k, v in obs.items()}
        t_obs = obs_to_torch(b_obs, torch.device("cpu"))
        goal = torch.from_numpy(encode_intent_np(Intent.combat(), (480.0, 288.0), goal_dim=INTENT_DIM)[None])
        ggrid = torch.zeros((1, GRID_ROWS, GRID_COLS), dtype=torch.float32)
        with torch.no_grad():
            l5, v5, _ = net5.forward_step(t_obs, None, macro_goal=goal, goal_grid=ggrid)
            l6, v6, _ = net6.forward_step(t_obs, None, macro_goal=goal, goal_grid=ggrid)
        for a, b in zip(l5, l6):
            assert torch.allclose(a, b, atol=1e-5)
        assert torch.allclose(v5, v6, atol=1e-5)
    finally:
        env.close()

    # 3. Hippocampus parses Terms columns & AlgorithmicCortex skips Terms pedestals cleanly
    vocab6 = load_obs_vocab("v6")
    ped_id = vocab6["sprites"].index("pedestal") + 1
    hip = Hippocampus(vocab6, decisions_per_sec=15.0)
    o = {
        "player": np.zeros(29, dtype=np.float32),
        "hud": np.zeros(11, dtype=np.float32),
        "doors": np.zeros((4, 5), dtype=np.uint8),
        "pickups": np.zeros((16, 14), dtype=np.float32),
        "pickup_mask": np.zeros(16, dtype=np.uint8),
        "enemies": np.zeros((32, 20), dtype=np.float32),
        "enemy_mask": np.zeros(32, dtype=np.uint8),
        "shots": np.zeros((96, 8), dtype=np.float32),
        "shot_mask": np.zeros(96, dtype=np.uint8),
        "tiles": tiles.copy(),
        "minimap": np.zeros((5, 7, 8), dtype=np.uint8),
    }
    o["player"][0] = 480.0; o["player"][1] = 288.0; o["player"][8] = 1.0
    o["player"][9] = 6.0; o["player"][10] = 6.0; o["hud"][0] = 2.0; o["hud"][2] = 1.0
    o["doors"][1, 0] = 1; o["doors"][1, 1] = 1  # right door
    o["pickups"][0, 0] = float(ped_id)
    o["pickups"][0, 1] = 480.0; o["pickups"][0, 2] = 224.0
    o["pickups"][0, 9] = 1.0; o["pickups"][0, 10] = 1.0  # passive item #1
    o["pickups"][0, 11] = 1.0  # terms_marked
    o["pickups"][0, 12] = 1.0  # terms_clause #1 (visible only while TermsNotice.fade > 0)
    o["pickups"][0, 13] = 0.25  # terms_read
    o["pickup_mask"][0] = 1

    t0 = hip.observe(o)
    snap = hip.snapshot()
    assert snap.current_pickups[0]["terms"] is True
    assert snap.current_pickups[0]["terms_clause"] == vocab6["terms_clauses"][0]
    dec = AlgorithmicCortex().plan(snap, t0)
    assert dec.intent.target_kind == "door" and dec.intent.door_dir == "right"

    # 4. AlgorithmicCortex unstick recovery: if stalling on the ONLY BFS door, nudge toward room center then retry
    o_st = {k: v.copy() for k, v in o.items()}
    o_st["pickups"][:] = 0.0; o_st["pickup_mask"][:] = 0
    o_st["player"][0] = 100.0; o_st["player"][1] = 288.0  # wedged near left wall
    o_st["doors"][3, 0] = 1; o_st["doors"][3, 1] = 1  # left door -> visited room
    hip_u = Hippocampus(vocab6, decisions_per_sec=15.0)
    cortex_u = AlgorithmicCortex(bomb_secret_walls=False)
    t_u0 = hip_u.observe(o_st)
    # Mark (-1, 0) as visited so (1, 0) via right door is the ONLY unvisited room
    hip_u.rooms[(-1, 0)].state = "visited"
    dec_u0 = cortex_u.plan(hip_u.snapshot(), t_u0)
    assert dec_u0.intent.door_dir == "right"
    hip_u.record_plan(dec_u0.intent, t_u0)
    dec_u1 = cortex_u.plan(hip_u.snapshot(), WakeTrigger.STALLED)
    assert dec_u1.intent.label == "unstick_center"
    hip_u.record_plan(dec_u1.intent, WakeTrigger.STALLED)
    dec_u2 = cortex_u.plan(hip_u.snapshot(), WakeTrigger.INTENT_COMPLETED)
    assert dec_u2.intent.door_dir == "right"

    # 5. Boss-room loose heart pickup is collected BEFORE jumping into the trapdoor when hurt
    trap_id = vocab6["sprites"].index("trapdoor") + 1
    heart_id = vocab6["sprites"].index("pickup_heart") + 1
    o_boss = {k: v.copy() for k, v in o.items()}
    o_boss["player"][9] = 2.0  # low HP (2/6)
    o_boss["pickups"][:] = 0.0; o_boss["pickup_mask"][:] = 0
    o_boss["pickups"][0, 0] = float(trap_id); o_boss["pickups"][0, 1] = 480.0; o_boss["pickups"][0, 2] = 352.0
    o_boss["pickups"][1, 0] = float(heart_id); o_boss["pickups"][1, 1] = 416.0; o_boss["pickups"][1, 2] = 288.0
    o_boss["pickup_mask"][0] = 1; o_boss["pickup_mask"][1] = 1
    hip_b = Hippocampus(vocab6, decisions_per_sec=15.0)
    t_b = hip_b.observe(o_boss)
    dec_b = AlgorithmicCortex(bomb_secret_walls=False).plan(hip_b.snapshot(), t_b)
    assert dec_b.intent.target_kind == "pickup" and "pickup_heart" in dec_b.intent.label

    # 6. Corner Warp Pipe (800, 160) -> (480, 416) must relocalize via minimap, NOT fake an up-door step
    hip_p = Hippocampus(vocab6, decisions_per_sec=15.0)
    o_p0 = {k: v.copy() for k, v in o.items()}
    o_p0["pickups"][:] = 0.0; o_p0["pickup_mask"][:] = 0
    o_p0["doors"][:] = 0
    o_p0["doors"][0, 0] = 1; o_p0["doors"][0, 1] = 3  # up -> treasure door
    o_p0["doors"][2, 0] = 1; o_p0["doors"][2, 1] = 1  # down -> normal door
    o_p0["player"][0] = 800.0; o_p0["player"][1] = 160.0; o_p0["player"][4] = 1.0
    hip_p.observe(o_p0)
    assert hip_p.rooms[(0, -1)].icon == "treasure" and hip_p.rooms[(0, -1)].state == "seen"
    # Pre-seed a known room at (0, 2) with up+right+left doors matching destination
    hip_p._ensure_room((0, 2)).state = "seen"
    hip_p.rooms[(0, 2)].links.update({"up": True, "right": True, "left": True})
    o_p1 = {k: v.copy() for k, v in o_p0.items()}
    o_p1["doors"][:] = 0
    for di in (0, 1, 3):
        o_p1["doors"][di, 0] = 1; o_p1["doors"][di, 1] = 1
    o_p1["player"][0] = 480.0; o_p1["player"][1] = 416.0; o_p1["player"][4] = 1.0
    hip_p.observe(o_p1)
    assert hip_p.rooms[(0, -1)].state == "seen", "Warp Pipe must never falsely mark unvisited up Treasure Room visited"
    assert hip_p.current_room == (0, 2)


def test_goal2_floor2_sequential_f1_f2_and_ppo_smoke(tmp_path):
    """Verify FullRun(depth=1, end_depth=2) sequential traversal and Goal2Floor2Task PPO smoke run."""
    from pathlib import Path
    from bota_agent.config import build_train_configs
    from bota_agent.ppo import PPOConfig, train_ppo
    from bota_agent.tasks import Goal2Floor2Task, make_task

    # 1. Sequential Floor 1 -> Floor 2 end-to-end Layer-2 traversal (fair obs_v6)
    env = BotaEnv(
        ScenarioTask(FullRun(seed="T-L2-F1F2-0", depth=1, end_depth=2, player=Player(god=True), end_on=("floor_exit",), max_play_frames=72000)),
        frame_skip=4,
    )
    hip = Hippocampus(load_obs_vocab("v6"), decisions_per_sec=15.0, stall_seconds=4.0)
    cortex = AlgorithmicCortex(seek_treasure_first=True, bomb_secret_walls=False)
    try:
        obs, _ = env.reset()
        intent = Intent.combat()
        depths_seen: set[int] = set()
        for _ in range(3000):
            depths_seen.add(int(round(float(obs["hud"][0]))))
            trig = hip.observe(obs)
            if trig is not None:
                dec = cortex.plan(hip.snapshot(), trig)
                hip.record_plan(dec.intent, trig, notes=dec.notes)
                intent = dec.intent
            if intent.mode == IntentMode.COMBAT:
                env.call("killAll")
                act = np.array([0, 0, 0, 0], dtype=np.int64)
            else:
                px, py = float(obs["player"][P_X]), float(obs["player"][P_Y])
                mv = _bfs_walk_action(obs["tiles"], px, py, intent.target_x, intent.target_y)
                act = np.array([mv, 0, 0, 0], dtype=np.int64)
            obs, _, term, trunc, info = env.step(act)
            if term or trunc:
                assert info["result"].reason == "floor_exit"
                assert info["result"].events.get("floor_exits", 0) == 2
                break
        assert depths_seen == {1, 2}
    finally:
        env.close()

    # 2. Goal2Floor2Task YAML config + PPO smoke run with obs_v5 -> obs_v6 warm-start
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "goal2_floor2_v1.yaml"
    ppo_y, mod_y, rew_y, explicit = build_train_configs(config_path=cfg_path)
    assert explicit and ppo_y.task == "goal2_floor2" and mod_y.num_sprites == 75
    task = make_task(ppo_y.task, reward_cfg=rew_y, **ppo_y.task_kwargs)
    assert isinstance(task, Goal2Floor2Task)

    ckpt_path = Path(__file__).resolve().parents[1] / "checkpoints" / "goal1_v5_bomb_obs_v5.pt"
    ppo_cfg = PPOConfig(
        task="goal2_floor2",
        task_kwargs=dict(ppo_y.task_kwargs),
        num_envs=8,
        workers=2,
        total_decisions=256,
        rollout_steps=32,
        seq_len=16,
        update_epochs=1,
        num_minibatches=2,
        out_dir=str(tmp_path),
        run_name="g2_smoke",
        init_weights=str(ckpt_path) if ckpt_path.is_file() else None,
        save_every_updates=1,
        eval_every_updates=0,
        eval_suites=(),
        progress_bar=False,
    )
    run_dir = train_ppo(ppo_cfg, mod_y, rew_y)
    assert (run_dir / "checkpoints" / "latest.pt").is_file()


def test_goal3_floor3_obs_v7_warm_start_and_ppo_smoke(tmp_path):
    """Verify obs_v6->obs_v7 warm-start exactness and Goal3Floor3Task PPO smoke run."""
    from pathlib import Path
    from bota_agent.config import build_train_configs
    from bota_agent.model import load_state_dict_compat, obs_to_torch
    from bota_agent.ppo import PPOConfig, train_ppo
    from bota_agent.tasks import Goal3Floor3Task, make_task

    # 1. obs_v6 (47) -> obs_v7 (60) zero-init warm-start preserves exact step-0 Floor-1 outputs
    torch.manual_seed(0)
    net6 = ControlNet(ModelConfig.from_vocab(load_obs_vocab("v6"), goal_dim=INTENT_DIM, use_goal_grid=True, goal_grid_mode="geodesic"))
    net6.eval()
    net7 = ControlNet(ModelConfig.from_vocab(load_obs_vocab("v7"), goal_dim=INTENT_DIM, use_goal_grid=True, goal_grid_mode="geodesic"))
    expanded = load_state_dict_compat(net7, net6.state_dict())
    net7.eval()
    assert any("entity_enc.sprite_emb.weight" in e for e in expanded)

    env = BotaEnv(ScenarioTask(TestRoom(enemies=("bug",), layout="pillars")), frame_skip=4)
    try:
        obs, _ = env.reset(seed=0)
        b_obs = {k: v[None] for k, v in obs.items()}
        t_obs = obs_to_torch(b_obs, torch.device("cpu"))
        goal = torch.from_numpy(encode_intent_np(Intent.combat(), (480.0, 288.0), goal_dim=INTENT_DIM)[None])
        ggrid = torch.zeros((1, 9, 15), dtype=torch.float32)
        with torch.no_grad():
            l6, v6, _ = net6.forward_step(t_obs, None, macro_goal=goal, goal_grid=ggrid)
            l7, v7, _ = net7.forward_step(t_obs, None, macro_goal=goal, goal_grid=ggrid)
        for a, b in zip(l6, l7):
            assert torch.allclose(a, b, atol=1e-5)
        assert torch.allclose(v6, v7, atol=1e-5)
    finally:
        env.close()

    # 2. Goal3Floor3Task YAML config + PPO smoke run with obs_v6 -> obs_v7 warm-start
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "goal3_floor3_v1.yaml"
    ppo_y, mod_y, rew_y, explicit = build_train_configs(config_path=cfg_path, obs_id="v7")
    assert explicit and ppo_y.task == "goal3_floor3" and mod_y.num_sprites == 60
    task = make_task(ppo_y.task, reward_cfg=rew_y, **ppo_y.task_kwargs)
    assert isinstance(task, Goal3Floor3Task)

    ckpt_path = Path(__file__).resolve().parents[1] / "checkpoints" / "goal2_v2_obs_v6.pt"
    ppo_cfg = PPOConfig(
        task="goal3_floor3",
        task_kwargs=dict(ppo_y.task_kwargs),
        num_envs=8,
        workers=2,
        total_decisions=256,
        rollout_steps=32,
        seq_len=16,
        update_epochs=1,
        num_minibatches=2,
        out_dir=str(tmp_path),
        run_name="g3_smoke",
        init_weights=str(ckpt_path) if ckpt_path.is_file() else None,
        save_every_updates=1,
        eval_every_updates=0,
        eval_suites=(),
        progress_bar=False,
    )
    run_dir = train_ppo(ppo_cfg, mod_y, rew_y)
    assert (run_dir / "checkpoints" / "latest.pt").is_file()


def test_goal4_floor45_obs_v8_warm_start_and_ppo_smoke(tmp_path):
    """Verify obs_v7->obs_v8 (sprite_emb + tile_hazard grid channels) exact warm-start and Goal4Floor45Task PPO smoke."""
    from pathlib import Path
    from bota_agent.config import build_train_configs
    from bota_agent.model import load_state_dict_compat, obs_to_torch
    from bota_agent.ppo import PPOConfig, train_ppo
    from bota_agent.tasks import Goal4Floor45Task, make_task

    # 1. obs_v7 (60 sprites, 0 tile_hazards) -> obs_v8 (75 sprites, 2 tile_hazards) exact step-0 Floor-1 equivalence
    torch.manual_seed(0)
    net7 = ControlNet(ModelConfig.from_vocab(load_obs_vocab("v7"), goal_dim=INTENT_DIM, use_goal_grid=True, goal_grid_mode="geodesic"))
    net7.eval()
    net8 = ControlNet(ModelConfig.from_vocab(load_obs_vocab("v8"), goal_dim=INTENT_DIM, use_goal_grid=True, goal_grid_mode="geodesic"))
    expanded = load_state_dict_compat(net8, net7.state_dict())
    net8.eval()
    assert any("entity_enc.sprite_emb.weight" in e for e in expanded)
    assert any("grid_enc.conv.0.weight" in e for e in expanded)

    env = BotaEnv(ScenarioTask(TestRoom(enemies=("bug",), layout="pillars")), frame_skip=4)
    try:
        obs, _ = env.reset(seed=0)
        b_obs = {k: v[None] for k, v in obs.items()}
        t_obs = obs_to_torch(b_obs, torch.device("cpu"))
        goal = torch.from_numpy(encode_intent_np(Intent.combat(), (480.0, 288.0), goal_dim=INTENT_DIM)[None])
        ggrid = torch.zeros((1, 9, 15), dtype=torch.float32)
        with torch.no_grad():
            l7, v7, _ = net7.forward_step(t_obs, None, macro_goal=goal, goal_grid=ggrid)
            l8, v8, _ = net8.forward_step(t_obs, None, macro_goal=goal, goal_grid=ggrid)
        for a, b in zip(l7, l8):
            assert torch.allclose(a, b, atol=1e-5)
        assert torch.allclose(v7, v8, atol=1e-5)
    finally:
        env.close()

    # 2. Goal4Floor45Task YAML config + PPO smoke run with obs_v7 -> obs_v8 warm-start
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "goal4_floor45_v1.yaml"
    ppo_y, mod_y, rew_y, explicit = build_train_configs(config_path=cfg_path)
    assert explicit and ppo_y.task == "goal4_floor45" and mod_y.num_sprites == 75 and mod_y.num_tile_hazards == 2
    task = make_task(ppo_y.task, reward_cfg=rew_y, **ppo_y.task_kwargs)
    assert isinstance(task, Goal4Floor45Task)

    ckpt_path = Path(__file__).resolve().parents[1] / "checkpoints" / "goal3_v3_obs_v7.pt"
    ppo_cfg = PPOConfig(
        task="goal4_floor45",
        task_kwargs=dict(ppo_y.task_kwargs),
        num_envs=8,
        workers=2,
        total_decisions=256,
        rollout_steps=32,
        seq_len=16,
        update_epochs=1,
        num_minibatches=2,
        out_dir=str(tmp_path),
        run_name="g4_smoke",
        init_weights=str(ckpt_path) if ckpt_path.is_file() else None,
        save_every_updates=1,
        eval_every_updates=0,
        eval_suites=(),
        progress_bar=False,
    )
    run_dir = train_ppo(ppo_cfg, mod_y, rew_y)
    assert (run_dir / "checkpoints" / "latest.pt").is_file()


def test_replay_observability_telemetry_embedded_in_transcript(tmp_path):
    """Verify Hippocampus memory events + frame-exact Cortex decisions embed into saved replay transcripts cleanly."""
    import json
    from pathlib import Path
    from bota_agent.evaluate import Suite, evaluate

    torch.manual_seed(0)
    net = ControlNet(ModelConfig.from_vocab(load_obs_vocab("v8"), goal_dim=INTENT_DIM, use_goal_grid=True, goal_grid_mode="geodesic"))
    pol = TwoLayerPolicy(net, AlgorithmicCortex, device="cpu", deterministic=True, seed=0)
    suite = Suite(
        name="obs_tel_smoke",
        description="smoke",
        scenario={"kind": "full_run", "depth": 1, "endOn": ["floor_exit"], "maxPlayFrames": 240},
        seeds=("EVAL-TEL-0000",),
        success=("floor_exit",),
    )
    run = evaluate(pol, suite, num_envs=1, workers=1, record=1, recordings_dir=tmp_path)
    assert len(run.recordings) == 1
    tr = json.loads(Path(run.recordings[0]).read_text(encoding="utf-8"))
    assert "telemetry" in tr
    tel = tr["telemetry"]
    assert tel["version"] == 1 and tel["architecture"] == "two_layer"
    events = tel["events"]
    assert len(events) >= 2
    sources = {e["source"] for e in events}
    assert "hippocampus" in sources and "cortex" in sources
    frames = [e["frame"] for e in events]
    assert frames == sorted(frames)
    assert frames[0] >= tr["startFrame"] and frames[-1] <= tr["endFrame"]
    assert any(e["source"] == "hippocampus" and e.get("op") == "floor_reset" for e in events)
    assert any(e["source"] == "cortex" and e.get("trigger") == "episode_start" for e in events)
