"""Tests for the Goal 1 Two-Layer Architecture (`Intent`, `Hippocampus`, `AlgorithmicCortex`, `TwoLayerPolicy`)."""
from __future__ import annotations

import json
import math
from collections import deque

import numpy as np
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
        cortex = AlgorithmicCortex(seek_treasure_first=True)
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
    from bota_agent.ppo import PPOConfig, train_ppo
    from bota_agent.tasks import RewardConfig

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "goal1_cerebellum_v1.yaml"
    ppo_y, mod_y, rew_y, explicit = build_train_configs(config_path=cfg_path)
    assert explicit and mod_y.goal_dim == INTENT_DIM and mod_y.use_goal_grid is True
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
