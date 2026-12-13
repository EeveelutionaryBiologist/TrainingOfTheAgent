"""Unit tests for ControlNet and TorchPolicy (`src/bota_agent/model.py`)."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from bota_agent import evaluate, load_suite
from bota_agent.model import (
    ControlNet,
    ModelConfig,
    P_ACTIVE_CHG,
    P_ACTIVE_ITEM,
    P_ACTIVE_MAX,
    P_ACTIVE_VIS,
    P_HEARTS_VIS,
    P_LOCK_ACTIVE,
    P_LOCK_PUSHES,
    P_PUSHES,
    TorchPolicy,
    _ego_geometry,
    configure_device,
    load_obs_vocab,
    obs_to_torch,
)
from bota_harness import ACTION_NVEC, BotaVecEnv, ScenarioTask, load_scenario


def _fake_obs(batch: int = 4, *, empty_entities: bool = False, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    obs = {
        "player": np.zeros((batch, 29), np.float32),
        "hud": np.zeros((batch, 11), np.float32),
        "enemies": np.zeros((batch, 32, 20), np.float32),
        "enemy_mask": np.zeros((batch, 32), np.uint8),
        "shots": np.zeros((batch, 96, 8), np.float32),
        "shot_mask": np.zeros((batch, 96), np.uint8),
        "pickups": np.zeros((batch, 16, 9), np.float32),
        "pickup_mask": np.zeros((batch, 16), np.uint8),
        "tiles": np.zeros((batch, 9, 15), np.uint8),
        "tile_prop": np.zeros((batch, 9, 15), np.uint8),
        "tile_damaged": np.zeros((batch, 9, 15), np.uint8),
        "doors": np.zeros((batch, 4, 5), np.uint8),
        "minimap": rng.integers(0, 4, size=(batch, 5, 7, 8), dtype=np.uint8),
        "items": np.zeros((batch, 64), np.uint8),
        "item_mask": np.zeros((batch, 64), np.uint8),
    }
    obs["player"][:, 0] = rng.uniform(100, 860, batch)
    obs["player"][:, 1] = rng.uniform(100, 476, batch)
    obs["player"][:, P_HEARTS_VIS] = 1.0
    obs["player"][:, P_ACTIVE_VIS] = 1.0
    obs["player"][:, P_PUSHES] = 1.0
    obs["tiles"][:, 0, :] = 1
    obs["tiles"][:, -1, :] = 1
    obs["tiles"][:, :, 0] = 1
    obs["tiles"][:, :, -1] = 1

    if not empty_entities:
        for b in range(batch):
            for i in range(3):
                obs["enemy_mask"][b, i] = 1
                obs["enemies"][b, i, 0] = 1 + (i % 4)
                obs["enemies"][b, i, 1:3] = rng.uniform(120, 840, 2) * [1.0, 0.6]
                obs["enemies"][b, i, 6] = 16.0
                obs["enemies"][b, i, 8] = 1.0
            # Mix player shots (type 5) and enemy shots (type 6) + bomb (type 7)
            for i, stype in enumerate([5, 5, 6, 7]):
                obs["shot_mask"][b, i] = 1
                obs["shots"][b, i, 0] = stype
                obs["shots"][b, i, 1:3] = rng.uniform(120, 840, 2) * [1.0, 0.6]
                obs["shots"][b, i, 6] = 6.0
            obs["pickup_mask"][b, 0] = 1
            obs["pickups"][b, 0, 0] = 8
            obs["pickups"][b, 0, 1:3] = [300.0, 250.0]
            obs["pickups"][b, 0, 6] = 12.0
    return obs


def test_isotropic_ego_geometry():
    player_kin = torch.tensor([[480.0, 288.0, 0.0, 0.0]])
    ex = torch.tensor([[580.0, 480.0, 580.0]])
    ey = torch.tensor([[288.0, 388.0, 388.0]])
    z = torch.zeros_like(ex)
    r = torch.full_like(ex, 16.0)
    geo = _ego_geometry(ex, ey, z, z, r, player_kin)[0]
    # [dx, dy, dist, ux, uy, ...]
    assert torch.isclose(geo[0, 2], geo[1, 2], atol=1e-6), "100px right and 100px down must have identical dist"
    assert torch.isclose(geo[0, 3], torch.tensor(1.0), atol=1e-5)
    assert torch.isclose(geo[1, 4], torch.tensor(1.0), atol=1e-5)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    assert torch.isclose(geo[2, 3], torch.tensor(inv_sqrt2), atol=1e-5)
    assert torch.isclose(geo[2, 4], torch.tensor(inv_sqrt2), atol=1e-5)
    # Alignment: entity 0 is horizontally aligned (align_x == 1), entity 1 vertically aligned (align_y == 1)
    assert geo[0, 7] > 0.999 and geo[0, 8] < 0.01
    assert geo[1, 8] > 0.999 and geo[1, 7] < 0.01


def test_gru_initialization_and_param_counts():
    cfg = ModelConfig.from_vocab(load_obs_vocab("v5"))
    net = ControlNet(cfg)
    assert net.gru is not None
    h = cfg.d_trunk
    # Update gate z is slice [H:2H] in PyTorch GRU bias_hh
    assert torch.allclose(net.gru.bias_hh_l0[:h], torch.zeros(h))
    assert torch.allclose(net.gru.bias_hh_l0[h : 2 * h], torch.full((h,), cfg.gru_update_bias))
    assert torch.allclose(net.gru.bias_hh_l0[2 * h :], torch.zeros(h))
    # Each HxH block of weight_hh is individually orthogonal
    for k in range(3):
        w = net.gru.weight_hh_l0[k * h : (k + 1) * h]
        eye = torch.eye(h)
        assert torch.allclose(w @ w.T, eye, atol=1e-5)
    bd = net.parameter_breakdown()
    assert 750_000 < bd["total"] < 850_000, bd


def test_empty_masks_produce_finite_outputs_and_gradients():
    net = ControlNet(ModelConfig())
    t_obs = obs_to_torch(_fake_obs(batch=4, empty_entities=True), torch.device("cpu"))
    logits, val, nh = net.forward_step(t_obs, None)
    assert nh is not None and torch.isfinite(val).all() and torch.isfinite(nh).all()
    loss = val.sum() + sum(l.sum() for l in logits)
    loss.backward()
    for p in net.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_entity_permutation_invariance_and_shot_split_isolation():
    net = ControlNet(ModelConfig())
    net.eval()
    raw = _fake_obs(batch=2, seed=7)
    t1 = obs_to_torch(raw, torch.device("cpu"))

    # Permute enemies and shots
    raw_perm = {k: v.copy() for k, v in raw.items()}
    perm_e = [2, 0, 1]
    raw_perm["enemies"][:, :3] = raw["enemies"][:, perm_e]
    raw_perm["enemy_mask"][:, :3] = raw["enemy_mask"][:, perm_e]
    perm_s = [3, 1, 0, 2]
    raw_perm["shots"][:, :4] = raw["shots"][:, perm_s]
    raw_perm["shot_mask"][:, :4] = raw["shot_mask"][:, perm_s]
    # Also scramble minimap to confirm minimap is ignored
    raw_perm["minimap"][:] = 3
    t2 = obs_to_torch(raw_perm, torch.device("cpu"))

    with torch.no_grad():
        l1, v1, _ = net.forward_step(t1, None)
        l2, v2, _ = net.forward_step(t2, None)
    assert torch.allclose(v1, v2, atol=1e-5)
    for a, b in zip(l1, l2):
        assert torch.allclose(a, b, atol=1e-5)

    # Adding 20 extra player shots must not alter hostile_shots pool output
    raw_spam = {k: v.copy() for k, v in raw.items()}
    for i in range(4, 24):
        raw_spam["shot_mask"][:, i] = 1
        raw_spam["shots"][:, i, 0] = net.cfg.player_shot_type_id
        raw_spam["shots"][:, i, 1:3] = [480.0, 288.0]
        raw_spam["shots"][:, i, 6] = 6.0
    ts1 = obs_to_torch(raw, torch.device("cpu"))
    ts2 = obs_to_torch(raw_spam, torch.device("cpu"))
    with torch.no_grad():
        pc1 = net.self_enc(ts1["player"], ts1["hud"], ts1["doors"])
        lg1, _ = net.grid_enc(ts1["tiles"], ts1["tile_prop"], ts1["tile_damaged"], ts1["player"][:, :2])
        e1 = net.entity_enc(ts1["player"][:, :4], pc1, lg1, ts1["enemies"], ts1["enemy_mask"],
                            ts1["shots"], ts1["shot_mask"], ts1["pickups"], ts1["pickup_mask"])
        e2 = net.entity_enc(ts2["player"][:, :4], pc1, lg1, ts2["enemies"], ts2["enemy_mask"],
                            ts2["shots"], ts2["shot_mask"], ts2["pickups"], ts2["pickup_mask"])
    d = net.cfg.d_ent * 2
    # Pool slice [d : 2*d] is hostile_shots + bombs
    assert torch.allclose(e1[:, d : 2 * d], e2[:, d : 2 * d], atol=1e-6)


def test_fair_action_masking_and_glitch_safety():
    net = ControlNet(ModelConfig(fair_action_mask=True))
    raw = _fake_obs(batch=4)
    p = raw["player"]
    # Env 0: visible hearts, 0 pushes -> push masked
    p[0, P_HEARTS_VIS], p[0, P_PUSHES], p[0, P_LOCK_PUSHES] = 1, 0, 0
    # Env 1: GLITCHED hearts, 0 pushes -> push NOT masked (no hidden-state leak)
    p[1, P_HEARTS_VIS], p[1, P_PUSHES], p[1, P_LOCK_PUSHES] = 0, 0, 0
    # Env 2: visible active, item 1 charged 2/3 -> active masked
    p[2, P_ACTIVE_VIS], p[2, P_ACTIVE_ITEM], p[2, P_ACTIVE_CHG], p[2, P_ACTIVE_MAX] = 1, 1, 2, 3
    # Env 3: visible active, item 1 charged 3/3, unlocked -> active allowed
    p[3, P_ACTIVE_VIS], p[3, P_ACTIVE_ITEM], p[3, P_ACTIVE_CHG], p[3, P_ACTIVE_MAX], p[3, P_LOCK_ACTIVE] = 1, 1, 3, 3, 0

    t_obs = obs_to_torch(raw, torch.device("cpu"))
    with torch.no_grad():
        (_, _, push_l, act_l), _, _ = net.forward_step(t_obs, None)
    push_p = F.softmax(push_l, dim=-1)
    act_p = F.softmax(act_l, dim=-1)
    assert push_p[0, 1].item() == 0.0
    assert push_p[1, 1].item() > 0.1
    assert act_p[2, 1].item() == 0.0
    assert act_p[3, 1].item() > 0.1


def test_forward_seq_matches_step_by_step_with_midchunk_resets():
    net = ControlNet(ModelConfig(core="gru"))
    net.eval()
    t_steps, batch = 8, 3
    step_obs = [obs_to_torch(_fake_obs(batch=batch, seed=100 + t), torch.device("cpu")) for t in range(t_steps)]
    obs_seq = {k: torch.stack([o[k] for o in step_obs], dim=0) for k in step_obs[0]}
    resets = torch.zeros((t_steps, batch), dtype=torch.bool)
    resets[2, 1] = True
    resets[5, 0] = True
    resets[5, 2] = True

    h0 = torch.randn((1, batch, net.cfg.d_trunk))
    with torch.no_grad():
        seq_logits, seq_vals, seq_h = net.forward_seq(obs_seq, hidden0=h0.clone(), resets_seq=resets)

        h = h0.clone()
        step_vals = []
        step_move = []
        for t in range(t_steps):
            h = h * (~resets[t]).to(h.dtype).view(1, batch, 1)
            l, v, h = net.forward_step(step_obs[t], h)
            step_vals.append(v)
            step_move.append(l[0])
        step_vals_t = torch.stack(step_vals, dim=0)
        step_move_t = torch.stack(step_move, dim=0)

    assert torch.allclose(seq_vals, step_vals_t, atol=1e-5)
    assert torch.allclose(seq_logits[0], step_move_t, atol=1e-5)
    assert torch.allclose(seq_h, h, atol=1e-5)


def test_mlp_ablation_and_optional_flags():
    for kw in (
        {"core": "mlp"},
        {"core": "gru", "use_self_attn": True, "use_items": True, "goal_dim": 16},
    ):
        net = ControlNet(ModelConfig(**kw))
        t_obs = obs_to_torch(_fake_obs(batch=2), torch.device("cpu"), include_items=kw.get("use_items", False))
        goal = torch.zeros((2, kw["goal_dim"])) if kw.get("goal_dim", 0) else None
        logits, val, nh = net.forward_step(t_obs, None, macro_goal=goal)
        assert [l.shape[-1] for l in logits] == list(ACTION_NVEC)
        assert val.shape == (2,)
        assert (nh is None) == (kw["core"] == "mlp")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_forward_and_vram_headroom():
    dev = configure_device("cuda", vram_headroom_gb=4.0)
    net = ControlNet(ModelConfig()).to(dev)
    t_obs = obs_to_torch(_fake_obs(batch=56), dev)
    actions, logp, ent, val, nh = net.act_step(t_obs, None)
    assert actions.shape == (56, 4) and actions.device.type == "cuda"
    assert torch.isfinite(logp).all() and torch.isfinite(ent).all() and torch.isfinite(val).all()
    assert nh is not None and nh.shape == (1, 56, 256)


def test_torch_policy_evaluates_layout_invariantly():
    torch.manual_seed(0)
    net = ControlNet(ModelConfig.from_vocab(load_obs_vocab("v5")))
    suite = load_suite("single_bug", episodes=4)
    p_a = TorchPolicy(net, device="cpu", deterministic=False, seed=42, name="untrained_gru")
    p_b = TorchPolicy(net, device="cpu", deterministic=False, seed=42, name="untrained_gru")
    r_a = evaluate(p_a, suite, num_envs=2, workers=1)
    r_b = evaluate(p_b, suite, num_envs=4, workers=2)
    key = lambda r: (r.seed, r.reason, r.decisions, r.play_frames, tuple(sorted(r.events.items())))
    assert [key(r) for r in r_a.results] == [key(r) for r in r_b.results]
    assert r_a.policy["params"] == net.parameter_breakdown()["total"]
    # Also confirm fair obs_v4 evaluation works on ranged_enemies and boss_monolith
    for s_name in ("ranged_enemies", "boss_monolith"):
        ev = evaluate(TorchPolicy(net, device="cpu", seed=0), load_suite(s_name, episodes=2), num_envs=2, workers=1)
        assert ev.summary["episodes"] == 2 and all(r.reason not in ("fault", "unreviewed") for r in ev.results)


def test_unseen_sprite_ids_use_neutral_zero_embedding():
    """A frozen obs_v3 model (num_sprites=26) on obs_v4 unseen IDs (>26) must not alias the last sprite (26)."""
    torch.manual_seed(0)
    net = ControlNet(ModelConfig.from_vocab(load_obs_vocab("v3")))
    net.eval()
    obs_last = _fake_obs(batch=1)
    obs_last["enemies"][0, 0, 0] = 26.0   # boss_monolith_cracked (last in obs_v3)
    obs_last["enemy_mask"][0, 0] = 1
    obs_last["enemy_mask"][0, 1:] = 0

    obs_unseen_a = {k: v.copy() for k, v in obs_last.items()}
    obs_unseen_a["enemies"][0, 0, 0] = 27.0  # enemy_race_condition (obs_v4)

    obs_unseen_b = {k: v.copy() for k, v in obs_last.items()}
    obs_unseen_b["enemies"][0, 0, 0] = 30.0  # boss_infinite_loop (obs_v4)

    with torch.no_grad():
        l_last, v_last, _ = net.forward_step(obs_to_torch(obs_last, torch.device("cpu")), None)
        l_a, v_a, _ = net.forward_step(obs_to_torch(obs_unseen_a, torch.device("cpu")), None)
        l_b, v_b, _ = net.forward_step(obs_to_torch(obs_unseen_b, torch.device("cpu")), None)

    assert not torch.allclose(l_last[0], l_a[0]), "unseen sprite ID must not silently clamp to boss_monolith_cracked"
    assert torch.allclose(l_a[0], l_b[0], atol=1e-6) and torch.allclose(v_a, v_b, atol=1e-6), "all unseen IDs share neutral zero embedding"
