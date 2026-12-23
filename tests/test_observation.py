"""The fair observation as it arrives in Python. What it may contain is tested on the Node side
(js/test/observe.test.js); here: transport, spaces, the review gate, and identity (R9)."""
from __future__ import annotations

import json
import os
import signal
from pathlib import Path

import numpy as np
import pytest

from bota_harness import REASONS, Player, ReferenceTask, ScenarioError, ScenarioTask, TestRoom
from conftest import noop, random_actions

SCHEMA = json.loads((Path(__file__).resolve().parents[1] / "schema" / "obs_v8.json").read_text())


def col(env, field, name):
    return env.obs_columns[field].index(name)


def test_layout_is_the_frozen_schema_and_shapes_the_space(make_env, endless_task):
    env = make_env(3, endless_task, workers=2)
    assert env.obs_layout == SCHEMA
    d = env.describe()["obs"]
    assert (d["id"], d["version"], d["bytes"]) == ("v8", 8, SCHEMA["bytes"]) and len(d["layout_hash"]) == 16
    assert d["reviewed"]["enemies"] == [
        "bug", "null_pointer", "memory_leak", "leaklet", "flaky_test", "spaghetti_code", "microservice",
        "race_condition", "jira_ticket", "deprecation_warning", "loop_segment", "hallucination",
        "merge_conflict", "zombie_process", "graphics_glitch", "stack_trace",
        "cherry_pick", "stale_branch", "detached_head", "detached_head_tag", "orphan_commit", "octo_arm",
        "scope_creep", "honeypot", "rolling_release", "rate_limiter", "port_scanner", "port_scanner_port", "trojan",
    ]
    assert d["reviewed"]["bosses"] == [
        "monolith", "infinite_loop", "stakeholder", "rogue_swarm", "octopus_merge",
        "friday_deploy", "reviewer", "memory_hog",
    ]
    assert d["reviewed"]["familiars"] == ["Duck", "UnitTest"]
    obs, _ = env.reset(seed=0)
    assert list(obs) == [f["name"] for f in SCHEMA["fields"]]
    for f in SCHEMA["fields"]:
        assert obs[f["name"]].shape == (3, *f["shape"])
        assert obs[f["name"]].dtype == (np.float32 if f["dtype"] == "f4" else np.uint8)
    assert env.observation_space.contains(obs)
    assert env.single_observation_space["enemies"].shape == (32, len(env.obs_columns["enemies"]))
    assert env.obs_vocab["sprites"][0] == "enemy_bug" and "trapdoor" in env.obs_vocab["sprites"]


def test_values_match_the_game_and_each_step_returns_fresh_arrays(make_env, endless_task):
    env = make_env(4, endless_task, workers=2, probe=True)
    obs0, info = env.reset(seed=3)
    assert (obs0["player"][:, col(env, "player", "fresh")] == 1).all(), "nothing has moved yet"
    rng = np.random.default_rng(0)
    kept = []
    for _ in range(30):
        obs, _, _, _, info = env.step(random_actions(rng, 4))
        kept.append(obs)
    px, py = env.probe_names.index("player_x"), env.probe_names.index("player_y")
    assert np.array_equal(obs["player"][:, col(env, "player", "x")], info["probe"][:, px])
    assert np.array_equal(obs["player"][:, col(env, "player", "y")], info["probe"][:, py])
    assert np.array_equal(obs["player"][:, col(env, "player", "health")], info["probe"][:, env.probe_names.index("health")])
    assert (obs["enemy_mask"].sum(axis=1) == 2).all() and (obs["hud"][:, col(env, "hud", "enemies_total")] == 2).all()
    bug = env.obs_vocab["sprites"].index("enemy_bug") + 1
    assert (obs["enemies"][:, :2, col(env, "enemies", "type")] == bug).all()
    assert not obs["enemies"][:, 2:].any(), "padding rows are zero"
    assert (obs["tiles"][:, 0] == 1).sum() >= 4 * 14 and (obs["tiles"][:, 4, 7] == 0).all(), "walls around, floor inside"
    assert (obs["minimap"][:, 2, 3, 0] == 3).all(), "the current room is the centre of the map window"
    assert not np.shares_memory(kept[0]["player"], kept[1]["player"]) and not np.array_equal(kept[0]["player"], kept[-1]["player"])
    snap = env.snapshot(1)
    assert obs["player"][1, col(env, "player", "x")] == np.float32(snap["player"]["x"])


def test_held_items_and_door_cracks_arrive_decoded(make_env):
    items = ("cold_brew", "linter", "regex")
    env = make_env(2, ScenarioTask(TestRoom(enemies=("bug",), end_on=(), player=Player(god=True, items=items))), workers=1)
    obs, _ = env.reset(seed=5)
    vocab = env.obs_vocab["passive_items"]
    for i in range(2):
        held = [vocab[k - 1] for k, m in zip(obs["items"][i], obs["item_mask"][i]) if m]
        assert held == list(items)
        assert obs["hud"][i, col(env, "hud", "items_total")] == 3
    assert env.single_observation_space["items"].shape == (64,)
    assert env.obs_columns["doors"] == ("present", "kind", "locked", "closed", "crack")
    crack, present = col(env, "doors", "crack"), col(env, "doors", "present")
    assert not (obs["doors"][..., crack] & obs["doors"][..., present]).any(), "a crack is only ever on a wall, never on a door"


def test_observations_do_not_depend_on_the_process_layout(make_env):
    def run(workers):
        env = make_env(6, ReferenceTask(enemies=("bug", "bug", "null_pointer"), max_play_frames=240), workers=workers)
        obs, _ = env.reset(seed=21)
        out = [np.concatenate([v.reshape(6, -1).astype(np.float64) for v in obs.values()], axis=1)]
        rng = np.random.default_rng(4)
        for _ in range(200):
            obs, *_ = env.step(random_actions(rng, 6))
            out.append(np.concatenate([v.reshape(6, -1).astype(np.float64) for v in obs.values()], axis=1))
        return np.array(out)
    a, b = run(1), run(3)
    assert np.array_equal(a, b)
    assert len(np.unique(a[:, 0, :2], axis=0)) > 100, "and they are not constant"


def test_review_gate_refuses_scenarios_and_ends_episodes(make_env, endless_task):
    env = make_env(3, endless_task)
    for enemies, what in ((("bug", "cosine_similarity"), "enemy:cosine_similarity"), (("heisenbug",), "enemy:heisenbug")):
        with pytest.raises(ScenarioError, match=f"no reviewed view for: {what}"):
            env.reset(seed=0, options={"scenario": TestRoom(enemies=enemies)})
    with pytest.raises(ScenarioError, match="enemy:megalith"):
        env.reset(seed=0, options={"scenario": TestRoom(boss="megalith")})
    # Reviewed in v8: Floor-4 & Floor-5 enemies, Trojan disguise, and 3 bosses start cleanly under fair observation
    obs_v8, _ = env.reset(seed=0, options={"scenario": TestRoom(depth=5, enemies=("scope_creep", "honeypot", "rolling_release", "rate_limiter", "port_scanner", "trojan"))})
    assert (obs_v8["enemy_mask"].sum(axis=1) >= 5).all()  # trojan is disguised as a prop tile; port_scanner spawns ports
    for b_id in ("friday_deploy", "reviewer", "memory_hog"):
        obs_b, _ = env.reset(seed=0, options={"scenario": TestRoom(depth=4, boss=b_id, layout="special_pillars")})
        assert (obs_b["enemy_mask"].sum(axis=1) == 1).all() and (obs_b["hud"][:, col(env, "hud", "boss_bar")] == 1).all()
    # Reviewed in v7: Floor-3 Forgotten Branches enemies & octopus_merge start cleanly under fair observation
    obs_v7, _ = env.reset(seed=0, options={"scenario": TestRoom(depth=3, enemies=("cherry_pick", "cherry_pick", "stale_branch", "detached_head", "orphan_commit"))})
    assert (obs_v7["enemy_mask"].sum(axis=1) == 6).all()  # detached_head spawns detached_head_tag
    obs_om, _ = env.reset(seed=0, options={"scenario": TestRoom(depth=3, boss="octopus_merge", layout="special_pillars")})
    assert (obs_om["enemy_mask"].sum(axis=1) == 9).all() and (obs_om["hud"][:, col(env, "hud", "boss_bar")] == 1).all()
    # Reviewed in v6: remaining Floor-2 enemies & rogue_swarm start cleanly under fair observation
    obs_v6, _ = env.reset(seed=0, options={"scenario": TestRoom(depth=2, enemies=("merge_conflict", "zombie_process", "graphics_glitch", "stack_trace"))})
    assert (obs_v6["enemy_mask"].sum(axis=1) == 4).all()
    obs_rs, _ = env.reset(seed=0, options={"scenario": TestRoom(depth=2, boss="rogue_swarm", layout="special_pillars")})
    assert (obs_rs["enemy_mask"].sum(axis=1) == 4).all() and (obs_rs["hud"][:, col(env, "hud", "boss_bar")] == 1).all()
    # Reviewed in v5: stakeholder, hallucination, pedestals, and familiars start cleanly under fair observation
    obs_s, _ = env.reset(seed=0, options={"scenario": TestRoom(boss="stakeholder", layout="special_pillars")})
    assert obs_s["enemy_mask"].sum() == 3 and (obs_s["hud"][:, col(env, "hud", "boss_bar")] == 1).all()
    obs_h, _ = env.reset(seed=0, options={"scenario": TestRoom(enemies=("hallucination",), end_on=(), player=Player(items=("rubber_duck", "unit_tests")))})
    assert obs_h["enemy_mask"].sum() == 0 and obs_h["pickup_mask"].sum() == 3 and (obs_h["familiar_mask"].sum(axis=1) == 3).all()
    # Reviewed in v3: ranged enemies and monolith start cleanly under fair observation
    obs_m, _ = env.reset(seed=0, options={"scenario": TestRoom(boss="monolith", layout="special_pillars")})
    assert obs_m["enemy_mask"].sum() == 3 and (obs_m["hud"][:, col(env, "hud", "boss_bar")] == 1).all()
    obs_r, _ = env.reset(seed=0, options={"scenario": TestRoom(depth=2, enemies=("flaky_test", "spaghetti_code"))})
    assert (obs_r["enemy_mask"].sum(axis=1) == 2).all()

    # Reviewed in v4: floor-2 carryover enemies and infinite_loop start cleanly under fair observation
    obs_f2, _ = env.reset(seed=0, options={"scenario": TestRoom(depth=2, enemies=("race_condition", "jira_ticket", "deprecation_warning"))})
    assert (obs_f2["enemy_mask"].sum(axis=1) == 3).all()
    obs_il, _ = env.reset(seed=0, options={"scenario": TestRoom(depth=2, boss="infinite_loop", layout="special_pillars")})
    assert (obs_il["enemy_mask"].sum(axis=1) == 10).all() and (obs_il["hud"][:, col(env, "hud", "boss_bar")] == 1).all()

    env.reset(seed=0)
    env.step(noop(3))
    built = sum(s["instancesBuilt"] for s in env.worker_stats())
    env.call(1, "spawn", "cosine_similarity")    # privileged: an unreviewed enemy appears in env 1
    obs, _, terminated, truncated, info = env.step(noop(3))
    assert list(truncated) == [False, True, False] and not terminated.any()
    assert info["reason"][1] == REASONS.index("unreviewed") == 8
    fault = info["fault"][1]
    assert fault["kind"] == "unreviewed" and fault["what"] == ["enemy:cosine_similarity"] and fault["seed"] == env.scenarios[1]["seed"]
    assert info["result"][1].reason == "unreviewed"
    assert obs["enemy_mask"][1].sum() == 2, "the two Bugs are shown, the unreviewed enemy is not"
    obs, _, terminated, truncated, info = env.step(noop(3))
    assert list(info["reset"]) == [False, True, False] and not (terminated | truncated).any()
    assert env.worker_restarts == 0 and sum(s["instancesBuilt"] for s in env.worker_stats()) == built, "nothing was rebuilt"


def test_obs_none_is_a_placeholder_without_gate(make_env):
    env = make_env(2, ScenarioTask(TestRoom(enemies=("hallucination", "trojan"), end_on=(), player=Player(god=True))), obs="none")
    obs, _ = env.reset(seed=0)
    assert list(obs) == ["none"] and obs["none"].shape == (2, 1) and not obs["none"].any()
    assert env.describe()["obs"]["id"] == "none" and env.describe()["obs"]["version"] == 0
    obs, _, terminated, truncated, _ = env.step(noop(2))
    assert not (terminated | truncated).any() and env.observation_space.contains(obs)
    with pytest.raises(Exception, match="unknown observation"):
        make_env(1, obs="v99")


def test_after_a_fault_nothing_is_shown(make_env, endless_task):
    env = make_env(4, endless_task, workers=2, _test_hooks=True)
    env.reset(seed=1)
    env.step(noop(4))
    env.call(0, "__throw")
    os.kill(env.worker_pids[1], signal.SIGKILL)
    obs, _, _, truncated, info = env.step(noop(4))
    assert list(truncated) == [True, False, True, True]
    for name, arr in obs.items():
        assert not arr[0].any() and not arr[2].any() and not arr[3].any(), name
    assert obs["player"][1].any() and obs["tiles"][1].any(), "the healthy environment still sees its room"
    obs, *_ = env.step(noop(4))
    assert all(obs["tiles"][i].any() for i in range(4)), "new episodes are visible again"
