"""Baseline policies and the evaluation runner (src/bota_agent)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from bota_agent import (NullPolicy, StickyRandomPolicy, UniformRandomPolicy, evaluate, list_suites, load_suite,
                        make_policy, wilson, write_run)
from bota_harness import ACTION_NVEC
from bota_harness.replay import verify

OBS = {"player": np.zeros((5, 29), np.float32)}       # baselines ignore the observation; only its batch size counts


def _run(policy, keys, steps):
    n = len(keys)
    state = policy.reset(policy.initial_state(n), np.ones(n, bool), keys)
    out = []
    for _ in range(steps):
        a, state = policy.act({"x": np.zeros((n, 1))}, state)
        out.append(a.copy())
    return np.stack(out)                               # (steps, n, 4)


def test_actions_are_in_the_action_space_and_null_does_nothing():
    for policy in (NullPolicy(), UniformRandomPolicy(seed=1), StickyRandomPolicy(hold=3, seed=1)):
        a = _run(policy, [f"K{i}" for i in range(5)], 50)
        assert a.shape == (50, 5, 4) and np.issubdtype(a.dtype, np.integer)
        assert (a >= 0).all() and (a < np.asarray(ACTION_NVEC)).all()
    assert not _run(NullPolicy(), ["A", "B"], 20).any()


def test_uniform_covers_every_value_evenly():
    a = _run(UniformRandomPolicy(seed=3), [f"K{i}" for i in range(20)], 500).reshape(-1, 4)
    for head, n in enumerate(ACTION_NVEC):
        freq = np.bincount(a[:, head], minlength=n) / len(a)
        assert np.allclose(freq, 1 / n, atol=0.02), (head, freq)


def test_sticky_holds_movement_and_taps_once_per_period():
    hold = 6
    a = _run(StickyRandomPolicy(hold=hold, seed=2), [f"K{i}" for i in range(30)], 10 * hold)
    periods = a.reshape(10, hold, 30, 4)
    assert (periods[:, :, :, :2] == periods[:, :1, :, :2]).all(), "move and shoot held for the whole period"
    assert not periods[:, 1:, :, 2:].any(), "Force Push and active item only at the first decision of a period"
    firsts = periods[:, 0]
    assert 0.35 < firsts[..., 2].mean() < 0.65, "a tap is part of about half of the draws"
    assert (np.diff(firsts[..., 0], axis=0) != 0).mean() > 0.7, "a new input each period"
    with pytest.raises(ValueError):
        StickyRandomPolicy(hold=0)


def test_an_episode_plays_the_same_in_any_slot_and_batch():
    for make in (lambda: UniformRandomPolicy(seed=9), lambda: StickyRandomPolicy(hold=4, seed=9)):
        alone = _run(make(), ["EVAL-X"], 40)[:, 0]
        among = _run(make(), ["A", "B", "EVAL-X", "C"], 40)[:, 2]
        assert np.array_equal(alone, among)
        other_seed = _run(make(), ["EVAL-Y"], 40)[:, 0]
        assert not np.array_equal(alone, other_seed)
    policy = UniformRandomPolicy()
    with pytest.raises(RuntimeError, match="reset"):
        policy.act(OBS, policy.initial_state(5))


def test_make_policy():
    assert isinstance(make_policy("null"), NullPolicy)
    assert make_policy("uniform", seed=4).describe() == {"name": "uniform", "seed": 4}
    assert make_policy("sticky").describe()["hold"] == 8 and make_policy("sticky:3").describe()["hold"] == 3
    for bad in ("random", "null:2", "sticky:x"):
        with pytest.raises(ValueError):
            make_policy(bad)


def test_suite_seeds():
    s = load_suite("single_bug")
    assert len(s.seeds) == 1000 and s.seeds[0] == "EVAL-SB-0000" and s.seeds[-1] == "EVAL-SB-0999"
    assert s.success == ("room_clear",) and "seed" not in s.scenario and s.scenario["enemies"] == ["bug"]
    assert load_suite("single_bug", episodes=7).seeds == s.seeds[:7]
    with pytest.raises(FileNotFoundError, match="single_bug"):
        load_suite("nope")


def test_wilson():
    lo, hi = wilson(50, 100)
    assert abs(lo - 0.4038) < 1e-3 and abs(hi - 0.5962) < 1e-3
    assert wilson(0, 40)[0] == 0.0 and wilson(40, 40)[1] == 1.0


def _key(r):
    return (r.seed, r.reason, r.decisions, r.play_frames, tuple(sorted(r.events.items())))


def test_evaluation_plays_each_seed_once_and_does_not_depend_on_the_layout(tmp_path):
    suite = load_suite("single_bug", episodes=10)
    a = evaluate(StickyRandomPolicy(hold=8), suite, num_envs=3, workers=1, record=2, recordings_dir=tmp_path / "rec")
    b = evaluate(StickyRandomPolicy(hold=8), suite, num_envs=4, workers=2)
    assert [r.seed for r in a.results] == list(suite.seeds), "every seed once, in suite order"
    assert [_key(r) for r in a.results] == [_key(r) for r in b.results], "same results with another layout"
    s = a.summary
    assert s["episodes"] == 10 and sum(s["reasons"].values()) == 10
    assert s["success"]["count"] == sum(r.reason == "room_clear" for r in a.results)
    assert all(r.success == (r.reason == "room_clear") for r in a.results)
    assert len(a.recordings) == 2 and all(verify(p)["ok"] for p in a.recordings), "recordings replay"
    assert a.run["game"]["pinned"] and a.policy == {"name": "sticky", "hold": 8, "seed": 0}

    out = write_run(a, tmp_path / "out")
    rows = [json.loads(line) for line in (out / "episodes.jsonl").read_text().splitlines()]
    assert [r["seed"] for r in rows] == list(suite.seeds)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["suite"]["episodes"] == 10 and summary["summary"]["episodes"] == 10


def test_null_policy_never_clears_and_another_policy_seed_changes_random_play():
    suite = load_suite("single_bug", episodes=4)
    null = evaluate(NullPolicy(), suite, num_envs=4, workers=1)
    assert {r.reason for r in null.results} <= {"time_limit", "death"} and null.summary["success"]["count"] == 0
    u0 = evaluate(UniformRandomPolicy(seed=0), suite, num_envs=4, workers=1)
    u1 = evaluate(UniformRandomPolicy(seed=1), suite, num_envs=4, workers=1)
    assert [_key(r) for r in u0.results] != [_key(r) for r in u1.results]


def test_cli_eval(tmp_path):
    out = subprocess.run([sys.executable, "-m", "bota_agent.cli", "eval", "--episodes", "4", "--envs", "2",
                          "--policy", "null", "sticky:4", "--record", "1", "--out", str(tmp_path), "--json"],
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    lines = [json.loads(line) for line in out.stdout.splitlines()]
    assert [x["policy"]["name"] for x in lines] == ["null", "sticky"]
    for x in lines:
        run_dir = Path(x["out"])
        assert x["summary"]["episodes"] == 4 and run_dir.is_relative_to(tmp_path)
        assert (run_dir / "summary.json").is_file() and (run_dir / "episodes.jsonl").is_file()
        assert len(list((run_dir / "recordings").glob("*.json"))) == 1


def test_all_eval_suites_load_and_step():
    names = list_suites()
    assert {"single_bug", "bug_swarm", "mixed_room", "custom_arena", "ranged_enemies", "boss_monolith"} <= set(names)
    for name in names:
        suite = load_suite(name, episodes=2)
        run = evaluate(UniformRandomPolicy(seed=0), suite, num_envs=2, workers=1)
        assert run.summary["episodes"] == 2 and all(r.reason != "fault" for r in run.results)
        assert run.summary["seconds_played"] is not None
        assert "damage_dealt" in run.summary["per_episode_mean"]
