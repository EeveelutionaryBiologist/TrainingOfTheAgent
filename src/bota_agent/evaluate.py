"""Evaluation: run a policy on a fixed list of seeds and summarise how it did (REQUIREMENTS R18–R21).

An evaluation suite (evals/<name>.json) names a scenario and a fixed list of seeds:

    {"description": "...", "scenario": "single_bug", "seed_prefix": "EVAL-SB-", "episodes": 1000,
     "success": ["room_clear"]}

gives the seeds EVAL-SB-0000 ... EVAL-SB-0999. Every policy plays exactly these floors, one episode each, so
results can be compared seed by seed. Training draws seeds of A-Z and 0-9 only (bota_harness.random_seed), so a
seed with "-" in it never turns up in training.

Episodes are independent of how they are spread over environments and workers: the harness guarantees it for
the game, and policies seed their randomness per episode from the scenario seed. The same policy on the same
suite therefore gives the same results with any number of environments.
"""
from __future__ import annotations

import json
import math
import os
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from bota_harness import BotaVecEnv, EpisodeResult, Task, load_scenario, save_transcript
from bota_harness.scenario import to_dict

from .policy import Policy

_PKG = Path(__file__).resolve().parent


def suite_dir() -> Path:
    """Folder of evaluation suites: $BOTA_EVALS, the copy inside an installed wheel, or the repo's evals/."""
    override = os.environ.get("BOTA_EVALS")
    candidates = [Path(override)] if override else [_PKG / "_evals", _PKG.parents[1] / "evals"]
    for c in candidates:
        if c.is_dir():
            return c
    return candidates[-1]


@dataclass(frozen=True)
class Suite:
    name: str
    description: str
    scenario: dict[str, Any]          # without seed
    seeds: tuple[str, ...]
    success: tuple[str, ...]          # end reasons that count as success
    obs: str | None = None            # optional override (e.g. "none" for unreviewed baseline suites)

    def describe(self) -> dict[str, Any]:
        out = {"name": self.name, "description": self.description, "scenario": self.scenario,
               "episodes": len(self.seeds), "first_seed": self.seeds[0], "last_seed": self.seeds[-1],
               "success": list(self.success)}
        if self.obs is not None:
            out["obs"] = self.obs
        return out


def load_suite(name_or_path: str | os.PathLike, episodes: int | None = None) -> Suite:
    """A suite by name (evals/<name>.json) or path. `episodes` keeps only the first n seeds (for quick runs)."""
    path = Path(name_or_path)
    if path.suffix != ".json" and len(path.parts) == 1:
        path = suite_dir() / f"{name_or_path}.json"
    if not path.is_file():
        known = ", ".join(sorted(p.stem for p in suite_dir().glob("*.json"))) or "none"
        raise FileNotFoundError(f"no evaluation suite {path} (suites: {known})")
    spec = json.loads(path.read_text(encoding="utf-8"))
    scenario = spec["scenario"]
    scenario = load_scenario(scenario) if isinstance(scenario, str) else to_dict(scenario)
    if scenario.get("seed"):
        raise ValueError(f"{path}: the suite's scenario must not fix a seed; the suite provides the seeds")
    if "seeds" in spec:
        seeds = [str(s).upper() for s in spec["seeds"]]
    else:
        seeds = [f"{spec['seed_prefix']}{k:04d}".upper() for k in range(int(spec["episodes"]))]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"{path}: seeds must be unique")
    if episodes is not None:
        seeds = seeds[:int(episodes)]
    return Suite(name=path.stem, description=spec.get("description", ""), scenario=scenario, seeds=tuple(seeds),
                 success=tuple(spec.get("success", ())), obs=spec.get("obs"))


def list_suites() -> dict[str, str]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8")).get("description", "") for p in sorted(suite_dir().glob("*.json"))}


class _SeedQueue(Task):
    """Hands out the suite's seeds one per new episode; afterwards filler episodes, whose results are dropped."""

    name = "evaluation"

    def __init__(self, suite: Suite):
        self.suite = suite
        self.queue = deque(suite.seeds)
        self.fillers = 0

    def scenario(self, rng, env_index, episode_index):
        if self.queue:
            seed = self.queue.popleft()
        else:
            self.fillers += 1
            seed = f"FILLER-{self.fillers}"
        return dict(self.suite.scenario, seed=seed)

    def success(self, episode: EpisodeResult) -> bool | None:
        return episode.reason in self.suite.success if self.suite.success else None

    def describe(self):
        return {"name": f"eval:{self.suite.name}", "version": 1}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson score interval for a proportion k / n."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def summarize(results: Sequence[EpisodeResult], suite: Suite) -> dict[str, Any]:
    n = len(results)
    reasons: dict[str, int] = {}
    for r in results:
        reasons[r.reason] = reasons.get(r.reason, 0) + 1
    rate = lambda k: {"count": k, "rate": k / n if n else 0.0, "ci95": list(wilson(k, n))}
    wins = [r for r in results if r.success]
    secs = np.array([r.play_frames / 60 for r in wins]) if wins else np.zeros(0)
    all_secs = np.array([r.play_frames / 60 for r in results]) if n else np.zeros(0)
    ev = lambda name: float(np.mean([r.events.get(name, 0.0) for r in results])) if n else 0.0
    return {
        "episodes": n,
        "success": rate(len(wins)) if suite.success else None,
        "death": rate(reasons.get("death", 0)),
        "time_limit": rate(reasons.get("time_limit", 0)),
        "reasons": dict(sorted(reasons.items())),
        "seconds_to_success": ({"median": float(np.median(secs)), "p25": float(np.percentile(secs, 25)),
                                "p75": float(np.percentile(secs, 75))} if len(secs) else None),
        "seconds_played": ({"mean": float(np.mean(all_secs)), "median": float(np.median(all_secs)),
                            "p25": float(np.percentile(all_secs, 25)),
                            "p75": float(np.percentile(all_secs, 75))} if len(all_secs) else None),
        "per_episode_mean": {name: ev(name) for name in ("damage_taken", "damage_dealt", "kills", "boss_kills",
                                                         "shots", "pushes", "actives", "denied", "secrets")},
        "decisions_mean": float(np.mean([r.decisions for r in results])) if n else 0.0,
    }


@dataclass
class EvalRun:
    policy: dict[str, Any]
    suite: dict[str, Any]
    summary: dict[str, Any]
    results: list[EpisodeResult]        # in suite seed order
    run: dict[str, Any]                 # env.describe(): game, harness, observation, ... (R16)
    seconds: float
    recordings: list[str]
    metrics: dict[str, Any] | None = None
    decision_log: list[dict[str, Any]] | None = None


def evaluate(policy: Policy, suite: Suite, *, num_envs: int = 32, workers: int | None = None, record: int = 0,
             recordings_dir: str | os.PathLike | None = None, progress: Callable[[int, int], None] | None = None,
             **env_kwargs: Any) -> EvalRun:
    """Run `policy` once on every seed of `suite`.

    record: save the recordings of the first `record` seeds of the suite to `recordings_dir` (watch them with
    `bota-harness view`). Extra keyword arguments go to BotaVecEnv (e.g. frame_skip, obs).
    """
    num_envs = max(1, min(int(num_envs), len(suite.seeds)))
    to_record = set(suite.seeds[:max(0, int(record))])
    if to_record and recordings_dir is None:
        raise ValueError("record > 0 needs recordings_dir")
    if "obs" not in env_kwargs and suite.obs is not None:
        env_kwargs["obs"] = suite.obs
    task = _SeedQueue(suite)
    env = BotaVecEnv(num_envs, task, workers=workers, record=bool(to_record), **env_kwargs)
    pending = set(suite.seeds)
    found: dict[str, EpisodeResult] = {}
    saved: list[str] = []
    t0 = time.perf_counter()
    try:
        obs, reset_info = env.reset(seed=0)
        state = policy.initial_state(num_envs)
        state = policy.reset(state, np.ones(num_envs, dtype=bool), [sc["seed"] for sc in env.scenarios])
        if "frames" in reset_info:
            policy.observe_frames(state, reset_info["frames"])
        while pending:
            actions, state = policy.act(obs, state)
            obs, _, _, _, info = env.step(actions)
            if "_result" in info:
                for i in np.flatnonzero(info["_result"]):
                    res = info["result"][i]
                    if res.seed not in pending:
                        continue                          # a filler episode
                    pending.discard(res.seed)
                    found[res.seed] = res
                    if res.seed in to_record:
                        tr = env.transcript(i)
                        tel = policy.episode_telemetry(state, int(i))
                        if tel is not None:
                            start_f = int(tr.get("startFrame", 0))
                            if start_f > 0 and isinstance(tel.get("events"), list):
                                for ev in tel["events"]:
                                    if "frame" in ev:
                                        ev["frame"] = int(ev["frame"]) + start_f
                            tr["telemetry"] = tel
                        saved.append(str(save_transcript(tr, Path(recordings_dir) / f"{res.seed}.json")))
                if progress:
                    progress(len(found), len(suite.seeds))
            reset = info["reset"]
            if reset.any():
                state = policy.reset(state, reset, [sc["seed"] if sc else None for sc in env.scenarios])
            if "frames" in info:
                policy.observe_frames(state, info["frames"])
        run = env.describe()
        policy_metrics = policy.metrics(state)
        policy_decisions = policy.decision_log(state)
    finally:
        env.close()
    results = [found[s] for s in suite.seeds]
    return EvalRun(policy=policy.describe(), suite=suite.describe(), summary=summarize(results, suite),
                   results=results, run=run, seconds=time.perf_counter() - t0, recordings=sorted(saved),
                   metrics=policy_metrics, decision_log=policy_decisions)


def write_run(run: EvalRun, out_dir: str | os.PathLike) -> Path:
    """summary.json, episodes.jsonl, and (for two-layer policies) cortex_decisions.jsonl."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "policy": run.policy,
        "suite": run.suite,
        "summary": run.summary,
        "seconds": round(run.seconds, 2),
        "recordings": run.recordings,
        "run": run.run,
    }
    if run.metrics:
        summary["metrics"] = run.metrics
    if run.decision_log:
        decisions_path = out / "cortex_decisions.jsonl"
        with open(decisions_path, "w", encoding="utf-8") as f:
            for row in run.decision_log:
                f.write(json.dumps(row, default=str) + "\n")
        summary["cortex_decisions"] = str(decisions_path)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n", encoding="utf-8")
    with open(out / "episodes.jsonl", "w", encoding="utf-8") as f:
        for r in run.results:
            row = asdict(r)
            row.pop("scenario", None)               # the suite's scenario plus the seed
            f.write(json.dumps(row, default=str) + "\n")
    return out
