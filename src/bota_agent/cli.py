"""Command line: `bota-agent suites | eval`."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from .evaluate import evaluate, list_suites, load_suite, write_run
from .policy import make_policy


def _label(spec: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", spec)


def _pct(x: dict | None) -> str:
    if not x:
        return "-"
    lo, hi = x["ci95"]
    return f"{100 * x['rate']:5.1f} % [{100 * lo:4.1f}–{100 * hi:4.1f}]"


def cmd_suites(args: argparse.Namespace) -> int:
    for name, desc in list_suites().items():
        print(f"{name:20s} {desc}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    suite = load_suite(args.suite, episodes=args.episodes)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    base = Path(args.out) / suite.name / stamp
    rows = []
    for spec in args.policy:
        policy = make_policy(spec, seed=args.seed)
        out = base / _label(spec)
        last = [0.0]

        def progress(done: int, total: int, spec=spec, last=last) -> None:
            now = time.perf_counter()
            if now - last[0] > 1.0 or done == total:
                last[0] = now
                print(f"\r{spec:12s} {done:5d}/{total} episodes", end="", file=sys.stderr, flush=True)

        run = evaluate(policy, suite, num_envs=args.envs, workers=args.workers, record=args.record,
                       recordings_dir=out / "recordings", progress=progress, frame_skip=args.frame_skip)
        print(file=sys.stderr)
        write_run(run, out)
        s = run.summary
        rows.append((spec, s, run.seconds))
        if args.json:
            print(json.dumps({"policy": run.policy, "summary": s, "seconds": run.seconds, "out": str(out)}))

    if not args.json:
        print(f"\nsuite {suite.name}: {len(suite.seeds)} episodes, seeds {suite.seeds[0]} … {suite.seeds[-1]}, "
              f"success = {', '.join(suite.success) or 'not defined'}")
        print(f"{'policy':12s} {'success (95 % CI)':24s} {'death':24s} {'time limit':24s} {'s to success (median)':>22s} "
              f"{'damage/ep':>10s} {'secs':>6s}")
        for spec, s, secs in rows:
            med = f"{s['seconds_to_success']['median']:.1f}" if s["seconds_to_success"] else "-"
            print(f"{spec:12s} {_pct(s['success']):24s} {_pct(s['death']):24s} {_pct(s['time_limit']):24s} {med:>22s} "
                  f"{s['per_episode_mean']['damage_taken']:10.2f} {secs:6.1f}")
        print(f"\nresults: {base}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bota-agent", description="Policies and evaluation for The Binding of the Agent")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("suites", help="list evaluation suites (evals/*.json)")
    p.set_defaults(fn=cmd_suites)

    p = sub.add_parser("eval", help="run policies on an evaluation suite and compare them")
    p.add_argument("--suite", default="single_bug", help="suite name in evals/ or path to a JSON file")
    p.add_argument("--policy", nargs="+", default=["null", "uniform", "sticky:8"],
                   help="policies to evaluate: null, uniform, sticky[:hold] (default: all three baselines)")
    p.add_argument("--episodes", type=int, default=None, help="only the first N seeds of the suite")
    p.add_argument("--envs", type=int, default=32)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--frame-skip", type=int, default=4)
    p.add_argument("--seed", type=int, default=0, help="seed of the policies' own randomness")
    p.add_argument("--record", type=int, default=5, help="save recordings of the first N seeds (0 = none)")
    p.add_argument("--out", default="runs/eval", help="results go to <out>/<suite>/<time>/<policy>/")
    p.add_argument("--json", action="store_true", help="one JSON line per policy instead of the table")
    p.set_defaults(fn=cmd_eval)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
