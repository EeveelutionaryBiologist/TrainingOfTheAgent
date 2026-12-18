"""Command line: `bota-agent suites | eval | train`."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm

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
    cortex_opts: dict[str, Any] = {}
    if getattr(args, "cortex_registry", None):
        cortex_opts["registry_path"] = args.cortex_registry
    if getattr(args, "cortex_strict", False):
        cortex_opts["strict_allowlist"] = True
    if getattr(args, "cortex_base_url", None):
        cortex_opts["base_url"] = args.cortex_base_url
    if getattr(args, "cortex_think", "auto") != "auto":
        cortex_opts["think"] = args.cortex_think == "on"
    if getattr(args, "cortex_history", None) is not None:
        cortex_opts["history_turns"] = args.cortex_history
    if getattr(args, "cortex_no_notes", False):
        cortex_opts["include_notes"] = False
    if getattr(args, "cortex_room_map", None):
        cortex_opts["room_map_mode"] = args.cortex_room_map
    if getattr(args, "cerebellum_device", None):
        cortex_opts["device"] = args.cerebellum_device

    rows = []
    for spec in args.policy:
        policy = make_policy(spec, seed=args.seed, cortex_options=cortex_opts or None)
        out = base / _label(spec)
        bar = tqdm(
            total=len(suite.seeds),
            desc=spec,
            unit="ep",
            leave=False,
            dynamic_ncols=True,
            disable=True if args.no_progress else None,
        )

        def progress(done: int, _total: int, bar=bar) -> None:
            delta = done - bar.n
            if delta > 0:
                bar.update(delta)

        eval_kw: dict[str, Any] = {"frame_skip": args.frame_skip}
        if args.obs is not None:
            eval_kw["obs"] = args.obs
        try:
            run = evaluate(
                policy, suite, num_envs=args.envs, workers=args.workers, record=args.record,
                recordings_dir=out / "recordings", progress=progress if not bar.disable else None,
                **eval_kw,
            )
        finally:
            bar.close()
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


def cmd_train(args: argparse.Namespace) -> int:
    from .config import build_train_configs
    from .ppo import train_ppo

    ns = vars(args)
    ppo_map = {
        "task": "task",
        "envs": "num_envs",
        "workers": "workers",
        "frame_skip": "frame_skip",
        "seed": "seed",
        "total_decisions": "total_decisions",
        "rollout_steps": "rollout_steps",
        "seq_len": "seq_len",
        "minibatches": "num_minibatches",
        "epochs": "update_epochs",
        "gamma": "gamma",
        "gae_lambda": "gae_lambda",
        "lr": "lr",
        "lr_end": "lr_end",
        "ent_coef": "ent_coef",
        "ent_coef_end": "ent_coef_end",
        "out": "out_dir",
        "name": "run_name",
        "save_every": "save_every_updates",
        "eval_every": "eval_every_updates",
        "eval_suites": "eval_suites",
        "eval_episodes": "eval_episodes",
        "eval_final_episodes": "eval_final_episodes",
        "eval_record": "eval_record",
        "eval_det": "eval_deterministic",
        "init": "init_weights",
        "resume": "resume",
    }
    ppo_overrides: dict[str, Any] = {dst: ns[src] for src, dst in ppo_map.items() if src in ns}
    if ns.get("no_progress"):
        ppo_overrides["progress_bar"] = False

    model_overrides: dict[str, Any] = {}
    if "core" in ns:
        model_overrides["core"] = ns["core"]
    if ns.get("self_attn"):
        model_overrides["use_self_attn"] = True
    if ns.get("use_items"):
        model_overrides["use_items"] = True
    if ns.get("no_fair_mask"):
        model_overrides["fair_action_mask"] = False

    ppo_cfg, model_cfg, reward_cfg, model_explicit = build_train_configs(
        config_path=ns.get("config"),
        ppo_overrides=ppo_overrides,
        model_overrides=model_overrides,
    )
    # When warm-starting/resuming without explicit model overrides, let `train_ppo` inherit `model_cfg` from checkpoint.
    pass_model_cfg = model_cfg if (model_explicit or not (ppo_cfg.init_weights or ppo_cfg.resume)) else None
    run_dir = train_ppo(ppo_cfg=ppo_cfg, model_cfg=pass_model_cfg, reward_cfg=reward_cfg)
    print(f"\ntraining finished: {run_dir}")
    return 0


def cmd_cortex(args: argparse.Namespace) -> int:
    from .llm_cortex import OllamaClient, load_cortex_registry, resolve_cortex_model

    if args.cortex_cmd == "list":
        reg = load_cortex_registry(args.registry)
        print(f"Cortex registry: {reg.get('path', '(default)')}")
        print(f"Defaults: cerebellum_device={reg['defaults'].get('cerebellum_device', 'cpu')}, "
              f"think={reg['defaults'].get('think')}, num_ctx={reg['defaults'].get('num_ctx')}")
        print("\nAllow-listed presets:")
        for name, meta in reg["models"].items():
            target = meta.get("gguf_path") or meta.get("ollama_model") or "-"
            pats = ", ".join(meta.get("gguf_filename_patterns") or [])
            print(f"  {name:18s} -> {target:26s}  gguf=[{pats}]")
            if meta.get("notes"):
                print(f"                     {meta['notes']}")
        client = OllamaClient(args.base_url or reg["defaults"].get("base_url"))
        if client.is_alive():
            pulled = client.list_models()
            print(f"\nLive Ollama ({client.base_url}): {len(pulled)} model(s) pulled")
            for m in pulled:
                print(f"  - {m}")
        else:
            print(f"\nLive Ollama ({client.base_url}): not reachable (start with `ollama serve`)")
        return 0

    if args.cortex_cmd == "import":
        res = resolve_cortex_model(
            args.gguf,
            registry_path=args.registry,
            strict_allowlist=args.strict,
            overrides={"base_url": args.base_url} if args.base_url else None,
            register_gguf=True,
        )
        print(f"Registered GGUF -> Ollama tag: {res.config.model} (preset={res.preset or 'custom'})")
        return 0

    return 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bota-agent", description="Policies and evaluation for The Binding of the Agent")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("suites", help="list evaluation suites (evals/*.json)")
    p.set_defaults(fn=cmd_suites)

    p = sub.add_parser("eval", help="run policies on an evaluation suite and compare them")
    p.add_argument("--suite", default="single_bug", help="suite name in evals/ or path to a JSON file")
    p.add_argument("--policy", nargs="+", default=["null", "uniform", "sticky:8"],
                   help="policies: null, uniform, sticky[:hold], untrained[:core], ckpt:<path>[:det], two_layer:<path>[:det], ollama:<ckpt>:<preset|tag|path.gguf>[:det]")
    p.add_argument("--cortex-registry", default=None, help="path to cortex_models.yaml allow-list registry")
    p.add_argument("--cortex-strict", action="store_true", help="require ollama tags / .gguf files to match the allow-list")
    p.add_argument("--cortex-think", choices=("auto", "on", "off"), default="auto", help="override Ollama `think` mode for LLM Cortex")
    p.add_argument("--cortex-history", type=int, default=None, help="rolling multi-turn chat window turns (0 = stateless)")
    p.add_argument("--cortex-no-notes", action="store_true", help="disable LLM strategy scratchpad (`notes`)")
    p.add_argument("--cortex-room-map", choices=("always", "on_stall", "never"), default=None, help="control 9x15 ASCII room map inclusion")
    p.add_argument("--cortex-base-url", default=None, help="override Ollama server URL (default: $OLLAMA_HOST or http://localhost:11434)")
    p.add_argument("--cerebellum-device", default=None, help="override Cerebellum device for ollama policies (default: cpu from registry)")
    p.add_argument("--episodes", type=int, default=None, help="only the first N seeds of the suite")
    p.add_argument("--envs", type=int, default=32)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--frame-skip", type=int, default=4)
    p.add_argument("--obs", default=None, help="observation mode (default: suite setting or v5; use 'none' for unreviewed baselines)")
    p.add_argument("--seed", type=int, default=0, help="seed of the policies' own randomness")
    p.add_argument("--record", type=int, default=5, help="save recordings of the first N seeds (0 = none)")
    p.add_argument("--out", default="runs/eval", help="results go to <out>/<suite>/<time>/<policy>/")
    p.add_argument("--no-progress", action="store_true", help="disable tqdm progress bar")
    p.add_argument("--json", action="store_true", help="one JSON line per policy instead of the table")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser(
        "train",
        help="train ControlNet with recurrent PPO (supports --config <yaml> and --init <ckpt.pt>)",
        argument_default=argparse.SUPPRESS,
    )
    p.add_argument("--config", "-c", help="YAML run/curriculum config file (CLI flags override YAML values)")
    p.add_argument("--init", help="checkpoint .pt for weights-only warm start (fresh optimizer & schedule)")
    p.add_argument("--resume", help="checkpoint .pt to resume an interrupted run (restores optimizer & update)")
    p.add_argument("--task", help="training task: single_bug, goal0_mix, goal0c_mix, or a scenario name (default: single_bug)")
    p.add_argument("--core", choices=("gru", "mlp"), help="policy core architecture (default: gru)")
    p.add_argument("--self-attn", action="store_true", help="enable entity self-attention layer")
    p.add_argument("--use-items", action="store_true", help="include passive items list in SelfEncoder")
    p.add_argument("--no-fair-mask", action="store_true", help="disable fair HUD-based push/active action masking")
    p.add_argument("--envs", type=int, help="parallel environments (default: 112)")
    p.add_argument("--workers", type=int, help="Node workers (default: 14, leaves >=1 core free on 16C)")
    p.add_argument("--frame-skip", type=int, help="sim frames per decision (default: 4)")
    p.add_argument("--seed", type=int, help="RNG seed (default: 0)")
    p.add_argument("--total-decisions", type=int, help="total valid agent decisions (default: 500000)")
    p.add_argument("--rollout-steps", type=int, help="decisions per env per update (default: 128)")
    p.add_argument("--seq-len", type=int, help="truncated BPTT chunk length (default: 32)")
    p.add_argument("--minibatches", type=int, help="PPO minibatches per epoch (default: 8)")
    p.add_argument("--epochs", type=int, help="PPO epochs per update (default: 4)")
    p.add_argument("--gamma", type=float, help="discount factor (default: 0.996)")
    p.add_argument("--gae-lambda", type=float, help="GAE lambda (default: 0.95)")
    p.add_argument("--lr", type=float, help="initial Adam learning rate (default: 3e-4)")
    p.add_argument("--lr-end", type=float, help="final annealed learning rate (default: 5e-5)")
    p.add_argument("--ent-coef", type=float, help="initial entropy bonus coefficient (default: 0.015)")
    p.add_argument("--ent-coef-end", type=float, help="final annealed entropy coefficient (default: 0.005)")
    p.add_argument("--out", help="output root directory (default: runs/train)")
    p.add_argument("--name", help="run directory name")
    p.add_argument("--save-every", type=int, help="save checkpoint every N updates (default: 10)")
    p.add_argument("--eval-every", type=int, help="run periodic eval every N updates (default: 10)")
    p.add_argument("--eval-suites", nargs="*", help="eval suite names (default: single_bug)")
    p.add_argument("--eval-episodes", type=int, help="episodes per periodic eval (default: 200)")
    p.add_argument("--eval-final-episodes", type=int, help="episodes for final eval (default: full suite)")
    p.add_argument("--eval-record", type=int, help="replays to record per eval suite (default: 20)")
    p.add_argument("--eval-det", action="store_true", help="use deterministic (argmax) decoding during eval")
    p.add_argument("--no-progress", action="store_true", help="disable tqdm progress bars")
    p.set_defaults(fn=cmd_train)

    pc = sub.add_parser("cortex", help="inspect allow-listed Cortex LLM presets or import a local .gguf into Ollama")
    csub = pc.add_subparsers(dest="cortex_cmd", required=True)
    pcl = csub.add_parser("list", help="show allow-listed presets and live Ollama models")
    pcl.add_argument("--registry", default=None, help="path to cortex_models.yaml")
    pcl.add_argument("--base-url", default=None, help="Ollama server URL")
    pci = csub.add_parser("import", help="register a downloaded .gguf model file with Ollama")
    pci.add_argument("gguf", help="path to local .gguf file")
    pci.add_argument("--registry", default=None, help="path to cortex_models.yaml")
    pci.add_argument("--base-url", default=None, help="Ollama server URL")
    pci.add_argument("--strict", action="store_true", help="enforce filename match against allow-list")
    pc.set_defaults(fn=cmd_cortex)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
