"""Agent side of TrainingOfTheAgent: policies and their evaluation, on top of the environment harness
(`bota_harness`). Baselines and the evaluation runner for now; learned policies come later.

    from bota_agent import StickyRandomPolicy, evaluate, load_suite
    run = evaluate(StickyRandomPolicy(hold=8), load_suite("single_bug"))
    print(run.summary["success"])
"""
from .evaluate import EvalRun, Suite, evaluate, list_suites, load_suite, summarize, wilson, write_run
from .policy import (BASELINES, NullPolicy, Policy, StickyRandomPolicy, UniformRandomPolicy, episode_rng,
                     make_policy)

__all__ = [
    "Policy", "NullPolicy", "UniformRandomPolicy", "StickyRandomPolicy", "BASELINES", "make_policy", "episode_rng",
    "Suite", "EvalRun", "load_suite", "list_suites", "evaluate", "summarize", "wilson", "write_run",
]
