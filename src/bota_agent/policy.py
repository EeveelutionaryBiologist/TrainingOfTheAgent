"""Policies: what turns observations into actions.

The interface is the one a trained model will implement, so the baselines exercise the same plumbing:

    state = policy.initial_state(n_envs)
    state = policy.reset(state, mask, episode_keys)    # at the start of episodes (all after env.reset,
                                                       # info["reset"] after each env.step)
    actions, state = policy.act(obs, state)            # obs: dict of (n_envs, ...) arrays
                                                       # actions: int64 array (n_envs, 4): move, shoot, push, active

`state` is per environment and opaque to the caller. A recurrent network keeps its hidden state there, a
baseline its random generator and current action. `episode_keys` identify each new episode (the evaluation
passes the scenario seed). Policies that sample derive their randomness from (policy seed, episode key), so an
episode plays out the same whichever environment, worker or batch it runs in.

Baselines (REQUIREMENTS R21, docs/USAGE.md):
    NullPolicy            always [0, 0, 0, 0]: stand still, never shoot
    UniformRandomPolicy   every head drawn uniformly at every decision
    StickyRandomPolicy    a new uniformly random input every `hold` decisions, held in between
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from bota_harness import ACTION_NVEC

NVEC = np.asarray(ACTION_NVEC, dtype=np.int64)   # [9, 5, 2, 2]
MOVE, SHOOT, PUSH, ACTIVE = range(4)


def episode_rng(policy_seed: int, key: Any) -> np.random.Generator:
    """Generator for one episode, from the policy's seed and the episode's key (e.g. the scenario seed)."""
    k = key if isinstance(key, (int, np.integer)) else zlib.crc32(str(key).encode())
    return np.random.default_rng([int(policy_seed) & 0xFFFFFFFF, int(k) & 0xFFFFFFFF])


class Policy:
    """Base class. Subclasses implement `act`; stateless policies can keep the default state handling."""

    name = "policy"

    def initial_state(self, n_envs: int) -> Any:
        return None

    def reset(self, state: Any, mask: np.ndarray, episode_keys: Sequence[Any]) -> Any:
        """Start new episodes for the environments in `mask`. `episode_keys[i]` identifies environment i's episode."""
        return state

    def act(self, obs: Mapping[str, np.ndarray], state: Any) -> tuple[np.ndarray, Any]:
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        """What identifies this policy in results (name and parameters)."""
        return {"name": self.name}

    def metrics(self, state: Any) -> dict[str, Any] | None:
        """Optional runtime telemetry collected during evaluation (e.g. Cortex call/latency stats)."""
        return None

    def decision_log(self, state: Any) -> list[dict[str, Any]] | None:
        """Optional per-decision Cortex log collected during evaluation (written to `cortex_decisions.jsonl`)."""
        return None

    def observe_frames(self, state: Any, frames: np.ndarray) -> None:
        """Optional hook giving the policy exact simulation frame numbers (`info['frames']`) for replay telemetry."""
        return None

    def episode_telemetry(self, state: Any, env_index: int) -> dict[str, Any] | None:
        """Optional frame-indexed agent telemetry dict to embed into a saved replay transcript."""
        return None


class NullPolicy(Policy):
    """Does nothing: no movement, no shots, no Force Push, no active item."""

    name = "null"

    def act(self, obs, state):
        n = len(next(iter(obs.values())))
        return np.zeros((n, 4), dtype=np.int64), state


@dataclass
class _RandomState:
    rngs: list[np.random.Generator | None]
    current: np.ndarray = field(default=None)    # (n, 4) action being held
    left: np.ndarray = field(default=None)       # (n,) decisions until a new draw


class UniformRandomPolicy(Policy):
    """Every head uniformly at random, independently at every decision.

    Note what that means in the game: movement jitters around a spot (the eight directions cancel out), and Force
    Push and the active item are pressed at half of all decisions, so pushes run out almost at once.
    """

    name = "uniform"

    def __init__(self, seed: int = 0):
        self.seed = int(seed)

    def initial_state(self, n_envs):
        return _RandomState(rngs=[None] * n_envs)

    def reset(self, state, mask, episode_keys):
        for i in np.flatnonzero(mask):
            state.rngs[i] = episode_rng(self.seed, episode_keys[i])
        return state

    def act(self, obs, state):
        _require_started(state)
        return np.stack([rng.integers(0, NVEC) for rng in state.rngs]), state

    def describe(self):
        return {"name": self.name, "seed": self.seed}


class StickyRandomPolicy(Policy):
    """A new uniformly random input every `hold` decisions (default 8, about half a second at frame-skip 4).

    Movement and shooting are held for the whole period, like keys held down. Force Push and the active item are
    taps: if the draw includes them, they are pressed once, at the first decision of the period.
    """

    name = "sticky"

    def __init__(self, hold: int = 8, seed: int = 0):
        if int(hold) < 1:
            raise ValueError("hold must be at least 1 decision")
        self.hold = int(hold)
        self.seed = int(seed)

    def initial_state(self, n_envs):
        return _RandomState(rngs=[None] * n_envs, current=np.zeros((n_envs, 4), dtype=np.int64),
                            left=np.zeros(n_envs, dtype=np.int64))

    def reset(self, state, mask, episode_keys):
        for i in np.flatnonzero(mask):
            state.rngs[i] = episode_rng(self.seed, episode_keys[i])
            state.left[i] = 0                     # draw a fresh input at the first decision
        return state

    def act(self, obs, state):
        _require_started(state)
        out = np.empty_like(state.current)
        for i, rng in enumerate(state.rngs):
            if state.left[i] == 0:
                state.current[i] = rng.integers(0, NVEC)
                state.left[i] = self.hold
                out[i] = state.current[i]         # taps only on the first decision of the period
            else:
                out[i, :2] = state.current[i, :2]
                out[i, 2:] = 0
            state.left[i] -= 1
        return out, state

    def describe(self):
        return {"name": self.name, "hold": self.hold, "seed": self.seed}


def _require_started(state: _RandomState) -> None:
    if any(r is None for r in state.rngs):
        raise RuntimeError("act() before reset(): start the episodes of all environments first")


BASELINES = {"null": NullPolicy, "uniform": UniformRandomPolicy, "sticky": StickyRandomPolicy}


def make_policy(spec: str, seed: int = 0, *, cortex_options: Mapping[str, Any] | None = None) -> Policy:
    """Build a policy from a short spec:
      - "null", "uniform", "sticky", "sticky:<hold>"
      - "untrained" | "untrained:gru" | "untrained:mlp" (append ":det" for argmax)
      - "ckpt:<path>[:det]"
      - "two_layer:<path>[:det]"
      - "ollama:<ckpt>:<preset|ollama_tag|path.gguf>[:det]"
    """
    name, _, arg = spec.partition(":")
    if name == "null" and not arg:
        return NullPolicy()
    if name == "uniform" and not arg:
        return UniformRandomPolicy(seed=seed)
    if name == "sticky":
        return StickyRandomPolicy(hold=int(arg) if arg else 8, seed=seed)
    if name == "untrained":
        import torch
        from .model import ControlNet, ModelConfig, TorchPolicy, load_obs_vocab
        parts = [p for p in arg.split(":") if p]
        det = "det" in parts
        core = "mlp" if "mlp" in parts else "gru"
        torch.manual_seed(int(seed))
        net = ControlNet(ModelConfig.from_vocab(load_obs_vocab("v8"), core=core))
        return TorchPolicy(net, deterministic=det, seed=seed, name=spec)
    if name == "ckpt" and arg:
        from .ppo import load_checkpoint_policy
        det = arg.endswith(":det")
        ckpt_path = arg[:-4] if det else arg
        return load_checkpoint_policy(ckpt_path, deterministic=det, seed=seed)
    if name == "two_layer" and arg:
        from .ppo import load_two_layer_policy
        det = arg.endswith(":det")
        ckpt_path = arg[:-4] if det else arg
        return load_two_layer_policy(ckpt_path, deterministic=det, seed=seed)
    if name == "ollama" and arg:
        from .ppo import load_llm_two_layer_policy
        det = arg.endswith(":det")
        rest = arg[:-4] if det else arg
        ckpt_path, sep, model_spec = rest.partition(":")
        if not sep or not ckpt_path or not model_spec:
            raise ValueError(
                f"ollama policy expects 'ollama:<ckpt>:<preset|tag|path.gguf>[:det]', got {spec!r}"
            )
        opts = dict(cortex_options or {})
        return load_llm_two_layer_policy(ckpt_path, model=model_spec, deterministic=det, seed=seed, **opts)
    raise ValueError(
        f"unknown policy {spec!r}; available: null, uniform, sticky[:hold], untrained[:gru|mlp][:det], "
        "ckpt:<path>[:det], two_layer:<path>[:det], ollama:<ckpt>:<preset|tag|path.gguf>[:det]"
    )
