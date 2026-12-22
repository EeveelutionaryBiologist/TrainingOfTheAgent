"""Minimal YAML configuration loader for `bota-agent train` (`src/bota_agent/config.py`).

A YAML run/curriculum file may define any subset of:
  - Top-level shortcuts: `name`, `task`, `task_kwargs`, `init` / `init_weights`, `resume`, `seed`, `out_dir`
  - `ppo:`    fields of `PPOConfig` (plus short CLI aliases like `envs`, `epochs`, `minibatches`, `save_every`, `eval_every`)
  - `model:`  fields of `ModelConfig` (e.g. `core`, `use_self_attn`, `use_items`, `fair_action_mask`)
  - `reward:` fields of `RewardConfig` (e.g. `version`, `gamma`, `hp_potential`, `clear_bonus`, `damage_taken_penalty`)

Precedence is strictly: CLI flags > YAML config > dataclass defaults.
Unknown keys raise `ValueError` loudly so typos never silently fall back to defaults.
"""
from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Any, Mapping

import yaml

from .model import ModelConfig, load_obs_vocab
from .ppo import PPOConfig
from .tasks import RewardConfig

_PPO_ALIASES: dict[str, str] = {
    "name": "run_name",
    "envs": "num_envs",
    "minibatches": "num_minibatches",
    "epochs": "update_epochs",
    "save_every": "save_every_updates",
    "eval_every": "eval_every_updates",
    "eval_det": "eval_deterministic",
    "init": "init_weights",
    "out": "out_dir",
}

_TOP_LEVEL_TO_PPO: dict[str, str] = {
    "name": "run_name",
    "run_name": "run_name",
    "task": "task",
    "task_kwargs": "task_kwargs",
    "init": "init_weights",
    "init_weights": "init_weights",
    "resume": "resume",
    "seed": "seed",
    "out": "out_dir",
    "out_dir": "out_dir",
}

_SECTIONS = {"ppo", "model", "reward"}


def _valid_fields(cls: type) -> set[str]:
    return {f.name for f in fields(cls)}


def _normalize_ppo_dict(raw: Mapping[str, Any], source: str) -> dict[str, Any]:
    valid = _valid_fields(PPOConfig)
    out: dict[str, Any] = {}
    for k, v in raw.items():
        key = _PPO_ALIASES.get(k, k)
        if key not in valid:
            raise ValueError(f"Unknown PPO config key '{k}' in {source}")
        if key == "eval_suites" and v is not None:
            v = tuple(v)
        elif key == "task_kwargs" and v is not None:
            if not isinstance(v, Mapping):
                raise ValueError(f"'task_kwargs' in {source} must be a mapping")
            v = dict(v)
        out[key] = v
    return out


def _normalize_section(raw: Mapping[str, Any], cls: type, section: str, source: str) -> dict[str, Any]:
    valid = _valid_fields(cls)
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if k not in valid:
            raise ValueError(f"Unknown {section} config key '{k}' in {source}")
        out[k] = v
    return out


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Read a YAML config file and validate its top-level structure."""
    p = Path(path)
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, Mapping):
        raise ValueError(f"Config file {p} must contain a YAML mapping, got {type(data).__name__}")
    return dict(data)


def build_train_configs(
    *,
    config_path: str | Path | None = None,
    ppo_overrides: Mapping[str, Any] | None = None,
    model_overrides: Mapping[str, Any] | None = None,
    reward_overrides: Mapping[str, Any] | None = None,
    obs_id: str = "v6",
) -> tuple[PPOConfig, ModelConfig, RewardConfig, bool]:
    """Merge YAML config + CLI overrides into `(PPOConfig, ModelConfig, RewardConfig, model_explicit)`.

    `model_explicit` is True if any model architecture override was explicitly set in YAML or CLI; when False and
    `ppo_cfg.init_weights` / `ppo_cfg.resume` is set, `train_ppo()` can inherit the checkpoint's `model_cfg`.
    """
    ppo_kw: dict[str, Any] = {}
    model_kw: dict[str, Any] = {}
    reward_kw: dict[str, Any] = {}

    if config_path is not None:
        src = str(config_path)
        raw = load_yaml_config(config_path)
        for k, v in raw.items():
            if k in _SECTIONS:
                if v is None:
                    continue
                if not isinstance(v, Mapping):
                    raise ValueError(f"Section '{k}' in {src} must be a mapping")
                if k == "ppo":
                    ppo_kw.update(_normalize_ppo_dict(v, f"{src}:ppo"))
                elif k == "model":
                    model_kw.update(_normalize_section(v, ModelConfig, "model", f"{src}:model"))
                elif k == "reward":
                    reward_kw.update(_normalize_section(v, RewardConfig, "reward", f"{src}:reward"))
            elif k in _TOP_LEVEL_TO_PPO:
                target = _TOP_LEVEL_TO_PPO[k]
                if target == "task_kwargs" and v is not None:
                    if not isinstance(v, Mapping):
                        raise ValueError(f"'task_kwargs' in {src} must be a mapping")
                    v = dict(v)
                ppo_kw[target] = v
            else:
                raise ValueError(f"Unknown top-level config key '{k}' in {src}")

    if ppo_overrides:
        ppo_kw.update(_normalize_ppo_dict(ppo_overrides, "CLI"))
    if model_overrides:
        model_kw.update(_normalize_section(model_overrides, ModelConfig, "model", "CLI"))
    if reward_overrides:
        reward_kw.update(_normalize_section(reward_overrides, RewardConfig, "reward", "CLI"))

    # Keep reward.gamma and ppo.gamma aligned automatically if only one was specified.
    if "gamma" in ppo_kw and "gamma" not in reward_kw:
        reward_kw["gamma"] = ppo_kw["gamma"]
    elif "gamma" in reward_kw and "gamma" not in ppo_kw:
        ppo_kw["gamma"] = reward_kw["gamma"]

    # Default eval_envs to min(num_envs, 56) unless explicitly set
    if "eval_envs" not in ppo_kw and "num_envs" in ppo_kw:
        ppo_kw["eval_envs"] = min(int(ppo_kw["num_envs"]), 56)
    if "eval_workers" not in ppo_kw and "workers" in ppo_kw:
        ppo_kw["eval_workers"] = int(ppo_kw["workers"])

    ppo_cfg = PPOConfig(**ppo_kw)
    model_explicit = bool(model_kw)
    model_cfg = ModelConfig.from_vocab(load_obs_vocab(obs_id), **model_kw)
    reward_cfg = RewardConfig(**reward_kw)
    return ppo_cfg, model_cfg, reward_cfg, model_explicit
