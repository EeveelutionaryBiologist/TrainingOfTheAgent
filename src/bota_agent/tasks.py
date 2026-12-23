"""Goal 0 training tasks and potential-based reward shaping (`src/bota_agent/tasks.py`).

Uses the harness's PRIVILEGED side channel (`step.events` and `step.probe`) strictly for reward computation
and scenario generation — never exposed to the policy observation (REQUIREMENTS §3.3).

Reward shaping (Goal0Reward v1, see `docs/LAB_NOTEBOOK.md`):
  - Shifted HP potential:  Phi(s) = hp_potential * (1 - remaining_enemy_hp / initial_room_hp)
    Paid via Ng et al. (1999) difference: r_shape = gamma * Phi(s') - Phi(s).
    Shifting Phi to start at 0 (not -1) preserves exact anti-farming invariance while eliminating both the
    discounted hiding subsidy and any accidental death bonus.
  - Room clear / boss kill: +clear_bonus (+3.0) + clean_hp_bonus (+1.2) * (health / max_health)
  - Damage taken:           -damage_taken_penalty (-0.4) per half-heart lost
  - Death:                  -death_penalty (-4.0) flat (so low-HP death is still strictly worse than hiding)
  - Time penalty:           -time_penalty (-0.001) per decision (timeout handled as truncation in PPO)
  - Kill bonus:             0.0 by default (prevents spawner farming)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import heapq
from typing import Any, Mapping, Sequence

import numpy as np

from bota_harness import EpisodeResult, Player, Scenario, StepData, Task, TestRoom, load_scenario

from .intent import (
    DOOR_TARGET_XY,
    GRID_COLS,
    GRID_ROWS,
    INTENT_DIM,
    Intent,
    IntentMode,
    TILE_PX,
    encode_geodesic_grid_np,
    encode_intent_batch_np,
    encode_intent_grid_np,
    shortest_path_field,
)

# Reviewed obs_v3 room layouts grouped by difficulty (all use only floor/wall/rock/block/pit/spikes/prop).
LIGHT_LAYOUTS = ("empty", "four_rocks", "pillars", "scatter", "arena_corners")
SPECIAL_LAYOUTS = ("empty", "special_pillars", "special_corner_rocks", "special_corner_pits")
OBSTACLE_LAYOUTS = (
    "four_rocks", "pillars", "center_block", "rock_clusters", "rock_ring",
    "bunkers", "twin_walls", "checker", "vault", "generated",
)
HAZARD_LAYOUTS = (
    "pillars", "rocks_and_spikes", "pit_lanes", "pit_cross", "pit_moat",
    "big_pit", "pit_island", "snake_pits", "corner_pits",
    "spike_strips", "spike_cross", "spike_lanes", "block_maze",
    "plus_corridors", "rock_bands", "zigzag_blocks",
)
CUSTOM_ARENA_ROWS = (
    ".....r.r.....",
    ".e.........e.",
    "..pp.....pp..",
    ".....sss.....",
    "..pp.....pp..",
    ".e.........e.",
    ".....r.r.....",
)
MAZE_NAV_LAYOUTS = (
    "bunkers", "vault", "block_maze", "twin_walls", "plus_corridors",
    "rock_bands", "zigzag_blocks", "pit_cross", "pit_moat", "pit_island",
    "snake_pits", "rock_ring", "pit_lanes", "generated",
)
ACTIVE_ITEMS = (
    "regenerate_response", "stop_generating", "rm_rf", "compact", "ctrl_z",
)
FLOOR1_PASSIVES = (
    "cold_brew", "extra_gpu", "mech_keyboard", "stack_overflow",
    "context_window", "prompt_caching", "tab_completion", "monorepo",
    "chain_of_thought", "confident_hallucination", "linter", "dark_mode",
    "rubber_duck", "unit_tests",
)
FLOOR2_ENEMIES = (
    "merge_conflict", "zombie_process", "graphics_glitch", "stack_trace",
    "race_condition", "jira_ticket", "deprecation_warning",
    "flaky_test", "spaghetti_code", "bug", "null_pointer", "memory_leak",
)
FLOOR2_ENEMY_WEIGHTS = np.asarray(
    [0.14, 0.14, 0.12, 0.14, 0.08, 0.08, 0.08, 0.06, 0.06, 0.04, 0.03, 0.03], dtype=np.float64
)
FLOOR2_ENEMY_WEIGHTS /= FLOOR2_ENEMY_WEIGHTS.sum()

FLOOR3_ENEMIES = (
    "cherry_pick", "stale_branch", "detached_head", "merge_conflict",
    "graphics_glitch", "race_condition", "deprecation_warning", "jira_ticket",
    "flaky_test", "spaghetti_code", "bug", "null_pointer", "memory_leak",
)
FLOOR3_ENEMY_WEIGHTS = np.asarray(
    [0.18, 0.16, 0.15, 0.11, 0.07, 0.06, 0.06, 0.05, 0.04, 0.04, 0.03, 0.03, 0.02], dtype=np.float64
)
FLOOR3_ENEMY_WEIGHTS /= FLOOR3_ENEMY_WEIGHTS.sum()

FLOOR4_ENEMIES = (
    "scope_creep", "honeypot", "rolling_release", "memory_leak", "race_condition",
    "zombie_process", "graphics_glitch", "merge_conflict", "deprecation_warning",
    "flaky_test", "spaghetti_code", "bug", "null_pointer",
)
FLOOR4_ENEMY_WEIGHTS = np.asarray(
    [0.20, 0.20, 0.22, 0.07, 0.06, 0.06, 0.04, 0.04, 0.03, 0.02, 0.02, 0.02, 0.02], dtype=np.float64
)
FLOOR4_ENEMY_WEIGHTS /= FLOOR4_ENEMY_WEIGHTS.sum()

FLOOR5_ENEMIES = (
    "rate_limiter", "port_scanner", "trojan", "race_condition", "null_pointer",
    "flaky_test", "graphics_glitch", "merge_conflict", "jira_ticket",
    "deprecation_warning", "spaghetti_code", "zombie_process", "scope_creep",
)
FLOOR5_ENEMY_WEIGHTS = np.asarray(
    [0.24, 0.24, 0.12, 0.07, 0.06, 0.06, 0.05, 0.04, 0.03, 0.03, 0.02, 0.02, 0.02], dtype=np.float64
)
FLOOR5_ENEMY_WEIGHTS /= FLOOR5_ENEMY_WEIGHTS.sum()

BOSS_ROOM_POINTS = ((480.0, 224.0), (480.0, 352.0))  # boss pedestal & trapdoor coordinates
DOORS = ("up", "right", "down", "left")


@dataclass(frozen=True)
class RewardConfig:
    """Versioned Goal 0 / Goal 1 reward parameters (recorded with every training run and checkpoint)."""

    version: int = 1
    gamma: float = 0.996                  # must match PPO gamma for exact potential-based invariance
    hp_potential: float = 1.0             # total normalized HP shaping across a normal room
    boss_hp_potential: float | None = None  # optional override for boss rooms (probe.boss_hp_max > 0); None = hp_potential
    kill_bonus: float = 0.0               # 0.0 prevents spawner farming
    clear_bonus: float = 3.0              # terminal win bonus on room_clear / boss_kill
    clean_hp_bonus: float = 1.2           # scaled by clamp(health / max_health, 0, 1) on win (= +0.2/half-heart at 6 HP)
    hitless_bonus: float = 0.0            # extra terminal bonus on room_clear / boss_kill with 0 damage taken in episode
    damage_taken_penalty: float = 0.4     # per half-heart lost
    denied_penalty: float = 0.0           # penalty per refused action (`events.denied`, e.g. uncharged active / 0 pushes)
    death_penalty: float = 4.0            # flat death penalty
    timeout_penalty: float = 0.0          # optional terminal penalty on time_limit (0.0 = truncated bootstrap)
    time_penalty: float = 0.001           # per decision (~-0.9 over a 60 s timeout)
    boss_time_penalty: float | None = None  # optional per-decision override in boss rooms (breaks long-horizon timeout camping)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BaseCombatTask(Task):
    """Stateful potential-based combat reward shared by Goal 0 training tasks."""

    name = "goal0_base"
    version = 1
    needs_probe = True

    def __init__(self, reward_cfg: RewardConfig | None = None):
        self.reward_cfg = reward_cfg or RewardConfig()
        self.version = self.reward_cfg.version
        self._init_hp: np.ndarray | None = None
        self._prev_phi: np.ndarray | None = None
        self._pot_scale: np.ndarray | None = None
        self._ep_damage: np.ndarray | None = None

    def _ensure_buffers(self, n: int) -> None:
        if self._init_hp is None or len(self._init_hp) != n:
            self._init_hp = np.ones(n, dtype=np.float64)
            self._prev_phi = np.zeros(n, dtype=np.float64)
            self._pot_scale = np.full(n, float(self.reward_cfg.hp_potential), dtype=np.float64)
            self._ep_damage = np.zeros(n, dtype=np.float64)

    def _scale_for_boss_max(self, boss_hp_max: np.ndarray | None, n: int) -> np.ndarray:
        rc = self.reward_cfg
        base = float(rc.hp_potential)
        if rc.boss_hp_potential is None or boss_hp_max is None:
            return np.full(n, base, dtype=np.float64)
        return np.where(boss_hp_max > 0.0, float(rc.boss_hp_potential), base)

    def on_reset(self, probe: np.ndarray, probe_names: Sequence[str], mask: np.ndarray | None = None) -> None:
        """Record initial room enemy HP (and boss potential scale) right after `env.reset()`."""
        names = list(probe_names)
        idx_hp = names.index("enemy_hp")
        idx_boss = names.index("boss_hp_max") if "boss_hp_max" in names else None
        n = len(probe)
        self._ensure_buffers(n)
        assert self._init_hp is not None and self._prev_phi is not None and self._pot_scale is not None
        assert self._ep_damage is not None
        m = np.ones(n, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        self._init_hp[m] = np.maximum(probe[m, idx_hp].astype(np.float64), 1.0)
        self._prev_phi[m] = 0.0
        self._ep_damage[m] = 0.0
        boss_col = probe[m, idx_boss].astype(np.float64) if idx_boss is not None else None
        self._pot_scale[m] = self._scale_for_boss_max(boss_col, int(m.sum()))

    def reward(self, step: StepData) -> np.ndarray:
        assert step.probe is not None, "BaseCombatTask requires probe=True (needs_probe=True)"
        rc = self.reward_cfg
        enemy_hp = step.probe.enemy_hp.astype(np.float64)
        try:
            boss_hp_max: np.ndarray | None = step.probe.boss_hp_max.astype(np.float64)
        except AttributeError:
            boss_hp_max = None
        n = len(enemy_hp)
        first_call = self._init_hp is None or len(self._init_hp) != n
        self._ensure_buffers(n)
        assert self._init_hp is not None and self._prev_phi is not None and self._pot_scale is not None
        assert self._ep_damage is not None

        if first_call:
            # Fallback if caller stepped without calling on_reset(): reconstruct initial HP from step 0.
            self._init_hp[:] = np.maximum(enemy_hp + step.events.damage_dealt.astype(np.float64), 1.0)
            self._prev_phi[:] = 0.0
            self._ep_damage[:] = 0.0
            self._pot_scale[:] = self._scale_for_boss_max(boss_hp_max, n)

        # Environments that just autoreset on this step start a fresh episode with reward 0.
        reset = step.reset
        if reset.any():
            self._init_hp[reset] = np.maximum(enemy_hp[reset], 1.0)
            self._prev_phi[reset] = 0.0
            self._ep_damage[reset] = 0.0
            b_reset = boss_hp_max[reset] if boss_hp_max is not None else None
            self._pot_scale[reset] = self._scale_for_boss_max(b_reset, int(reset.sum()))

        # Active (non-reset) transitions: shifted potential Phi(s) = scale * (1 - enemy_hp / init_hp).
        active = ~reset
        dmg_taken = step.events.damage_taken.astype(np.float64)
        self._ep_damage[active] += dmg_taken[active]

        curr_phi = self._pot_scale * (1.0 - enemy_hp / self._init_hp)
        r_shape = rc.gamma * curr_phi - self._prev_phi

        wins = step.ended("room_clear") | step.ended("boss_kill")
        deaths = step.ended("death")
        timeouts = step.ended("time_limit")
        hitless_wins = wins & (self._ep_damage <= 0.0)

        hp = step.probe.health.astype(np.float64)
        max_hp = np.maximum(step.probe.max_health.astype(np.float64), 1.0)
        hp_frac = np.clip(hp / max_hp, 0.0, 1.0)
        denied = (
            step.events.denied.astype(np.float64)
            if rc.denied_penalty != 0.0 and "denied" in step.events
            else 0.0
        )

        step_time_pen = (
            np.where(boss_hp_max > 0.0, float(rc.boss_time_penalty), float(rc.time_penalty))
            if rc.boss_time_penalty is not None and boss_hp_max is not None
            else rc.time_penalty
        )

        r = (
            r_shape
            + rc.kill_bonus * step.events.kills.astype(np.float64)
            - rc.damage_taken_penalty * dmg_taken
            - rc.denied_penalty * denied
            - step_time_pen
            + np.where(wins, rc.clear_bonus + rc.clean_hp_bonus * hp_frac, 0.0)
            + np.where(hitless_wins, rc.hitless_bonus, 0.0)
            - np.where(deaths, rc.death_penalty, 0.0)
            - np.where(timeouts, rc.timeout_penalty, 0.0)
        )

        # Update stored potential for active envs; zero reward for reset envs (and fault steps).
        self._prev_phi[active] = curr_phi[active]
        r[reset] = 0.0
        faults = step.ended("fault") | step.ended("unreviewed")
        r[faults] = 0.0
        return r.astype(np.float32)

    def success(self, episode: EpisodeResult) -> bool:
        return episode.reason in ("room_clear", "boss_kill")

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "version": self.version, "reward": self.reward_cfg.to_dict()}


class SingleBugTask(BaseCombatTask):
    """Goal 0a smoke-test task: 1 Bug in an empty room on floor 1, 60 s time limit."""

    name = "goal0_single_bug"

    def __init__(self, reward_cfg: RewardConfig | None = None, max_play_frames: int = 3600):
        super().__init__(reward_cfg)
        self._scenario = TestRoom(enemies=("bug",), layout="empty", max_play_frames=max_play_frames)

    def scenario(self, rng: np.random.Generator, env_index: int, episode_index: int) -> Scenario:
        return self._scenario


class FixedScenarioCombatTask(BaseCombatTask):
    """Named scenario from `scenarios/` paired with the Goal 0 potential-based reward."""

    def __init__(self, scenario_name: str, reward_cfg: RewardConfig | None = None):
        super().__init__(reward_cfg)
        self.name = f"goal0_{scenario_name}"
        self._scenario = load_scenario(scenario_name)

    def scenario(self, rng: np.random.Generator, env_index: int, episode_index: int) -> Scenario:
        return self._scenario


class Goal0MixTask(BaseCombatTask):
    """Weighted multi-room Goal 0 mixture over `obs_v2`-reviewed enemies with high layout & door randomization.

    Buckets (default weights = 0.20, 0.35, 0.30, 0.15):
      0 (Easy anchor):       1–2 Bugs or 1 Null Pointer, empty / light cover
      1 (Swarms + cover):    3–5 Bugs / Null Pointers across obstacle layouts
      2 (Mixed + hazards):   Memory Leak + 1–3 Bugs/Null Pointers across pits, spikes, rocks & pillars
      3 (High-pressure HP):  3–5 mixed enemies with randomized lower starting HP (2..6 half-hearts)
    """

    name = "goal0_mix"

    def __init__(
        self,
        reward_cfg: RewardConfig | None = None,
        *,
        weights: Sequence[float] = (0.20, 0.35, 0.30, 0.15),
        max_play_frames: int = 3600,
        randomize_door: bool = True,
    ):
        super().__init__(reward_cfg)
        w = np.asarray(weights, dtype=np.float64)
        if len(w) != 4 or (w < 0).any() or w.sum() <= 0:
            raise ValueError(f"weights must be 4 non-negative numbers summing > 0, got {weights}")
        self.weights = tuple((w / w.sum()).tolist())
        self.max_play_frames = int(max_play_frames)
        self.randomize_door = bool(randomize_door)

    def _pick_door(self, rng: np.random.Generator) -> str | None:
        return str(DOORS[int(rng.integers(0, 4))]) if self.randomize_door else None

    def scenario(self, rng: np.random.Generator, env_index: int, episode_index: int) -> Scenario:
        bucket = int(rng.choice(4, p=self.weights))
        door = self._pick_door(rng)

        if bucket == 0:
            # Easy anchor: 1-2 Bugs or 1 Null Pointer in open/light rooms
            layout = str(LIGHT_LAYOUTS[int(rng.integers(0, len(LIGHT_LAYOUTS)))])
            pick = int(rng.integers(0, 3))
            enemies = ("bug",) if pick == 0 else (("bug", "bug") if pick == 1 else ("null_pointer",))
            return TestRoom(enemies=enemies, layout=layout, door=door, max_play_frames=self.max_play_frames)

        if bucket == 1:
            # Swarms + obstacles: 3-5 Bugs / Null Pointers
            layout = str(OBSTACLE_LAYOUTS[int(rng.integers(0, len(OBSTACLE_LAYOUTS)))])
            n_en = int(rng.integers(3, 6))
            if rng.random() < 0.5:
                enemies = tuple(["bug"] * n_en)
            else:
                enemies = tuple(str(rng.choice(["bug", "null_pointer"], p=[0.6, 0.4])) for _ in range(n_en))
            return TestRoom(enemies=enemies, layout=layout, door=door, max_play_frames=self.max_play_frames)

        if bucket == 2:
            # Mixed + hazards: Memory Leak + 1-3 chasers on hazard/obstacle layouts (incl. custom_arena)
            if rng.random() < 0.15:
                layout: Any = CUSTOM_ARENA_ROWS
            else:
                layout = str(HAZARD_LAYOUTS[int(rng.integers(0, len(HAZARD_LAYOUTS)))])
            n_extra = int(rng.integers(1, 4))
            enemies_list = ["memory_leak"] + [
                str(rng.choice(["bug", "null_pointer"], p=[0.4, 0.6])) for _ in range(n_extra)
            ]
            return TestRoom(enemies=tuple(enemies_list), layout=layout, door=door, max_play_frames=self.max_play_frames)

        # Bucket 3: High-pressure / variable starting HP (2..6 half-hearts)
        layout = str(OBSTACLE_LAYOUTS[int(rng.integers(0, len(OBSTACLE_LAYOUTS)))])
        n_en = int(rng.integers(3, 6))
        enemies_list = [
            str(rng.choice(["bug", "null_pointer", "memory_leak"], p=[0.45, 0.35, 0.20])) for _ in range(n_en)
        ]
        hp = int(rng.choice([2, 3, 4, 6]))
        player = Player(health=hp, max_health=6)
        return TestRoom(
            enemies=tuple(enemies_list),
            layout=layout,
            door=door,
            player=player,
            max_play_frames=self.max_play_frames,
        )

    def describe(self) -> dict[str, Any]:
        out = super().describe()
        out["weights"] = list(self.weights)
        out["randomize_door"] = self.randomize_door
        out["max_play_frames"] = self.max_play_frames
        return out


class Goal0cMixTask(BaseCombatTask):
    """Weighted multi-room Goal 0c mixture over all `obs_v3`-reviewed enemies + The Monolith boss.

    Designed for training from scratch on `obs_v3` while retaining strong rehearsal on Goal 0b rooms and
    keeping rollout *decision* share balanced (~50/50 normal+ranged vs. boss once boss fights last ~50 s):

    Buckets (default episode weights = 0.30, 0.25, 0.25, 0.14, 0.06):
      0 (Goal 0b rehearsal):   delegates to `Goal0MixTask` (melee, swarms, Memory Leak, pits/spikes, low HP)
      1 (Clean ranged):        1–3 `flaky_test` / `spaghetti_code` (solo stepping stones + duos + packs, depth 1–2)
      2 (Ranged + melee/haz):  1–2 ranged + 1–3 melee (`bug`, `null_pointer`, `memory_leak`, `microservice`)
                               across obstacle/hazard/custom layouts, occasionally lower starting HP
      3 (Monolith standard):   `boss="monolith"`, floor 1, standard 6 HP / 1 Push, all 4 `SPECIAL_LAYOUTS` & 4 doors
      4 (Monolith endurance):  `boss="monolith"`, floor 1, boosted HP/guardrails (8–10 half-hearts) & varied pushes
                               (0/1/2) so the policy reaches Phase 2 (`microservice` spawns) and early boss kills
    """

    name = "goal0c_mix"

    def __init__(
        self,
        reward_cfg: RewardConfig | None = None,
        *,
        weights: Sequence[float] = (0.30, 0.25, 0.25, 0.14, 0.06),
        rehearsal_weights: Sequence[float] = (0.15, 0.35, 0.35, 0.15),
        max_play_frames: int = 3600,
        boss_max_play_frames: int = 7200,
        randomize_door: bool = True,
        boss_scaffold_dps: bool = False,
    ):
        super().__init__(reward_cfg)
        w = np.asarray(weights, dtype=np.float64)
        if len(w) != 5 or (w < 0).any() or w.sum() <= 0:
            raise ValueError(f"weights must be 5 non-negative numbers summing > 0, got {weights}")
        self.weights = tuple((w / w.sum()).tolist())
        self.max_play_frames = int(max_play_frames)
        self.boss_max_play_frames = int(boss_max_play_frames)
        self.randomize_door = bool(randomize_door)
        self.boss_scaffold_dps = bool(boss_scaffold_dps)
        self._rehearsal = Goal0MixTask(
            reward_cfg=self.reward_cfg,
            weights=rehearsal_weights,
            max_play_frames=self.max_play_frames,
            randomize_door=self.randomize_door,
        )

    def _pick_door(self, rng: np.random.Generator) -> str | None:
        return str(DOORS[int(rng.integers(0, 4))]) if self.randomize_door else None

    def scenario(self, rng: np.random.Generator, env_index: int, episode_index: int) -> Scenario:
        bucket = int(rng.choice(5, p=self.weights))

        if bucket == 0:
            return self._rehearsal.scenario(rng, env_index, episode_index)

        door = self._pick_door(rng)

        if bucket == 1:
            # Clean ranged combat: Flaky Test & Spaghetti Code (stepping stones, duos, 3-packs)
            depth = int(rng.choice([1, 2]))
            sub = float(rng.random())
            if sub < 0.25:
                # 1v1 stepping stone for crisp telegraph & shot-dodging signal
                layout: Any = str(LIGHT_LAYOUTS[int(rng.integers(0, len(LIGHT_LAYOUTS)))])
                enemies = (str(rng.choice(["flaky_test", "spaghetti_code"])),)
            elif sub < 0.70:
                # Duo (heavily covers the `ranged_enemies` eval pair across empty/light & obstacle rooms)
                if rng.random() < 0.45:
                    layout = "empty" if rng.random() < 0.5 else str(LIGHT_LAYOUTS[int(rng.integers(0, len(LIGHT_LAYOUTS)))])
                else:
                    layout = str(OBSTACLE_LAYOUTS[int(rng.integers(0, len(OBSTACLE_LAYOUTS)))])
                pair_pick = float(rng.random())
                if pair_pick < 0.60:
                    enemies = ("flaky_test", "spaghetti_code")
                elif pair_pick < 0.80:
                    enemies = ("flaky_test", "flaky_test")
                else:
                    enemies = ("spaghetti_code", "spaghetti_code")
            else:
                # 3-enemy ranged pack with cover
                layout = str(OBSTACLE_LAYOUTS[int(rng.integers(0, len(OBSTACLE_LAYOUTS)))])
                enemies = tuple(str(rng.choice(["flaky_test", "spaghetti_code"])) for _ in range(3))
            return TestRoom(
                depth=depth,
                enemies=enemies,
                layout=layout,
                door=door,
                max_play_frames=self.max_play_frames,
            )

        if bucket == 2:
            # Ranged + melee / hazard hybrid rooms
            depth = int(rng.choice([1, 2]))
            lay_roll = float(rng.random())
            if lay_roll < 0.10:
                layout = CUSTOM_ARENA_ROWS
            elif lay_roll < 0.55:
                layout = str(OBSTACLE_LAYOUTS[int(rng.integers(0, len(OBSTACLE_LAYOUTS)))])
            else:
                layout = str(HAZARD_LAYOUTS[int(rng.integers(0, len(HAZARD_LAYOUTS)))])
            n_ranged = int(rng.choice([1, 2], p=[0.65, 0.35]))
            n_melee = int(rng.integers(1, 4))
            ranged_list = [str(rng.choice(["flaky_test", "spaghetti_code"])) for _ in range(n_ranged)]
            melee_list = [
                str(rng.choice(["bug", "null_pointer", "memory_leak", "microservice"], p=[0.30, 0.30, 0.20, 0.20]))
                for _ in range(n_melee)
            ]
            player = None
            if rng.random() < 0.25:
                hp = int(rng.choice([3, 4, 6]))
                player = Player(health=hp, max_health=6)
            return TestRoom(
                depth=depth,
                enemies=tuple(ranged_list + melee_list),
                layout=layout,
                door=door,
                player=player,
                max_play_frames=self.max_play_frames,
            )

        # Buckets 3 & 4: The Monolith boss on floor 1 across all 4 valid `special` arenas & 4 doors
        layout = str(SPECIAL_LAYOUTS[int(rng.integers(0, len(SPECIAL_LAYOUTS)))])
        if bucket == 3:
            return TestRoom(
                depth=1,
                boss="monolith",
                layout=layout,
                door=door,
                end_on=("boss_kill",),
                max_play_frames=self.boss_max_play_frames,
            )

        # Bucket 4: Endurance / Phase-2 scaffolding (extra hearts/guardrails, varied pushes, optional Floor-1 DPS items)
        profile = int(rng.integers(0, 3))
        pushes = int(rng.choice([0, 1, 2], p=[0.20, 0.60, 0.20]))
        dps_items: tuple[str, ...] = ()
        if self.boss_scaffold_dps:
            dps_pool = (
                ("stack_overflow",),
                ("prompt_caching",),
                ("stack_overflow", "mech_keyboard"),
                ("stack_overflow", "prompt_caching"),
            )
            dps_items = dps_pool[int(rng.integers(0, len(dps_pool)))]
        if profile == 0:
            player = Player(items=dps_items, health=6, max_health=6, guardrails=4, pushes=pushes)
        elif profile == 1:
            player = Player(items=dps_items, health=8, max_health=8, guardrails=2, pushes=pushes)
        else:
            player = Player(items=dps_items, health=10, max_health=10, pushes=pushes)
        return TestRoom(
            depth=1,
            boss="monolith",
            layout=layout,
            door=door,
            player=player,
            end_on=("boss_kill",),
            max_play_frames=self.boss_max_play_frames,
        )

    def describe(self) -> dict[str, Any]:
        out = super().describe()
        out["weights"] = list(self.weights)
        out["rehearsal_weights"] = list(self._rehearsal.weights)
        out["randomize_door"] = self.randomize_door
        out["boss_scaffold_dps"] = self.boss_scaffold_dps
        out["max_play_frames"] = self.max_play_frames
        out["boss_max_play_frames"] = self.boss_max_play_frames
        return out


def _shortest_path_field(
    tiles: np.ndarray,
    target_col: int,
    target_row: int,
    *,
    floating: bool = False,
    spike_cost: float = 6.0,
) -> np.ndarray:
    """Weighted shortest-path distance (in tile units) to `(target_col, target_row)` on the 9x15 tile grid."""
    return shortest_path_field(tiles, target_col, target_row, floating=floating, spike_cost=spike_cost)


def _nav_distance_px(dist_field: np.ndarray | None, px: float, py: float, tx: float, ty: float) -> float:
    """Continuous shortest-path distance in pixels (smooth within-tile interpolation, zero local minima)."""
    euclid = float(np.hypot(tx - px, ty - py))
    if dist_field is None:
        return euclid
    c = int(np.clip(px // TILE_PX, 0, GRID_COLS - 1))
    r = int(np.clip(py // TILE_PX, 0, GRID_ROWS - 1))
    tc = int(np.clip(tx // TILE_PX, 0, GRID_COLS - 1))
    tr = int(np.clip(ty // TILE_PX, 0, GRID_ROWS - 1))
    if (c, r) == (tc, tr):
        return euclid
    td = float(dist_field[r, c])
    if not np.isfinite(td):
        return max(euclid, 960.0)
    # Blend tile-graph shortest path with smooth sub-tile progress toward the next lower-distance neighbor.
    best_d = td
    best_cx, best_cy = (c + 0.5) * TILE_PX, (r + 0.5) * TILE_PX
    for dc, dr in ((0, -1), (1, 0), (0, 1), (-1, 0)):
        nc, nr = c + dc, r + dr
        if 0 <= nc < GRID_COLS and 0 <= nr < GRID_ROWS and dist_field[nr, nc] < best_d:
            best_d = float(dist_field[nr, nc])
            best_cx, best_cy = (nc + 0.5) * TILE_PX, (nr + 0.5) * TILE_PX
    return best_d * TILE_PX + float(np.hypot(best_cx - px, best_cy - py))


class Goal1CerebellumTask(BaseCombatTask):
    """Goal-conditioned Layer-1 (`Cerebellum`) curriculum for Goal 1 (`obs_v5`, `goal_dim = 9`).

    Combines combat mastery (Goal 0c rehearsal + Floor-1 `stakeholder` & `hallucination`) with
    cleared & contested `GOTO_POINT` obstacle/hazard navigation so `Cerebellum` learns both:
      1. Clean obstacle/pit/spike routing to doors, pickups, pedestals, and trapdoors (curing corner-hanging).
      2. Native survival-vs-goal prioritization under fire (no brittle hard-coded fight-or-flight gate).

    Buckets (default weights = 0.16, 0.14, 0.24, 0.06, 0.25, 0.15):
      0 (Room combat + Hallucination): Goal 0c non-boss rooms + Floor-1 Hallucination rooms (`COMBAT`)
      1 (Monolith rehearsal):          Floor-1 `boss="monolith"` (`COMBAT`)
      2 (Stakeholder standard):        Floor-1 `boss="stakeholder"` (`COMBAT`)
      3 (Stakeholder scaffold):        Floor-1 `boss="stakeholder"` with endurance/DPS scaffold (`COMBAT`)
      4 (Cleared multi-waypoint nav):  Empty-enemy obstacle/pit/spike rooms chaining reachable floor & open-door
                                       `GOTO_POINT` targets (shortest-path BFS potential + arrival/door bonus)
      5 (Contested navigation):        1–3 Floor-1 enemies + obstacles starting in `GOTO_POINT(tx, ty)` and
                                       flipping to `COMBAT` upon waypoint arrival to finish clearing the room.
    """

    name = "goal1_cerebellum"
    supports_macro_goal = True

    def __init__(
        self,
        reward_cfg: RewardConfig | None = None,
        *,
        weights: Sequence[float] = (0.16, 0.14, 0.24, 0.06, 0.25, 0.15),
        max_play_frames: int = 3600,
        boss_max_play_frames: int = 7200,
        nav_max_play_frames: int = 1200,
        randomize_door: bool = True,
        boss_scaffold_dps: bool = True,
        nav_potential: float = 1.5,
        waypoint_bonus: float = 2.0,
        door_exit_bonus: float = 3.5,
        door_prob: float = 0.60,
        wrong_door_penalty: float = 0.5,
        nav_push_penalty: float = 0.1,
        arrival_radius: float = 34.0,
        low_hp_prob: float = 0.40,
        active_item_prob: float = 0.0,
        passive_item_prob: float = 0.0,
        danger_close_px: float = 0.0,
        danger_close_penalty: float = 0.0,
        boss_engage_penalty: float = 0.0,
        maze_nav_prob: float = 0.50,
        boss_waypoint_prob: float = 0.0,
        nav_randomize_state: bool = False,
        goal_grid_mode: str = "onehot",
        bomb_wall_prob: float = 0.55,
        bomb_plant_bonus: float = 2.5,
        bomb_clean_bonus: float = 3.0,
        bomb_bad_penalty: float = 2.5,
        bomb_retreat_potential: float = 1.5,
        bomb_max_play_frames: int = 1200,
    ):
        super().__init__(reward_cfg)
        w = np.asarray(weights, dtype=np.float64)
        if len(w) not in (6, 7) or (w < 0).any() or w.sum() <= 0:
            raise ValueError(f"weights must be 6 or 7 non-negative numbers summing > 0, got {weights}")
        self.weights = tuple((w / w.sum()).tolist())
        self.max_play_frames = int(max_play_frames)
        self.boss_max_play_frames = int(boss_max_play_frames)
        self.nav_max_play_frames = int(nav_max_play_frames)
        self.randomize_door = bool(randomize_door)
        self.boss_scaffold_dps = bool(boss_scaffold_dps)
        self.nav_potential = float(nav_potential)
        self.waypoint_bonus = float(waypoint_bonus)
        self.door_exit_bonus = float(door_exit_bonus)
        self.door_prob = float(door_prob)
        self.wrong_door_penalty = float(wrong_door_penalty)
        self.nav_push_penalty = float(nav_push_penalty)
        self.arrival_radius = float(arrival_radius)
        self.low_hp_prob = float(low_hp_prob)
        self.active_item_prob = float(active_item_prob)
        self.passive_item_prob = float(passive_item_prob)
        self.danger_close_px = float(danger_close_px)
        self.danger_close_penalty = float(danger_close_penalty)
        self.boss_engage_penalty = float(boss_engage_penalty)
        self.maze_nav_prob = float(maze_nav_prob)
        self.boss_waypoint_prob = float(boss_waypoint_prob)
        self.nav_randomize_state = bool(nav_randomize_state)
        self.goal_grid_mode = str(goal_grid_mode)
        self.bomb_wall_prob = float(bomb_wall_prob)
        self.bomb_plant_bonus = float(bomb_plant_bonus)
        self.bomb_clean_bonus = float(bomb_clean_bonus)
        self.bomb_bad_penalty = float(bomb_bad_penalty)
        self.bomb_retreat_potential = float(bomb_retreat_potential)
        self.bomb_max_play_frames = int(bomb_max_play_frames)
        self._bomb_sprite_id = 7  # 1-based index of "bomb" in schema/obs_v5.json vocab.sprites
        from .model import load_obs_vocab
        _spr = load_obs_vocab()["sprites"]
        self._boss_body_ids = tuple(
            idx + 1 for idx, name in enumerate(_spr)
            if name.startswith("boss_") and not name.endswith(("_segment", "_tip"))
        )

        self._combat_rehearsal = Goal0cMixTask(
            reward_cfg=self.reward_cfg,
            weights=(0.45, 0.25, 0.30, 0.0, 0.0),
            max_play_frames=self.max_play_frames,
            randomize_door=self.randomize_door,
        )
        # Per-env bucket & navigation goal state (lazily sized to num_envs)
        self._env_bucket: dict[int, int] = {}
        self._env_special_nav: dict[int, bool] = {}
        self._intents: list[Intent] = []
        self._dist_fields: list[np.ndarray | None] = []
        self._nav_init_dist: np.ndarray | None = None
        self._nav_prev_phi: np.ndarray | None = None
        self._is_nav_only: np.ndarray | None = None
        self._prev_probe_hp: np.ndarray | None = None
        self._nav_in_combat: np.ndarray | None = None
        self._nav_room_dmg: np.ndarray | None = None
        self._last_pushes: np.ndarray | None = None
        self._last_dmg_taken: np.ndarray | None = None
        self._bomb_planted: np.ndarray | None = None
        self._bomb_good_plant: np.ndarray | None = None
        self._bomb_xy: np.ndarray | None = None
        self._bomb_retreat_prev_phi: np.ndarray | None = None
        self._bomb_dmg_during_fuse: np.ndarray | None = None
        self._nav_rng = np.random.default_rng(12345)

    def _pick_door(self, rng: np.random.Generator) -> str | None:
        return str(DOORS[int(rng.integers(0, 4))]) if self.randomize_door else None

    def _augment_player(
        self,
        rng: np.random.Generator,
        player: Player | None,
        *,
        allow_passive: bool = True,
    ) -> Player | None:
        """Optionally attach a Floor-1 active item and/or passive item so item embeddings train in-distribution."""
        extra: list[str] = []
        if self.active_item_prob > 0.0 and rng.random() < self.active_item_prob:
            extra.append(str(ACTIVE_ITEMS[int(rng.integers(0, len(ACTIVE_ITEMS)))]))
        if allow_passive and self.passive_item_prob > 0.0 and rng.random() < self.passive_item_prob:
            extra.append(str(FLOOR1_PASSIVES[int(rng.integers(0, len(FLOOR1_PASSIVES)))]))
        if not extra:
            return player
        if player is None:
            return Player(items=tuple(extra))
        merged = tuple(dict.fromkeys((*player.items, *extra)))
        return Player(
            items=merged,
            health=player.health,
            max_health=player.max_health,
            guardrails=player.guardrails,
            credits=player.credits,
            pushes=player.pushes,
            approvals=player.approvals,
            god=player.god,
        )

    def _ensure_nav_buffers(self, n: int) -> None:
        if len(self._intents) != n:
            self._intents = [Intent.combat() for _ in range(n)]
            self._dist_fields = [None for _ in range(n)]
            self._nav_init_dist = np.ones(n, dtype=np.float64)
            self._nav_prev_phi = np.zeros(n, dtype=np.float64)
            self._is_nav_only = np.zeros(n, dtype=bool)
            self._prev_probe_hp = np.zeros(n, dtype=np.float64)
            self._nav_in_combat = np.zeros(n, dtype=bool)
            self._nav_room_dmg = np.zeros(n, dtype=np.float64)
            self._last_pushes = np.zeros(n, dtype=np.float64)
            self._last_dmg_taken = np.zeros(n, dtype=np.float64)
            self._bomb_planted = np.zeros(n, dtype=bool)
            self._bomb_good_plant = np.zeros(n, dtype=bool)
            self._bomb_xy = np.zeros((n, 2), dtype=np.float64)
            self._bomb_retreat_prev_phi = np.zeros(n, dtype=np.float64)
            self._bomb_dmg_during_fuse = np.zeros(n, dtype=np.float64)

    def scenario(self, rng: np.random.Generator, env_index: int, episode_index: int) -> Scenario:
        bucket = int(rng.choice(len(self.weights), p=self.weights))
        self._env_bucket[env_index] = bucket
        self._env_special_nav[env_index] = False
        door = self._pick_door(rng)

        if bucket == 0:
            # Room combat rehearsal + Floor-1 generated/Hallucination rooms (clean low-chip focus)
            sub = float(rng.random())
            if sub < 0.40:
                sc = self._combat_rehearsal.scenario(rng, env_index, episode_index)
                if isinstance(sc, TestRoom) and (self.active_item_prob > 0.0 or self.passive_item_prob > 0.0):
                    p_base = sc.player if isinstance(sc.player, Player) else None
                    if p_base is None and self.low_hp_prob > 0.40 and rng.random() < (self.low_hp_prob - 0.15):
                        p_base = Player(health=int(rng.choice([2, 3, 4])), max_health=6)
                    aug = self._augment_player(rng, p_base, allow_passive=True)
                    if aug is not sc.player:
                        return TestRoom(
                            seed=sc.seed,
                            depth=sc.depth,
                            enemies=sc.enemies,
                            boss=sc.boss,
                            layout=sc.layout,
                            door=sc.door,
                            player=aug,
                            end_on=sc.end_on,
                            max_play_frames=sc.max_play_frames,
                        )
                return sc
            layout: Any = (
                "generated"
                if rng.random() < 0.45
                else str(
                    OBSTACLE_LAYOUTS[int(rng.integers(0, len(OBSTACLE_LAYOUTS)))]
                    if rng.random() < 0.55
                    else HAZARD_LAYOUTS[int(rng.integers(0, len(HAZARD_LAYOUTS)))]
                )
            )
            n_real = int(rng.integers(2, 5))
            melee = [str(rng.choice(["bug", "null_pointer", "memory_leak"], p=[0.45, 0.35, 0.20])) for _ in range(n_real)]
            if rng.random() < 0.35:
                melee.append("hallucination")
            player: Player | None = (
                Player(health=int(rng.choice([2, 3, 4, 6], p=[0.30, 0.35, 0.25, 0.10])), max_health=6)
                if rng.random() < self.low_hp_prob
                else None
            )
            player = self._augment_player(rng, player, allow_passive=True)
            return TestRoom(
                depth=1,
                enemies=tuple(melee),
                layout=layout,
                door=door,
                player=player,
                max_play_frames=self.max_play_frames,
            )

        if bucket == 1:
            # Monolith rehearsal
            layout = str(SPECIAL_LAYOUTS[int(rng.integers(0, len(SPECIAL_LAYOUTS)))])
            player = self._augment_player(rng, None, allow_passive=True)
            return TestRoom(
                depth=1,
                boss="monolith",
                layout=layout,
                door=door,
                player=player,
                end_on=("boss_kill",),
                max_play_frames=self.boss_max_play_frames,
            )

        if bucket == 2:
            # Stakeholder standard (Floor 1, 250 HP)
            layout = str(SPECIAL_LAYOUTS[int(rng.integers(0, len(SPECIAL_LAYOUTS)))])
            player = self._augment_player(rng, None, allow_passive=True)
            return TestRoom(
                depth=1,
                boss="stakeholder",
                layout=layout,
                door=door,
                player=player,
                end_on=("boss_kill",),
                max_play_frames=self.boss_max_play_frames,
            )

        if bucket == 3:
            # Stakeholder Phase-2 endurance / fair Floor-1 DPS scaffolding
            layout = str(SPECIAL_LAYOUTS[int(rng.integers(0, len(SPECIAL_LAYOUTS)))])
            pushes = int(rng.choice([0, 1, 2], p=[0.20, 0.60, 0.20]))
            dps_items: tuple[str, ...] = ()
            if self.boss_scaffold_dps:
                dps_pool = (
                    ("stack_overflow",),
                    ("prompt_caching",),
                    ("stack_overflow", "mech_keyboard"),
                    ("stack_overflow", "prompt_caching"),
                )
                dps_items = dps_pool[int(rng.integers(0, len(dps_pool)))]
            player = Player(items=dps_items, health=8, max_health=8, guardrails=2, pushes=pushes)
            player = self._augment_player(rng, player, allow_passive=False)
            return TestRoom(
                depth=1,
                boss="stakeholder",
                layout=layout,
                door=door,
                player=player,
                end_on=("boss_kill",),
                max_play_frames=self.boss_max_play_frames,
            )

        if bucket == 4:
            # Cleared multi-waypoint obstacle/maze/hazard navigation (heavy C-pocket, generated Floor-1 & boss-room focus)
            lay_roll = float(rng.random())
            m_cut = self.maze_nav_prob
            c_cut = min(0.90, m_cut + 0.08)
            o_cut = min(0.90, c_cut + 0.14)
            h_cut = min(0.90, o_cut + 0.12)
            if lay_roll < m_cut:
                layout = str(MAZE_NAV_LAYOUTS[int(rng.integers(0, len(MAZE_NAV_LAYOUTS)))])
            elif lay_roll < c_cut:
                layout = CUSTOM_ARENA_ROWS
            elif lay_roll < o_cut:
                layout = str(OBSTACLE_LAYOUTS[int(rng.integers(0, len(OBSTACLE_LAYOUTS)))])
            elif lay_roll < h_cut:
                layout = str(HAZARD_LAYOUTS[int(rng.integers(0, len(HAZARD_LAYOUTS)))])
            else:
                layout = str(SPECIAL_LAYOUTS[int(rng.integers(0, len(SPECIAL_LAYOUTS)))])
                self._env_special_nav[env_index] = True
            nav_player: Player | None = None
            if self.nav_randomize_state:
                max_hp = int(rng.choice([6, 6, 6, 8]))
                hp = int(rng.integers(1, max_hp + 1))
                nav_player = Player(
                    health=hp,
                    max_health=max_hp,
                    guardrails=int(rng.choice([0, 0, 1, 2])),
                    credits=int(rng.integers(0, 20)),
                    pushes=int(rng.integers(0, 4)),
                    approvals=int(rng.integers(0, 3)),
                )
            player = self._augment_player(rng, nav_player, allow_passive=True)
            return TestRoom(
                depth=1,
                enemies=(),
                layout=layout,
                door=door,
                player=player,
                end_on=(),
                max_play_frames=self.nav_max_play_frames,
            )

        if bucket == 6:
            # Bucket 6: Cleared-room BOMB_POINT training (wall-crack secret doors & rock/prop demolition + safe retreat)
            lay_roll = float(rng.random())
            if lay_roll < 0.45:
                layout = str(OBSTACLE_LAYOUTS[int(rng.integers(0, len(OBSTACLE_LAYOUTS)))])
            elif lay_roll < 0.80:
                layout = str(MAZE_NAV_LAYOUTS[int(rng.integers(0, len(MAZE_NAV_LAYOUTS)))])
            else:
                layout = str(LIGHT_LAYOUTS[int(rng.integers(0, len(LIGHT_LAYOUTS)))])
            max_hp = int(rng.choice([6, 6, 6, 8]))
            hp = int(rng.integers(2, max_hp + 1))
            bomb_player = Player(
                health=hp,
                max_health=max_hp,
                guardrails=int(rng.choice([0, 0, 1, 2])),
                credits=int(rng.integers(0, 20)),
                pushes=int(rng.choice([1, 2, 2, 3])),
                approvals=int(rng.integers(0, 3)),
            )
            player = self._augment_player(rng, bomb_player, allow_passive=True)
            return TestRoom(
                depth=1,
                enemies=(),
                layout=layout,
                door=door,
                player=player,
                end_on=(),
                max_play_frames=self.bomb_max_play_frames,
            )

        # Bucket 5: Contested GOTO_POINT -> COMBAT (survival-vs-goal tradeoff under fire!)
        lay_roll = float(rng.random())
        if lay_roll < 0.12:
            layout = CUSTOM_ARENA_ROWS
        elif lay_roll < 0.60:
            layout = str(OBSTACLE_LAYOUTS[int(rng.integers(0, len(OBSTACLE_LAYOUTS)))])
        else:
            layout = str(HAZARD_LAYOUTS[int(rng.integers(0, len(HAZARD_LAYOUTS)))])
        n_en = int(rng.integers(1, 4))
        en_list = [str(rng.choice(["bug", "null_pointer", "memory_leak"], p=[0.45, 0.35, 0.20])) for _ in range(n_en)]
        if rng.random() < 0.30:
            en_list.append("hallucination")
        player = (
            Player(health=int(rng.choice([2, 3, 4], p=[0.30, 0.40, 0.30])), max_health=6)
            if self.low_hp_prob > 0.40 and rng.random() < (self.low_hp_prob * 0.8)
            else None
        )
        player = self._augment_player(rng, player, allow_passive=True)
        return TestRoom(
            depth=1,
            enemies=tuple(en_list),
            layout=layout,
            door=door,
            player=player,
            end_on=("room_clear",),
            max_play_frames=self.max_play_frames,
        )

    def _sample_waypoint(
        self,
        tiles: np.ndarray,
        doors: np.ndarray,
        px: float,
        py: float,
        *,
        allow_doors: bool,
        prefer_boss_points: bool = False,
    ) -> tuple[Intent, np.ndarray | None, float]:
        """Pick a guaranteed BFS-reachable safe floor tile or open door target in the current room."""
        pc = int(np.clip(px // TILE_PX, 0, GRID_COLS - 1))
        pr = int(np.clip(py // TILE_PX, 0, GRID_ROWS - 1))
        from_player = _shortest_path_field(tiles, pc, pr)

        # Boss-room pedestal (480, 224) / trapdoor (480, 352) target precision on SPECIAL_LAYOUTS
        if prefer_boss_points and self.boss_waypoint_prob > 0.0 and self._nav_rng.random() < self.boss_waypoint_prob:
            boss_cands: list[tuple[float, float, int, int]] = []
            for tx, ty in BOSS_ROOM_POINTS:
                tc, tr = int(tx // TILE_PX), int(ty // TILE_PX)
                if int(tiles[tr, tc]) == 0 and np.isfinite(from_player[tr, tc]) and float(np.hypot(tx - px, ty - py)) >= 96.0:
                    boss_cands.append((tx, ty, tc, tr))
            if boss_cands:
                tx, ty, tc, tr = boss_cands[int(self._nav_rng.integers(0, len(boss_cands)))]
                intent = Intent.goto_point(tx, ty, label="train_boss_point", target_kind="trapdoor" if ty > 300 else "pickup")
                df = _shortest_path_field(tiles, tc, tr)
                d0 = max(_nav_distance_px(df, px, py, tx, ty), 64.0)
                return intent, df, d0

        # Target an open door with probability `door_prob` in cleared rooms (teaches actual room exits!)
        if allow_doors and self._nav_rng.random() < self.door_prob:
            open_dirs: list[str] = []
            for d_idx, d_name in enumerate(DOORS):
                present = bool(doors[d_idx, 0])
                locked = bool(doors[d_idx, 2])
                closed = bool(doors[d_idx, 3])
                if present and not locked and not closed:
                    tx, ty = DOOR_TARGET_XY[d_name]
                    tc, tr = int(tx // TILE_PX), int(ty // TILE_PX)
                    if np.isfinite(from_player[tr, tc]) and float(np.hypot(tx - px, ty - py)) >= 140.0:
                        open_dirs.append(d_name)
            if open_dirs:
                d_pick = open_dirs[int(self._nav_rng.integers(0, len(open_dirs)))]
                intent = Intent.exit_door(d_pick, reason="train door exit")
                tc, tr = int(intent.target_x // TILE_PX), int(intent.target_y // TILE_PX)
                df = _shortest_path_field(tiles, tc, tr)
                d0 = max(_nav_distance_px(df, px, py, intent.target_x, intent.target_y), 64.0)
                return intent, df, d0

        # Otherwise sample a reachable non-spike floor tile far from player
        far_cands: list[tuple[int, int]] = []
        any_cands: list[tuple[int, int]] = []
        for r in range(1, GRID_ROWS - 1):
            for c in range(1, GRID_COLS - 1):
                if int(tiles[r, c]) != 0:
                    continue
                if not np.isfinite(from_player[r, c]):
                    continue
                tx, ty = (c + 0.5) * TILE_PX, (r + 0.5) * TILE_PX
                if float(np.hypot(tx - px, ty - py)) >= 240.0:
                    far_cands.append((c, r))
                elif float(np.hypot(tx - px, ty - py)) >= 96.0:
                    any_cands.append((c, r))
        pool = far_cands or any_cands
        if not pool:
            return Intent.combat(label="fallback_combat"), None, 64.0
        tc, tr = pool[int(self._nav_rng.integers(0, len(pool)))]
        tx, ty = (tc + 0.5) * TILE_PX, (tr + 0.5) * TILE_PX
        intent = Intent.goto_point(tx, ty, label="train_waypoint", target_kind="point")
        df = _shortest_path_field(tiles, tc, tr)
        d0 = max(_nav_distance_px(df, px, py, tx, ty), 64.0)
        return intent, df, d0

    def _sample_bomb_target(
        self,
        tiles: np.ndarray,
        doors: np.ndarray,
        px: float,
        py: float,
    ) -> tuple[Intent, np.ndarray | None, float]:
        """Sample a reachable wall-door-slot (secret-wall geometry) or destructible rock/prop tile to bomb."""
        pc = int(np.clip(px // TILE_PX, 0, GRID_COLS - 1))
        pr = int(np.clip(py // TILE_PX, 0, GRID_ROWS - 1))
        from_player = _shortest_path_field(tiles, pc, pr)

        door_fronts = {"up": (7, 1), "right": (13, 4), "down": (7, 7), "left": (1, 4)}
        wall_cands: list[str] = []
        for d_idx, d_name in enumerate(DOORS):
            present = bool(doors[d_idx, 0])
            if not present:
                fc, fr = door_fronts[d_name]
                if np.isfinite(from_player[fr, fc]):
                    wall_cands.append(d_name)

        rock_cands: list[tuple[int, int]] = []
        for r in range(1, GRID_ROWS - 1):
            for c in range(1, GRID_COLS - 1):
                if int(tiles[r, c]) not in (2, 7, 8):
                    continue
                if any(
                    0 <= c + dc < GRID_COLS
                    and 0 <= r + dr < GRID_ROWS
                    and np.isfinite(from_player[r + dr, c + dc])
                    for dc, dr in ((0, -1), (1, 0), (0, 1), (-1, 0))
                ):
                    rock_cands.append((c, r))

        pick_wall = bool(wall_cands) and (not rock_cands or self._nav_rng.random() < self.bomb_wall_prob)
        if pick_wall:
            d_pick = wall_cands[int(self._nav_rng.integers(0, len(wall_cands)))]
            intent = Intent.bomb_secret_wall(d_pick, reason="train bomb secret wall")
            tc, tr = int(intent.target_x // TILE_PX), int(intent.target_y // TILE_PX)
            df = _shortest_path_field(tiles, tc, tr)
            d0 = max(_nav_distance_px(df, px, py, intent.target_x, intent.target_y), 64.0)
            return intent, df, d0

        if rock_cands:
            tc, tr = rock_cands[int(self._nav_rng.integers(0, len(rock_cands)))]
            tx, ty = (tc + 0.5) * TILE_PX, (tr + 0.5) * TILE_PX
            intent = Intent.bomb_point(tx, ty, label=f"train_bomb_rock:{tc},{tr}", target_kind="rock")
            df = _shortest_path_field(tiles, tc, tr)
            d0 = max(_nav_distance_px(df, px, py, tx, ty), 64.0)
            return intent, df, d0

        # Fallback if a layout has neither solid walls nor rocks
        return self._sample_waypoint(tiles, doors, px, py, allow_doors=True)

    def _find_live_bomb_xy(self, obs: Mapping[str, np.ndarray], i: int) -> tuple[float, float] | None:
        shots = obs["shots"][i]
        mask = obs["shot_mask"][i]
        for s_idx in range(len(mask)):
            if mask[s_idx] and int(round(float(shots[s_idx, 0]))) == self._bomb_sprite_id:
                return float(shots[s_idx, 1]), float(shots[s_idx, 2])
        return None

    def _init_env_goal(self, i: int, obs: Mapping[str, np.ndarray]) -> None:
        assert self._nav_init_dist is not None and self._nav_prev_phi is not None and self._is_nav_only is not None
        assert self._nav_in_combat is not None and self._nav_room_dmg is not None
        assert self._bomb_planted is not None and self._bomb_good_plant is not None
        assert self._bomb_retreat_prev_phi is not None and self._bomb_dmg_during_fuse is not None
        bucket = self._env_bucket.get(i, 0)
        self._nav_in_combat[i] = False
        self._nav_room_dmg[i] = 0.0
        self._bomb_planted[i] = False
        self._bomb_good_plant[i] = False
        self._bomb_retreat_prev_phi[i] = 0.0
        self._bomb_dmg_during_fuse[i] = 0.0
        if bucket == 6:
            px, py = float(obs["player"][i, 0]), float(obs["player"][i, 1])
            intent, df, d0 = self._sample_bomb_target(obs["tiles"][i], obs["doors"][i], px, py)
            self._intents[i] = intent
            self._dist_fields[i] = df
            self._nav_init_dist[i] = d0
            self._nav_prev_phi[i] = 0.0
            self._is_nav_only[i] = True
        elif bucket in (4, 5):
            px, py = float(obs["player"][i, 0]), float(obs["player"][i, 1])
            intent, df, d0 = self._sample_waypoint(
                obs["tiles"][i],
                obs["doors"][i],
                px,
                py,
                allow_doors=(bucket == 4),
                prefer_boss_points=(bucket == 4 and self._env_special_nav.get(i, False)),
            )
            self._intents[i] = intent
            self._dist_fields[i] = df
            self._nav_init_dist[i] = d0
            self._nav_prev_phi[i] = 0.0
            self._is_nav_only[i] = (bucket == 4)
        else:
            self._intents[i] = Intent.combat(label="clear_room")
            self._dist_fields[i] = None
            self._nav_init_dist[i] = 1.0
            self._nav_prev_phi[i] = 0.0
            self._is_nav_only[i] = False

    def on_reset_obs(
        self,
        obs: Mapping[str, np.ndarray],
        probe: np.ndarray,
        probe_names: Sequence[str],
        mask: np.ndarray | None = None,
    ) -> None:
        """Initialize combat HP buffers AND per-env `Intent` goals right after `env.reset()`."""
        self.on_reset(probe, probe_names, mask=mask)
        n = len(obs["player"])
        self._ensure_nav_buffers(n)
        assert self._prev_probe_hp is not None
        idx_hp = list(probe_names).index("enemy_hp")
        m = np.ones(n, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        self._prev_probe_hp[m] = probe[m, idx_hp].astype(np.float64)
        for i in np.flatnonzero(m):
            self._init_env_goal(int(i), obs)

    def get_macro_goal(
        self,
        obs: Mapping[str, np.ndarray],
        *,
        goal_dim: int = INTENT_DIM,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Encode current per-env `Intent`s into `(macro_goal [N, goal_dim], goal_grid [N, 9, 15])`."""
        n = len(obs["player"])
        self._ensure_nav_buffers(n)
        player_xy = obs["player"][:, :2]
        goal_vec = encode_intent_batch_np(self._intents, player_xy, goal_dim=goal_dim)
        if self.goal_grid_mode == "geodesic":
            gg_list: list[np.ndarray] = []
            for i, it in enumerate(self._intents):
                if it.mode not in (IntentMode.GOTO_POINT, IntentMode.BOMB_POINT):
                    gg_list.append(np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32))
                elif it.mode == IntentMode.BOMB_POINT and self._find_live_bomb_xy(obs, i) is not None:
                    # Clear the pull beacon while a bomb is visibly ticking on screen (matches TwoLayerPolicy).
                    gg_list.append(np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32))
                else:
                    floating = bool(obs["player"][i, 7] > 0.5)
                    gg_list.append(
                        encode_geodesic_grid_np(
                            it,
                            obs["tiles"][i],
                            floating=floating,
                            dist_field=None if floating else self._dist_fields[i],
                        )
                    )
            goal_grid = np.stack(gg_list, axis=0)
        else:
            goal_grid = np.stack([encode_intent_grid_np(it) for it in self._intents], axis=0)
        return goal_vec, goal_grid

    def should_bootstrap_timeout(self) -> np.ndarray:
        """Return per-env mask: True for multi-waypoint nav episodes (where timeout is normal truncation)."""
        if self._is_nav_only is None:
            return np.zeros(0, dtype=bool)
        if self.reward_cfg.timeout_penalty == 0.0:
            return np.ones_like(self._is_nav_only, dtype=bool)
        return self._is_nav_only.copy()

    def reward(self, step: StepData) -> np.ndarray:
        """Base combat reward, preventing HP-potential cliffs when crossing a door into a new room."""
        assert step.probe is not None
        enemy_hp = step.probe.enemy_hp.astype(np.float64)
        n = len(enemy_hp)
        self._ensure_buffers(n)
        self._ensure_nav_buffers(n)
        assert self._init_hp is not None and self._prev_phi is not None and self._prev_probe_hp is not None
        assert self._nav_room_dmg is not None and self._last_pushes is not None and self._last_dmg_taken is not None

        # If a cleared room (prev enemy_hp == 0) transitions into a populated room (enemy_hp > 0) —
        # e.g., crossing an open door in Bucket 4 or revealing a lone Hallucination — re-latch `_init_hp`
        # and `_prev_phi` BEFORE `BaseCombatTask.reward` so `r_shape` never emits a massive negative cliff!
        entered_combat = (~step.reset) & (self._prev_probe_hp <= 0.0) & (enemy_hp > 0.0)
        if entered_combat.any():
            self._init_hp[entered_combat] = np.maximum(enemy_hp[entered_combat], 1.0)
            self._prev_phi[entered_combat] = 0.0
            self._nav_room_dmg[entered_combat] = 0.0

        if step.reset.any():
            self._nav_room_dmg[step.reset] = 0.0
        active = ~step.reset
        dmg_step = step.events.damage_taken.astype(np.float64)
        self._last_dmg_taken[:] = np.where(active, dmg_step, 0.0)
        self._nav_room_dmg[active] += dmg_step[active]
        if "pushes" in step.events:
            self._last_pushes[:] = step.events.pushes.astype(np.float64)
        else:
            self._last_pushes[:] = 0.0

        r = super().reward(step)
        self._prev_probe_hp[:] = enemy_hp

        if self._is_nav_only is not None and len(self._is_nav_only) == len(r) and self.reward_cfg.timeout_penalty > 0:
            # Refund timeout penalty on cleared multi-waypoint nav episodes (which have end_on=()).
            nav_to = self._is_nav_only & step.ended("time_limit")
            if nav_to.any():
                r = r.copy()
                r[nav_to] += float(self.reward_cfg.timeout_penalty)
        return r

    def step_goal_reward(
        self,
        prev_obs: Mapping[str, np.ndarray],
        next_obs: Mapping[str, np.ndarray],
        base_rew: np.ndarray,
        term: np.ndarray,
        trunc: np.ndarray,
        info: Mapping[str, Any],
    ) -> np.ndarray:
        """Add `GOTO_POINT` shortest-path potential + arrival/door bonuses, standoff shaping, and waypoint updates."""
        n = len(base_rew)
        self._ensure_nav_buffers(n)
        assert self._nav_init_dist is not None and self._nav_prev_phi is not None and self._is_nav_only is not None
        assert self._nav_in_combat is not None and self._nav_room_dmg is not None and self._last_pushes is not None
        assert self._last_dmg_taken is not None and self._bomb_planted is not None and self._bomb_good_plant is not None
        assert self._bomb_xy is not None and self._bomb_retreat_prev_phi is not None and self._bomb_dmg_during_fuse is not None

        rew = base_rew.astype(np.float32, copy=True)
        was_reset = info["reset"]
        gamma = float(self.reward_cfg.gamma)
        use_standoff = self.danger_close_px > 0.0 and self.danger_close_penalty > 0.0

        for i in range(n):
            if was_reset[i]:
                self._init_env_goal(i, next_obs)
                continue
            if term[i] or trunc[i]:
                continue

            enemies_now = int(round(float(next_obs["hud"][i, 7])))

            # If a Bucket-4 nav episode crossed a door into a combat room and just cleared it,
            # pay the full room-clear bonus (+ hitless bonus if untouched) and resume navigation!
            if self._is_nav_only[i] and self._nav_in_combat[i] and enemies_now == 0:
                self._nav_in_combat[i] = False
                hp = float(next_obs["player"][i, 9])
                max_hp = max(float(next_obs["player"][i, 10]), 1.0)
                hitless = self.reward_cfg.hitless_bonus if self._nav_room_dmg[i] <= 0.0 else 0.0
                rew[i] += float(
                    self.reward_cfg.clear_bonus
                    + self.reward_cfg.clean_hp_bonus * np.clip(hp / max_hp, 0.0, 1.0)
                    + hitless
                )
                px, py = float(next_obs["player"][i, 0]), float(next_obs["player"][i, 1])
                nxt_it, df, d0 = self._sample_waypoint(
                    next_obs["tiles"][i], next_obs["doors"][i], px, py, allow_doors=True
                )
                self._intents[i] = nxt_it
                self._dist_fields[i] = df
                self._nav_init_dist[i] = d0
                self._nav_prev_phi[i] = 0.0
                continue

            intent = self._intents[i]
            if intent.mode == IntentMode.BOMB_POINT:
                prev_px, prev_py = float(prev_obs["player"][i, 0]), float(prev_obs["player"][i, 1])
                px, py = float(next_obs["player"][i, 0]), float(next_obs["player"][i, 1])
                fresh = bool(next_obs["player"][i, 4] > 0.5)
                jumped = abs(px - prev_px) > 350.0 or abs(py - prev_py) > 250.0
                if fresh or jumped:
                    rew[i] -= self.wrong_door_penalty
                    self._bomb_planted[i] = False
                    self._bomb_good_plant[i] = False
                    if enemies_now > 0:
                        self._intents[i] = Intent.combat(label="clear_new_room")
                        self._dist_fields[i] = None
                        self._nav_prev_phi[i] = 0.0
                        if self._is_nav_only[i]:
                            self._nav_in_combat[i] = True
                            self._nav_room_dmg[i] = 0.0
                    else:
                        pushes_left = int(round(float(next_obs["player"][i, 13])))
                        if pushes_left > 0:
                            nxt_it, df, d0 = self._sample_bomb_target(next_obs["tiles"][i], next_obs["doors"][i], px, py)
                            self._intents[i] = nxt_it
                            self._dist_fields[i] = df
                            self._nav_init_dist[i] = d0
                            self._nav_prev_phi[i] = 0.0
                        else:
                            # Out of bombs after crossing accidentally -> hold with no free waypoint farming
                            self._intents[i] = Intent.combat(label="out_of_bombs")
                            self._dist_fields[i] = None
                            self._nav_prev_phi[i] = 0.0
                    continue

                live_bomb = self._find_live_bomb_xy(next_obs, i)
                if not self._bomb_planted[i]:
                    # Phase 1: approach bomb target via fair geodesic potential
                    d_now = _nav_distance_px(self._dist_fields[i], px, py, intent.target_x, intent.target_y)
                    init_d = max(float(self._nav_init_dist[i]), 64.0)
                    curr_phi = self.nav_potential * (1.0 - min(d_now, init_d) / init_d)
                    rew[i] += float(gamma * curr_phi - self._nav_prev_phi[i])
                    self._nav_prev_phi[i] = curr_phi

                    if self._last_pushes[i] > 0.0:
                        bx, by = live_bomb if live_bomb is not None else (px, py)
                        d_plant = float(np.hypot(bx - intent.target_x, by - intent.target_y))
                        is_wall = intent.target_kind == "secret_wall"
                        good_r = 112.0 if is_wall else 100.0
                        max_r = 138.0 if is_wall else 122.0
                        if d_plant <= good_r:
                            rew[i] += self.bomb_plant_bonus
                            self._bomb_good_plant[i] = True
                        elif d_plant <= max_r:
                            rew[i] += 0.5 * self.bomb_plant_bonus
                            self._bomb_good_plant[i] = True
                        else:
                            rew[i] -= self.bomb_bad_penalty
                            self._bomb_good_plant[i] = False
                        self._bomb_planted[i] = True
                        self._bomb_xy[i, 0] = bx
                        self._bomb_xy[i, 1] = by
                        self._bomb_dmg_during_fuse[i] = 0.0
                        d_ret = float(np.hypot(px - bx, py - by))
                        self._bomb_retreat_prev_phi[i] = self.bomb_retreat_potential * min(d_ret / 165.0, 1.0)
                else:
                    # Phase 2: retreat safely outside 118 px blast radius until fuse finishes
                    self._bomb_dmg_during_fuse[i] += float(self._last_dmg_taken[i])
                    if self._last_pushes[i] > 0.0:
                        rew[i] -= self.bomb_bad_penalty  # strongly penalize double-bombing while one is ticking
                    if live_bomb is not None:
                        bx, by = live_bomb
                        self._bomb_xy[i, 0] = bx
                        self._bomb_xy[i, 1] = by
                        # Only pay retreat shaping for a GOOD placement (prevents step-0 dump-and-retreat farming!)
                        if self._bomb_good_plant[i]:
                            d_ret = float(np.hypot(px - bx, py - by))
                            curr_ret = self.bomb_retreat_potential * min(d_ret / 165.0, 1.0)
                            rew[i] += float(gamma * curr_ret - self._bomb_retreat_prev_phi[i])
                            self._bomb_retreat_prev_phi[i] = curr_ret
                    else:
                        # Bomb just detonated! Pay clean-bomb bonus if well-placed, target hit, and 0 self-damage.
                        target_ok = bool(self._bomb_good_plant[i])
                        if intent.target_kind == "rock":
                            tc = int(np.clip(intent.target_x // TILE_PX, 0, GRID_COLS - 1))
                            tr = int(np.clip(intent.target_y // TILE_PX, 0, GRID_ROWS - 1))
                            target_ok = target_ok and (int(next_obs["tiles"][i, tr, tc]) == 0)
                        clean = target_ok and self._bomb_dmg_during_fuse[i] <= 0.0
                        if clean:
                            rew[i] += self.bomb_clean_bonus
                        self._bomb_planted[i] = False
                        self._bomb_good_plant[i] = False
                        self._bomb_retreat_prev_phi[i] = 0.0
                        self._bomb_dmg_during_fuse[i] = 0.0

                        pushes_left = int(round(float(next_obs["player"][i, 13])))
                        if pushes_left > 0:
                            nxt_it, df, d0 = self._sample_bomb_target(next_obs["tiles"][i], next_obs["doors"][i], px, py)
                            self._intents[i] = nxt_it
                            self._dist_fields[i] = df
                            self._nav_init_dist[i] = d0
                            self._nav_prev_phi[i] = 0.0
                        elif clean:
                            # Only unlock a follow-up GOTO_POINT exit/waypoint after a CLEAN bomb (no dump-to-farm!)
                            nxt_it, df, d0 = self._sample_waypoint(next_obs["tiles"][i], next_obs["doors"][i], px, py, allow_doors=True)
                            self._intents[i] = nxt_it
                            self._dist_fields[i] = df
                            self._nav_init_dist[i] = d0
                            self._nav_prev_phi[i] = 0.0
                        else:
                            self._intents[i] = Intent.combat(label="out_of_bombs")
                            self._dist_fields[i] = None
                            self._nav_prev_phi[i] = 0.0
                continue

            if intent.mode != IntentMode.GOTO_POINT:
                # Gentle standoff shaping in COMBAT: discourage hugging live enemies inside danger_close_px + r
                if enemies_now > 0:
                    en = next_obs["enemies"][i]
                    alive = en[:, 0] > 0.5
                    if alive.any():
                        px, py = float(next_obs["player"][i, 0]), float(next_obs["player"][i, 1])
                        if use_standoff and float(next_obs["player"][i, 6]) < 0.5:
                            dists = np.hypot(en[alive, 1] - px, en[alive, 2] - py)
                            thresh = self.danger_close_px + np.maximum(en[alive, 6], 0.0)
                            prox = np.clip(1.0 - dists / np.maximum(thresh, 1.0), 0.0, 1.0)
                            max_prox = float(prox.max())
                            if max_prox > 0.0:
                                rew[i] -= float(self.danger_close_penalty * max_prox)
                        # Gentle boss engagement shaping: discourage wall-camping outside effective shot range
                        if self.boss_engage_penalty > 0.0 and float(next_obs["hud"][i, 3]) > 0.5 and self._boss_body_ids:
                            en_alive = en[alive]
                            is_boss_body = np.isin(np.rint(en_alive[:, 0]).astype(np.int32), self._boss_body_ids)
                            if is_boss_body.any():
                                b_rows = en_alive[is_boss_body]
                                b_dists = np.hypot(b_rows[:, 1] - px, b_rows[:, 2] - py)
                                k_min = int(np.argmin(b_dists))
                                d_boss = float(b_dists[k_min])
                                b_r = max(float(b_rows[k_min, 6]), 0.0)
                                p_range = float(next_obs["player"][i, 19]) if float(next_obs["player"][i, 15]) > 0.5 else 320.0
                                eff_range = max(160.0, p_range + b_r - 24.0)
                                if d_boss > eff_range:
                                    rew[i] -= float(self.boss_engage_penalty * min((d_boss - eff_range) / 180.0, 1.0))
                continue

            prev_px, prev_py = float(prev_obs["player"][i, 0]), float(prev_obs["player"][i, 1])
            px, py = float(next_obs["player"][i, 0]), float(next_obs["player"][i, 1])
            fresh = bool(next_obs["player"][i, 4] > 0.5)
            jumped = abs(px - prev_px) > 350.0 or abs(py - prev_py) > 250.0
            crossed_room = fresh or jumped

            # Small penalty for wasting Force Push in a cleared nav room
            if enemies_now == 0 and self._last_pushes[i] > 0.0:
                rew[i] -= self.nav_push_penalty

            if crossed_room:
                # Check if we intended to exit through that door!
                crossed_dir: str | None = None
                if px - prev_px > 350.0:
                    crossed_dir = "left"
                elif px - prev_px < -350.0:
                    crossed_dir = "right"
                elif py - prev_py > 250.0:
                    crossed_dir = "up"
                elif py - prev_py < -250.0:
                    crossed_dir = "down"

                if intent.target_kind == "door" and (crossed_dir is None or crossed_dir == intent.door_dir):
                    rew[i] += self.door_exit_bonus
                else:
                    rew[i] -= self.wrong_door_penalty

                # In the new room: if enemies appeared, flip to rewarded COMBAT; else sample next waypoint!
                if enemies_now > 0:
                    self._intents[i] = Intent.combat(label="clear_new_room")
                    self._dist_fields[i] = None
                    self._nav_prev_phi[i] = 0.0
                    if self._is_nav_only[i]:
                        self._nav_in_combat[i] = True
                        self._nav_room_dmg[i] = 0.0
                else:
                    nxt_it, df, d0 = self._sample_waypoint(
                        next_obs["tiles"][i], next_obs["doors"][i], px, py, allow_doors=bool(self._is_nav_only[i])
                    )
                    self._intents[i] = nxt_it
                    self._dist_fields[i] = df
                    self._nav_init_dist[i] = d0
                    self._nav_prev_phi[i] = 0.0
                continue

            # Normal in-room progress toward (target_x, target_y)
            d_now = _nav_distance_px(self._dist_fields[i], px, py, intent.target_x, intent.target_y)
            euclid = float(np.hypot(intent.target_x - px, intent.target_y - py))
            init_d = max(float(self._nav_init_dist[i]), 64.0)
            curr_phi = self.nav_potential * (1.0 - min(d_now, init_d) / init_d)
            rew[i] += float(gamma * curr_phi - self._nav_prev_phi[i])
            self._nav_prev_phi[i] = curr_phi

            # Waypoint arrival (non-door target)
            if intent.target_kind != "door" and euclid <= self.arrival_radius:
                rew[i] += self.waypoint_bonus
                if self._is_nav_only[i]:
                    nxt_it, df, d0 = self._sample_waypoint(
                        next_obs["tiles"][i],
                        next_obs["doors"][i],
                        px,
                        py,
                        allow_doors=True,
                        prefer_boss_points=self._env_special_nav.get(i, False),
                    )
                    self._intents[i] = nxt_it
                    self._dist_fields[i] = df
                    self._nav_init_dist[i] = d0
                    self._nav_prev_phi[i] = 0.0
                else:
                    # Contested navigation bucket: reached waypoint -> switch cleanly into COMBAT to finish room!
                    self._intents[i] = Intent.combat(label="finish_room")
                    self._dist_fields[i] = None
                    self._nav_prev_phi[i] = 0.0

        return rew

    def describe(self) -> dict[str, Any]:
        out = super().describe()
        out["weights"] = list(self.weights)
        out["randomize_door"] = self.randomize_door
        out["boss_scaffold_dps"] = self.boss_scaffold_dps
        out["nav_potential"] = self.nav_potential
        out["waypoint_bonus"] = self.waypoint_bonus
        out["door_exit_bonus"] = self.door_exit_bonus
        out["low_hp_prob"] = self.low_hp_prob
        out["active_item_prob"] = self.active_item_prob
        out["passive_item_prob"] = self.passive_item_prob
        out["danger_close_px"] = self.danger_close_px
        out["danger_close_penalty"] = self.danger_close_penalty
        out["maze_nav_prob"] = self.maze_nav_prob
        out["boss_waypoint_prob"] = self.boss_waypoint_prob
        out["nav_randomize_state"] = self.nav_randomize_state
        out["goal_grid_mode"] = self.goal_grid_mode
        out["bomb_wall_prob"] = self.bomb_wall_prob
        out["bomb_plant_bonus"] = self.bomb_plant_bonus
        out["bomb_clean_bonus"] = self.bomb_clean_bonus
        out["bomb_bad_penalty"] = self.bomb_bad_penalty
        out["bomb_retreat_potential"] = self.bomb_retreat_potential
        return out


class Goal2Floor2Task(Goal1CerebellumTask):
    """Goal 2 (`obs_v6`, `goal_dim = 10`) curriculum for Floor 2 (Legacy Codebase) + sequential Floor 1 -> 2.

    Extends `Goal1CerebellumTask` with an 8-bucket mixture emphasizing Floor-2 enemies (`merge_conflict`,
    `zombie_process`, `graphics_glitch`, `stack_trace`, etc.) and both Floor-2 bosses (`infinite_loop` with
    DPS/HP scaffold + `rogue_swarm`), while retaining strong Floor-1 combat/boss rehearsal, geodesic nav,
    and `BOMB_POINT` secret-wall/rock demolition.

    Buckets (default weights = 0.14, 0.28, 0.20, 0.08, 0.06, 0.02, 0.12, 0.10):
      0 (Floor-1 rehearsal):         Floor-1 non-boss rooms + Monolith (25%) + Stakeholder (25%)
      1 (Floor-2 Legacy combat):     2-5 Floor-2 enemies on generated/obstacle/hazard layouts (low-HP + items)
      2 (Infinite Loop standard):    Floor-2 `boss="infinite_loop"` (390 HP)
      3 (Infinite Loop scaffold):    Floor-2 `boss="infinite_loop"` with fair Floor-1/2 DPS & HP scaffold
      4 (Rogue Swarm standard):      Floor-2 `boss="rogue_swarm"` (4x104 HP)
      5 (Rogue Swarm scaffold):      Floor-2 `boss="rogue_swarm"` with fair Floor-1/2 DPS & HP scaffold
      6 (Geodesic nav):              75% cleared maze/door/boss-point nav + 25% contested Floor-2 nav
      7 (BOMB_POINT):                Cleared-room wall-crack & rock/prop bomb-and-retreat cycles
    """

    name = "goal2_floor2"

    def __init__(
        self,
        reward_cfg: RewardConfig | None = None,
        *,
        weights: Sequence[float] = (0.14, 0.28, 0.20, 0.08, 0.06, 0.02, 0.12, 0.10),
        **kwargs: Any,
    ):
        w = np.asarray(weights, dtype=np.float64)
        if len(w) != 8 or (w < 0).any() or w.sum() <= 0:
            raise ValueError(f"Goal2Floor2Task expects 8 non-negative weights summing > 0, got {weights}")
        super().__init__(reward_cfg=reward_cfg, weights=(0.24, 0.16, 0.10, 0.02, 0.22, 0.10, 0.16), **kwargs)
        self.weights = tuple((w / w.sum()).tolist())
        self._env_nav_mode: dict[int, str] = {}  # "combat" | "cleared_nav" | "contested_nav" | "bomb"

    def scenario(self, rng: np.random.Generator, env_index: int, episode_index: int) -> Scenario:
        bucket = int(rng.choice(8, p=self.weights))
        self._env_bucket[env_index] = bucket
        self._env_special_nav[env_index] = False
        self._env_nav_mode[env_index] = "combat"
        door = self._pick_door(rng)

        if bucket == 0:
            # Floor-1 rehearsal (50% non-boss rooms, 25% Monolith, 25% Stakeholder)
            sub = float(rng.random())
            if sub < 0.25:
                layout = str(SPECIAL_LAYOUTS[int(rng.integers(0, len(SPECIAL_LAYOUTS)))])
                return TestRoom(
                    depth=1, boss="monolith", layout=layout, door=door,
                    player=self._augment_player(rng, None, allow_passive=True),
                    end_on=("boss_kill",), max_play_frames=self.boss_max_play_frames,
                )
            if sub < 0.50:
                layout = str(SPECIAL_LAYOUTS[int(rng.integers(0, len(SPECIAL_LAYOUTS)))])
                return TestRoom(
                    depth=1, boss="stakeholder", layout=layout, door=door,
                    player=self._augment_player(rng, None, allow_passive=True),
                    end_on=("boss_kill",), max_play_frames=self.boss_max_play_frames,
                )
            sc = self._combat_rehearsal.scenario(rng, env_index, episode_index)
            if isinstance(sc, TestRoom):
                p_base = sc.player if isinstance(sc.player, Player) else None
                aug = self._augment_player(rng, p_base, allow_passive=True)
                if aug is not sc.player:
                    return TestRoom(
                        seed=sc.seed, depth=sc.depth, enemies=sc.enemies, boss=sc.boss,
                        layout=sc.layout, door=sc.door, player=aug, end_on=sc.end_on,
                        max_play_frames=sc.max_play_frames,
                    )
            return sc

        if bucket == 1:
            # Floor-2 Legacy Codebase combat rooms (all 13 Floor-2 enemies incl. HUD glitch & Stack Trace!)
            lay_roll = float(rng.random())
            if lay_roll < 0.45:
                layout: Any = "generated"
            elif lay_roll < 0.75:
                layout = str(OBSTACLE_LAYOUTS[int(rng.integers(0, len(OBSTACLE_LAYOUTS)))])
            else:
                layout = str(HAZARD_LAYOUTS[int(rng.integers(0, len(HAZARD_LAYOUTS)))])
            n_en = int(rng.integers(2, 5))
            en_list = [str(rng.choice(FLOOR2_ENEMIES, p=FLOOR2_ENEMY_WEIGHTS)) for _ in range(n_en)]
            if rng.random() < 0.25:
                en_list.append("hallucination")
            player: Player | None = (
                Player(health=int(rng.choice([2, 3, 4, 6], p=[0.25, 0.35, 0.25, 0.15])), max_health=6)
                if rng.random() < self.low_hp_prob
                else None
            )
            player = self._augment_player(rng, player, allow_passive=True)
            return TestRoom(
                depth=2, enemies=tuple(en_list), layout=layout, door=door,
                player=player, end_on=("room_clear",), max_play_frames=self.max_play_frames,
            )

        if bucket in (2, 3):
            # Floor-2 Boss: The Infinite Loop (standard vs fair Floor-1/2 DPS+HP scaffold)
            layout = str(SPECIAL_LAYOUTS[int(rng.integers(0, len(SPECIAL_LAYOUTS)))])
            if bucket == 3:
                dps_pool = (
                    ("stack_overflow",),
                    ("prompt_caching",),
                    ("stack_overflow", "mech_keyboard"),
                    ("benchmark_overfitting",),
                    ("stack_overflow", "prompt_caching"),
                )
                dps_items = dps_pool[int(rng.integers(0, len(dps_pool)))]
                pushes = int(rng.choice([0, 1, 2], p=[0.20, 0.60, 0.20]))
                p_base = Player(items=dps_items, health=8, max_health=8, guardrails=2, pushes=pushes)
                player = self._augment_player(rng, p_base, allow_passive=False)
            else:
                player = self._augment_player(rng, None, allow_passive=True)
            return TestRoom(
                depth=2, boss="infinite_loop", layout=layout, door=door,
                player=player, end_on=("boss_kill",), max_play_frames=self.boss_max_play_frames,
            )

        if bucket in (4, 5):
            # Floor-2 Boss: Rogue Agent Swarm (standard vs scaffold)
            layout = str(SPECIAL_LAYOUTS[int(rng.integers(0, len(SPECIAL_LAYOUTS)))])
            if bucket == 5:
                dps_items = (("stack_overflow",), ("prompt_caching",), ("benchmark_overfitting",))[int(rng.integers(0, 3))]
                p_base = Player(items=dps_items, health=8, max_health=8, guardrails=2, pushes=1)
                player = self._augment_player(rng, p_base, allow_passive=False)
            else:
                player = self._augment_player(rng, None, allow_passive=True)
            return TestRoom(
                depth=2, boss="rogue_swarm", layout=layout, door=door,
                player=player, end_on=("boss_kill",), max_play_frames=self.boss_max_play_frames,
            )

        if bucket == 6:
            # Geodesic nav: 75% cleared maze/door/boss-point nav, 25% contested Floor-2 enemy nav
            depth = int(rng.choice([1, 2]))
            if rng.random() < 0.75:
                self._env_nav_mode[env_index] = "cleared_nav"
                lay_roll = float(rng.random())
                if lay_roll < self.maze_nav_prob:
                    layout = str(MAZE_NAV_LAYOUTS[int(rng.integers(0, len(MAZE_NAV_LAYOUTS)))])
                elif lay_roll < 0.85:
                    layout = str(OBSTACLE_LAYOUTS[int(rng.integers(0, len(OBSTACLE_LAYOUTS)))])
                else:
                    layout = str(SPECIAL_LAYOUTS[int(rng.integers(0, len(SPECIAL_LAYOUTS)))])
                    self._env_special_nav[env_index] = True
                max_hp = int(rng.choice([6, 6, 6, 8]))
                hp = int(rng.integers(1, max_hp + 1))
                nav_player = Player(
                    health=hp, max_health=max_hp,
                    guardrails=int(rng.choice([0, 0, 1, 2])),
                    credits=int(rng.integers(0, 20)),
                    pushes=int(rng.integers(0, 4)),
                    approvals=int(rng.integers(0, 3)),
                )
                return TestRoom(
                    depth=depth, enemies=(), layout=layout, door=door,
                    player=self._augment_player(rng, nav_player, allow_passive=True),
                    end_on=(), max_play_frames=self.nav_max_play_frames,
                )
            self._env_nav_mode[env_index] = "contested_nav"
            layout = str(OBSTACLE_LAYOUTS[int(rng.integers(0, len(OBSTACLE_LAYOUTS)))])
            n_en = int(rng.integers(1, 4))
            en_list = [str(rng.choice(FLOOR2_ENEMIES, p=FLOOR2_ENEMY_WEIGHTS)) for _ in range(n_en)]
            return TestRoom(
                depth=2, enemies=tuple(en_list), layout=layout, door=door,
                player=self._augment_player(rng, None, allow_passive=True),
                end_on=("room_clear",), max_play_frames=self.max_play_frames,
            )

        # Bucket 7: Cleared-room BOMB_POINT (wall-crack secret doors & rock/prop demolition + safe retreat)
        self._env_nav_mode[env_index] = "bomb"
        depth = int(rng.choice([1, 2]))
        lay_roll = float(rng.random())
        if lay_roll < 0.45:
            layout = str(OBSTACLE_LAYOUTS[int(rng.integers(0, len(OBSTACLE_LAYOUTS)))])
        elif lay_roll < 0.80:
            layout = str(MAZE_NAV_LAYOUTS[int(rng.integers(0, len(MAZE_NAV_LAYOUTS)))])
        else:
            layout = str(LIGHT_LAYOUTS[int(rng.integers(0, len(LIGHT_LAYOUTS)))])
        max_hp = int(rng.choice([6, 6, 6, 8]))
        hp = int(rng.integers(2, max_hp + 1))
        bomb_player = Player(
            health=hp, max_health=max_hp,
            guardrails=int(rng.choice([0, 0, 1, 2])),
            credits=int(rng.integers(0, 20)),
            pushes=int(rng.choice([1, 2, 2, 3])),
            approvals=int(rng.integers(0, 3)),
        )
        return TestRoom(
            depth=depth, enemies=(), layout=layout, door=door,
            player=self._augment_player(rng, bomb_player, allow_passive=True),
            end_on=(), max_play_frames=self.bomb_max_play_frames,
        )

    def _init_env_goal(self, i: int, obs: Mapping[str, np.ndarray]) -> None:
        assert self._nav_init_dist is not None and self._nav_prev_phi is not None and self._is_nav_only is not None
        assert self._nav_in_combat is not None and self._nav_room_dmg is not None
        assert self._bomb_planted is not None and self._bomb_good_plant is not None
        assert self._bomb_retreat_prev_phi is not None and self._bomb_dmg_during_fuse is not None
        mode = self._env_nav_mode.get(i, "combat")
        self._nav_in_combat[i] = False
        self._nav_room_dmg[i] = 0.0
        self._bomb_planted[i] = False
        self._bomb_good_plant[i] = False
        self._bomb_retreat_prev_phi[i] = 0.0
        self._bomb_dmg_during_fuse[i] = 0.0
        px, py = float(obs["player"][i, 0]), float(obs["player"][i, 1])
        if mode == "bomb":
            intent, df, d0 = self._sample_bomb_target(obs["tiles"][i], obs["doors"][i], px, py)
            self._intents[i] = intent
            self._dist_fields[i] = df
            self._nav_init_dist[i] = d0
            self._nav_prev_phi[i] = 0.0
            self._is_nav_only[i] = True
        elif mode in ("cleared_nav", "contested_nav"):
            cleared = mode == "cleared_nav"
            intent, df, d0 = self._sample_waypoint(
                obs["tiles"][i], obs["doors"][i], px, py,
                allow_doors=cleared,
                prefer_boss_points=(cleared and self._env_special_nav.get(i, False)),
            )
            self._intents[i] = intent
            self._dist_fields[i] = df
            self._nav_init_dist[i] = d0
            self._nav_prev_phi[i] = 0.0
            self._is_nav_only[i] = cleared
        else:
            self._intents[i] = Intent.combat(label="clear_room")
            self._dist_fields[i] = None
            self._nav_init_dist[i] = 1.0
            self._nav_prev_phi[i] = 0.0
            self._is_nav_only[i] = False


class Goal3Floor3Task(Goal2Floor2Task):
    """Goal 3 (`obs_v7`, `goal_dim = 10`) curriculum for Floor 3 (Forgotten Branches) + sequential Floor 1 -> 3.

    Extends `Goal2Floor2Task` with an 8-bucket mixture focused on `boss="octopus_merge"` (standard + Phase-2
    DPS/HP scaffold) and Floor-3 Forgotten Branches combat (`cherry_pick` pairs, `stale_branch`, `detached_head` +
    `detached_head_tag`, `orphan_commit`, etc.), while rehearsing Floor 1, Floor 2 (`infinite_loop` + `rogue_swarm`),
    geodesic nav, and `BOMB_POINT`.

    Buckets (default weights = 0.10, 0.14, 0.24, 0.26, 0.08, 0.04, 0.08, 0.06):
      0 (Floor-1 rehearsal):         40% non-boss F1, 30% Monolith, 30% Stakeholder
      1 (Floor-2 rehearsal):         45% F2 combat, 45% Infinite Loop, 10% Rogue Swarm
      2 (Floor-3 Branches combat):   2-5 Floor-3 enemies (+ optional cherry pair / orphan_commit / hallucination)
      3 (Octopus Merge standard):    Floor-3 `boss="octopus_merge"` (480 HP)
      4 (Octopus Merge scaffold):    Floor-3 `boss="octopus_merge"` with fair F1-F3 DPS & HP scaffold
      5 (Infinite Loop extra):       Floor-2 `boss="infinite_loop"` rehearsal
      6 (Geodesic nav):              75% cleared maze/door/boss-point nav + 25% contested Floor-3 nav
      7 (BOMB_POINT):                Cleared-room wall-crack & rock/prop bomb-and-retreat cycles
    """

    name = "goal3_floor3"

    def __init__(
        self,
        reward_cfg: RewardConfig | None = None,
        *,
        weights: Sequence[float] = (0.10, 0.14, 0.24, 0.26, 0.08, 0.04, 0.08, 0.06),
        **kwargs: Any,
    ):
        w = np.asarray(weights, dtype=np.float64)
        if len(w) != 8 or (w < 0).any() or w.sum() <= 0:
            raise ValueError(f"Goal3Floor3Task expects 8 non-negative weights summing > 0, got {weights}")
        super().__init__(reward_cfg=reward_cfg, weights=(0.14, 0.28, 0.20, 0.08, 0.06, 0.02, 0.12, 0.10), **kwargs)
        self.weights = tuple((w / w.sum()).tolist())

    def scenario(self, rng: np.random.Generator, env_index: int, episode_index: int) -> Scenario:
        bucket = int(rng.choice(8, p=self.weights))
        self._env_bucket[env_index] = bucket
        self._env_special_nav[env_index] = False
        self._env_nav_mode[env_index] = "combat"
        door = self._pick_door(rng)

        if bucket == 0:
            # Floor-1 rehearsal (40% non-boss, 30% Monolith, 30% Stakeholder)
            sub = float(rng.random())
            if sub < 0.30:
                layout = str(SPECIAL_LAYOUTS[int(rng.integers(0, len(SPECIAL_LAYOUTS)))])
                return TestRoom(
                    depth=1, boss="monolith", layout=layout, door=door,
                    player=self._augment_player(rng, None, allow_passive=True),
                    end_on=("boss_kill",), max_play_frames=self.boss_max_play_frames,
                )
            if sub < 0.60:
                layout = str(SPECIAL_LAYOUTS[int(rng.integers(0, len(SPECIAL_LAYOUTS)))])
                return TestRoom(
                    depth=1, boss="stakeholder", layout=layout, door=door,
                    player=self._augment_player(rng, None, allow_passive=True),
                    end_on=("boss_kill",), max_play_frames=self.boss_max_play_frames,
                )
            sc = self._combat_rehearsal.scenario(rng, env_index, episode_index)
            if isinstance(sc, TestRoom):
                p_base = sc.player if isinstance(sc.player, Player) else None
                aug = self._augment_player(rng, p_base, allow_passive=True)
                if aug is not sc.player:
                    return TestRoom(
                        seed=sc.seed, depth=sc.depth, enemies=sc.enemies, boss=sc.boss,
                        layout=sc.layout, door=sc.door, player=aug, end_on=sc.end_on,
                        max_play_frames=sc.max_play_frames,
                    )
            return sc

        if bucket == 1:
            # Floor-2 rehearsal (45% F2 combat, 45% Infinite Loop, 10% Rogue Swarm)
            sub = float(rng.random())
            if sub < 0.45:
                layout = str(SPECIAL_LAYOUTS[int(rng.integers(0, len(SPECIAL_LAYOUTS)))])
                return TestRoom(
                    depth=2, boss="infinite_loop", layout=layout, door=door,
                    player=self._augment_player(rng, None, allow_passive=True),
                    end_on=("boss_kill",), max_play_frames=self.boss_max_play_frames,
                )
            if sub < 0.55:
                layout = str(SPECIAL_LAYOUTS[int(rng.integers(0, len(SPECIAL_LAYOUTS)))])
                return TestRoom(
                    depth=2, boss="rogue_swarm", layout=layout, door=door,
                    player=self._augment_player(rng, None, allow_passive=True),
                    end_on=("boss_kill",), max_play_frames=self.boss_max_play_frames,
                )
            lay_roll = float(rng.random())
            layout = (
                "generated" if lay_roll < 0.45 else
                str(OBSTACLE_LAYOUTS[int(rng.integers(0, len(OBSTACLE_LAYOUTS)))]) if lay_roll < 0.75 else
                str(HAZARD_LAYOUTS[int(rng.integers(0, len(HAZARD_LAYOUTS)))])
            )
            n_en = int(rng.integers(2, 5))
            en_list = [str(rng.choice(FLOOR2_ENEMIES, p=FLOOR2_ENEMY_WEIGHTS)) for _ in range(n_en)]
            return TestRoom(
                depth=2, enemies=tuple(en_list), layout=layout, door=door,
                player=self._augment_player(rng, None, allow_passive=True),
                end_on=("room_clear",), max_play_frames=self.max_play_frames,
            )

        if bucket == 2:
            # Floor-3 Forgotten Branches combat rooms
            lay_roll = float(rng.random())
            if lay_roll < 0.45:
                layout: Any = "generated"
            elif lay_roll < 0.75:
                layout = str(OBSTACLE_LAYOUTS[int(rng.integers(0, len(OBSTACLE_LAYOUTS)))])
            else:
                layout = str(HAZARD_LAYOUTS[int(rng.integers(0, len(HAZARD_LAYOUTS)))])
            n_en = int(rng.integers(2, 5))
            en_list: list[str] = []
            for _ in range(n_en):
                eid = str(rng.choice(FLOOR3_ENEMIES, p=FLOOR3_ENEMY_WEIGHTS))
                en_list.append(eid)
                if eid == "cherry_pick" and len(en_list) < 5:
                    en_list.append("cherry_pick")  # natural Cherry-Pick pair
            if rng.random() < 0.18:
                en_list.append("orphan_commit")
            if rng.random() < 0.15:
                en_list.append("hallucination")
            player: Player | None = (
                Player(health=int(rng.choice([2, 3, 4, 6], p=[0.25, 0.35, 0.25, 0.15])), max_health=6)
                if rng.random() < self.low_hp_prob
                else None
            )
            player = self._augment_player(rng, player, allow_passive=True)
            return TestRoom(
                depth=3, enemies=tuple(en_list), layout=layout, door=door,
                player=player, end_on=("room_clear",), max_play_frames=self.max_play_frames,
            )

        if bucket in (3, 4):
            # Floor-3 Boss: Octopus Merge (standard vs fair Floor-1-3 DPS+HP scaffold)
            layout = str(SPECIAL_LAYOUTS[int(rng.integers(0, len(SPECIAL_LAYOUTS)))])
            if bucket == 4:
                dps_pool = (
                    ("stack_overflow",),
                    ("prompt_caching",),
                    ("stack_overflow", "mech_keyboard"),
                    ("benchmark_overfitting",),
                    ("stack_overflow", "prompt_caching"),
                    ("confident_hallucination", "extra_gpu"),
                )
                dps_items = dps_pool[int(rng.integers(0, len(dps_pool)))]
                pushes = int(rng.choice([0, 1, 2], p=[0.20, 0.60, 0.20]))
                p_base = Player(items=dps_items, health=8, max_health=8, guardrails=2, pushes=pushes)
                player = self._augment_player(rng, p_base, allow_passive=False)
            else:
                player = self._augment_player(rng, None, allow_passive=True)
            return TestRoom(
                depth=3, boss="octopus_merge", layout=layout, door=door,
                player=player, end_on=("boss_kill",), max_play_frames=self.boss_max_play_frames,
            )

        if bucket == 5:
            # Extra Infinite Loop standard rehearsal
            layout = str(SPECIAL_LAYOUTS[int(rng.integers(0, len(SPECIAL_LAYOUTS)))])
            return TestRoom(
                depth=2, boss="infinite_loop", layout=layout, door=door,
                player=self._augment_player(rng, None, allow_passive=True),
                end_on=("boss_kill",), max_play_frames=self.boss_max_play_frames,
            )

        if bucket == 6:
            # Geodesic nav across depths 1-3: 75% cleared maze/door/boss-point nav, 25% contested F3 nav
            depth = int(rng.choice([1, 2, 3]))
            if rng.random() < 0.75:
                self._env_nav_mode[env_index] = "cleared_nav"
                lay_roll = float(rng.random())
                if lay_roll < self.maze_nav_prob:
                    layout = str(MAZE_NAV_LAYOUTS[int(rng.integers(0, len(MAZE_NAV_LAYOUTS)))])
                elif lay_roll < 0.85:
                    layout = str(OBSTACLE_LAYOUTS[int(rng.integers(0, len(OBSTACLE_LAYOUTS)))])
                else:
                    layout = str(SPECIAL_LAYOUTS[int(rng.integers(0, len(SPECIAL_LAYOUTS)))])
                    self._env_special_nav[env_index] = True
                max_hp = int(rng.choice([6, 6, 6, 8]))
                hp = int(rng.integers(1, max_hp + 1))
                nav_player = Player(
                    health=hp, max_health=max_hp,
                    guardrails=int(rng.choice([0, 0, 1, 2])),
                    credits=int(rng.integers(0, 20)),
                    pushes=int(rng.integers(0, 4)),
                    approvals=int(rng.integers(0, 3)),
                )
                return TestRoom(
                    depth=depth, enemies=(), layout=layout, door=door,
                    player=self._augment_player(rng, nav_player, allow_passive=True),
                    end_on=(), max_play_frames=self.nav_max_play_frames,
                )
            self._env_nav_mode[env_index] = "contested_nav"
            layout = str(OBSTACLE_LAYOUTS[int(rng.integers(0, len(OBSTACLE_LAYOUTS)))])
            n_en = int(rng.integers(1, 4))
            en_list = [str(rng.choice(FLOOR3_ENEMIES, p=FLOOR3_ENEMY_WEIGHTS)) for _ in range(n_en)]
            return TestRoom(
                depth=3, enemies=tuple(en_list), layout=layout, door=door,
                player=self._augment_player(rng, None, allow_passive=True),
                end_on=("room_clear",), max_play_frames=self.max_play_frames,
            )

        # Bucket 7: Cleared-room BOMB_POINT across depths 1-3
        self._env_nav_mode[env_index] = "bomb"
        depth = int(rng.choice([1, 2, 3]))
        lay_roll = float(rng.random())
        if lay_roll < 0.45:
            layout = str(OBSTACLE_LAYOUTS[int(rng.integers(0, len(OBSTACLE_LAYOUTS)))])
        elif lay_roll < 0.80:
            layout = str(MAZE_NAV_LAYOUTS[int(rng.integers(0, len(MAZE_NAV_LAYOUTS)))])
        else:
            layout = str(LIGHT_LAYOUTS[int(rng.integers(0, len(LIGHT_LAYOUTS)))])
        max_hp = int(rng.choice([6, 6, 6, 8]))
        hp = int(rng.integers(2, max_hp + 1))
        bomb_player = Player(
            health=hp, max_health=max_hp,
            guardrails=int(rng.choice([0, 0, 1, 2])),
            credits=int(rng.integers(0, 20)),
            pushes=int(rng.choice([1, 2, 2, 3])),
            approvals=int(rng.integers(0, 3)),
        )
        return TestRoom(
            depth=depth, enemies=(), layout=layout, door=door,
            player=self._augment_player(rng, bomb_player, allow_passive=True),
            end_on=(), max_play_frames=self.bomb_max_play_frames,
        )


class Goal4Floor45Task(Goal3Floor3Task):
    """Goal 4 (`obs_v8`, `goal_dim = 10`, `num_tile_hazards = 2`) curriculum for Floors 4 & 5 + sequential F1 -> F5.

    Covers Dependency Hell (Floor 4: `scope_creep`, `honeypot`, `rolling_release`), Production (Floor 5:
    `rate_limiter`, `port_scanner` + ports, `trojan`), and all 3 new bosses (`friday_deploy`, `reviewer`,
    `memory_hog` with `ReservedMemory` `tile_hazard`), while rehearsing Floors 1-3 (`infinite_loop`,
    `octopus_merge`, etc.), geodesic maze nav, and `BOMB_POINT`.

    Buckets (default weights = 0.12, 0.11, 0.14, 0.10, 0.18, 0.17, 0.12, 0.06):
      0 (F1-F3 rehearsal):         25% F1, 45% F2 (Infinite Loop heavy), 30% F3 (Octopus Merge heavy)
      1 (Floor-4 DepHell combat):  2-5 Floor-4 enemies (scope_creep, honeypot, rolling_release + carryover)
      2 (Floor-5 Prod combat):     2-5 Floor-5 enemies (rate_limiter, port_scanner, trojan + carryover)
      3 (Friday Deploy):           Depth 4/5 `boss="friday_deploy"` (70% standard / 30% F1-F4 scaffold)
      4 (Antagonistic Reviewer):   Depth 4/5 `boss="reviewer"` (65% standard / 35% F1-F4 scaffold)
      5 (The Memory Hog):          Depth 4/5 `boss="memory_hog"` (65% standard / 35% F1-F4 scaffold)
      6 (Geodesic nav):            75% cleared maze/door/boss-point nav (depths 1-5) + 25% contested F4/F5 nav
      7 (BOMB_POINT):              Cleared-room wall-crack & rock/prop bomb-and-retreat (depths 1-5)
    """

    name = "goal4_floor45"

    def __init__(
        self,
        reward_cfg: RewardConfig | None = None,
        *,
        weights: Sequence[float] = (0.12, 0.11, 0.14, 0.10, 0.18, 0.17, 0.12, 0.06),
        late_boss_max_play_frames: int = 9000,
        boss_scaffold_prob: float = 0.35,
        **kwargs: Any,
    ):
        w = np.asarray(weights, dtype=np.float64)
        if len(w) != 8 or (w < 0).any() or w.sum() <= 0:
            raise ValueError(f"Goal4Floor45Task expects 8 non-negative weights summing > 0, got {weights}")
        super().__init__(reward_cfg=reward_cfg, weights=(0.10, 0.14, 0.24, 0.26, 0.08, 0.04, 0.08, 0.06), **kwargs)
        self.weights = tuple((w / w.sum()).tolist())
        self.late_boss_max_play_frames = int(late_boss_max_play_frames)
        self.boss_scaffold_prob = float(boss_scaffold_prob)

    def _f45_boss_player(self, rng: np.random.Generator, scaffold_prob: float) -> Player | None:
        if rng.random() < scaffold_prob:
            dps_pool = (
                ("stack_overflow",),
                ("prompt_caching",),
                ("stack_overflow", "mech_keyboard"),
                ("benchmark_overfitting",),
                ("stack_overflow", "prompt_caching"),
                ("confident_hallucination", "extra_gpu"),
                ("copy_paste", "mech_keyboard"),
            )
            dps_items = dps_pool[int(rng.integers(0, len(dps_pool)))]
            pushes = int(rng.choice([0, 1, 2], p=[0.20, 0.60, 0.20]))
            p_base = Player(items=dps_items, health=8, max_health=8, guardrails=2, pushes=pushes)
            return self._augment_player(rng, p_base, allow_passive=False)
        return self._augment_player(rng, None, allow_passive=True)

    def scenario(self, rng: np.random.Generator, env_index: int, episode_index: int) -> Scenario:
        bucket = int(rng.choice(8, p=self.weights))
        self._env_bucket[env_index] = bucket
        self._env_special_nav[env_index] = False
        self._env_nav_mode[env_index] = "combat"
        door = self._pick_door(rng)

        if bucket == 0:
            # Floors 1-3 rehearsal: 25% F1, 45% F2 (Infinite Loop + F2 combat), 30% F3 (Octopus Merge + F3 combat)
            sub = float(rng.random())
            layout = str(SPECIAL_LAYOUTS[int(rng.integers(0, len(SPECIAL_LAYOUTS)))])
            if sub < 0.08:
                return TestRoom(
                    depth=1, boss="monolith", layout=layout, door=door,
                    player=self._augment_player(rng, None, allow_passive=True),
                    end_on=("boss_kill",), max_play_frames=self.boss_max_play_frames,
                )
            if sub < 0.16:
                return TestRoom(
                    depth=1, boss="stakeholder", layout=layout, door=door,
                    player=self._augment_player(rng, None, allow_passive=True),
                    end_on=("boss_kill",), max_play_frames=self.boss_max_play_frames,
                )
            if sub < 0.25:
                sc = self._combat_rehearsal.scenario(rng, env_index, episode_index)
                if isinstance(sc, TestRoom):
                    p_base = sc.player if isinstance(sc.player, Player) else None
                    aug = self._augment_player(rng, p_base, allow_passive=True)
                    if aug is not sc.player:
                        return TestRoom(
                            seed=sc.seed, depth=sc.depth, enemies=sc.enemies, boss=sc.boss,
                            layout=sc.layout, door=sc.door, player=aug, end_on=sc.end_on,
                            max_play_frames=sc.max_play_frames,
                        )
                return sc
            if sub < 0.55:
                return TestRoom(
                    depth=2, boss="infinite_loop", layout=layout, door=door,
                    player=self._augment_player(rng, None, allow_passive=True),
                    end_on=("boss_kill",), max_play_frames=self.boss_max_play_frames,
                )
            if sub < 0.60:
                return TestRoom(
                    depth=2, boss="rogue_swarm", layout=layout, door=door,
                    player=self._augment_player(rng, None, allow_passive=True),
                    end_on=("boss_kill",), max_play_frames=self.boss_max_play_frames,
                )
            if sub < 0.70:
                n_en = int(rng.integers(2, 5))
                en_list = [str(rng.choice(FLOOR2_ENEMIES, p=FLOOR2_ENEMY_WEIGHTS)) for _ in range(n_en)]
                lay = "generated" if rng.random() < 0.5 else str(OBSTACLE_LAYOUTS[int(rng.integers(0, len(OBSTACLE_LAYOUTS)))])
                return TestRoom(
                    depth=2, enemies=tuple(en_list), layout=lay, door=door,
                    player=self._augment_player(rng, None, allow_passive=True),
                    end_on=("room_clear",), max_play_frames=self.max_play_frames,
                )
            if sub < 0.90:
                return TestRoom(
                    depth=3, boss="octopus_merge", layout=layout, door=door,
                    player=self._augment_player(rng, None, allow_passive=True),
                    end_on=("boss_kill",), max_play_frames=self.boss_max_play_frames,
                )
            n_en = int(rng.integers(2, 5))
            en_list = [str(rng.choice(FLOOR3_ENEMIES, p=FLOOR3_ENEMY_WEIGHTS)) for _ in range(n_en)]
            lay = "generated" if rng.random() < 0.5 else str(OBSTACLE_LAYOUTS[int(rng.integers(0, len(OBSTACLE_LAYOUTS)))])
            return TestRoom(
                depth=3, enemies=tuple(en_list), layout=lay, door=door,
                player=self._augment_player(rng, None, allow_passive=True),
                end_on=("room_clear",), max_play_frames=self.max_play_frames,
            )

        if bucket == 1:
            # Floor-4 Dependency Hell combat
            lay_roll = float(rng.random())
            layout: Any = (
                "generated" if lay_roll < 0.45 else
                str(OBSTACLE_LAYOUTS[int(rng.integers(0, len(OBSTACLE_LAYOUTS)))]) if lay_roll < 0.75 else
                str(HAZARD_LAYOUTS[int(rng.integers(0, len(HAZARD_LAYOUTS)))])
            )
            n_en = int(rng.integers(2, 5))
            en_list = [str(rng.choice(FLOOR4_ENEMIES, p=FLOOR4_ENEMY_WEIGHTS)) for _ in range(n_en)]
            if rng.random() < 0.15:
                en_list.append("hallucination")
            player: Player | None = (
                Player(health=int(rng.choice([2, 3, 4, 6], p=[0.25, 0.35, 0.25, 0.15])), max_health=6)
                if rng.random() < self.low_hp_prob
                else None
            )
            return TestRoom(
                depth=4, enemies=tuple(en_list), layout=layout, door=door,
                player=self._augment_player(rng, player, allow_passive=True),
                end_on=("room_clear",), max_play_frames=self.max_play_frames,
            )

        if bucket == 2:
            # Floor-5 Production combat
            lay_roll = float(rng.random())
            layout = (
                "generated" if lay_roll < 0.45 else
                str(OBSTACLE_LAYOUTS[int(rng.integers(0, len(OBSTACLE_LAYOUTS)))]) if lay_roll < 0.75 else
                str(HAZARD_LAYOUTS[int(rng.integers(0, len(HAZARD_LAYOUTS)))])
            )
            n_en = int(rng.integers(2, 5))
            en_list = [str(rng.choice(FLOOR5_ENEMIES, p=FLOOR5_ENEMY_WEIGHTS)) for _ in range(n_en)]
            if all(e == "trojan" for e in en_list):
                en_list[0] = "rate_limiter"
            if rng.random() < 0.15:
                en_list.append("hallucination")
            player = (
                Player(health=int(rng.choice([2, 3, 4, 6], p=[0.25, 0.35, 0.25, 0.15])), max_health=6)
                if rng.random() < self.low_hp_prob
                else None
            )
            return TestRoom(
                depth=5, enemies=tuple(en_list), layout=layout, door=door,
                player=self._augment_player(rng, player, allow_passive=True),
                end_on=("room_clear",), max_play_frames=self.max_play_frames,
            )

        if bucket == 3:
            # Boss: Friday Deploy (depth 4/5)
            layout = str(SPECIAL_LAYOUTS[int(rng.integers(0, len(SPECIAL_LAYOUTS)))])
            depth = 4 if rng.random() < 0.65 else 5
            return TestRoom(
                depth=depth, boss="friday_deploy", layout=layout, door=door,
                player=self._f45_boss_player(rng, scaffold_prob=min(0.45, self.boss_scaffold_prob)),
                end_on=("boss_kill",), max_play_frames=self.boss_max_play_frames,
            )

        if bucket == 4:
            # Boss: The Antagonistic Reviewer (depth 4/5)
            layout = str(SPECIAL_LAYOUTS[int(rng.integers(0, len(SPECIAL_LAYOUTS)))])
            depth = 4 if rng.random() < 0.65 else 5
            return TestRoom(
                depth=depth, boss="reviewer", layout=layout, door=door,
                player=self._f45_boss_player(rng, scaffold_prob=self.boss_scaffold_prob),
                end_on=("boss_kill",), max_play_frames=self.late_boss_max_play_frames,
            )

        if bucket == 5:
            # Boss: The Memory Hog (depth 4/5)
            layout = str(SPECIAL_LAYOUTS[int(rng.integers(0, len(SPECIAL_LAYOUTS)))])
            depth = 4 if rng.random() < 0.65 else 5
            return TestRoom(
                depth=depth, boss="memory_hog", layout=layout, door=door,
                player=self._f45_boss_player(rng, scaffold_prob=self.boss_scaffold_prob),
                end_on=("boss_kill",), max_play_frames=self.late_boss_max_play_frames,
            )

        if bucket == 6:
            # Geodesic nav across depths 1-5 (heavy pit_island / rock_bands mazes to slash deep-floor timeouts)
            depth = int(rng.choice([1, 2, 3, 4, 5]))
            if rng.random() < 0.75:
                self._env_nav_mode[env_index] = "cleared_nav"
                lay_roll = float(rng.random())
                if lay_roll < self.maze_nav_prob:
                    layout = str(MAZE_NAV_LAYOUTS[int(rng.integers(0, len(MAZE_NAV_LAYOUTS)))])
                elif lay_roll < 0.85:
                    layout = str(OBSTACLE_LAYOUTS[int(rng.integers(0, len(OBSTACLE_LAYOUTS)))])
                else:
                    layout = str(SPECIAL_LAYOUTS[int(rng.integers(0, len(SPECIAL_LAYOUTS)))])
                    self._env_special_nav[env_index] = True
                max_hp = int(rng.choice([6, 6, 8, 10]))
                hp = int(rng.integers(1, max_hp + 1))
                nav_player = Player(
                    health=hp, max_health=max_hp,
                    guardrails=int(rng.choice([0, 0, 1, 2])),
                    credits=int(rng.integers(0, 20)),
                    pushes=int(rng.integers(0, 4)),
                    approvals=int(rng.integers(0, 3)),
                )
                return TestRoom(
                    depth=depth, enemies=(), layout=layout, door=door,
                    player=self._augment_player(rng, nav_player, allow_passive=True),
                    end_on=(), max_play_frames=self.nav_max_play_frames,
                )
            self._env_nav_mode[env_index] = "contested_nav"
            layout = str(OBSTACLE_LAYOUTS[int(rng.integers(0, len(OBSTACLE_LAYOUTS)))])
            c_depth = 4 if rng.random() < 0.5 else 5
            pool = FLOOR4_ENEMIES if c_depth == 4 else FLOOR5_ENEMIES
            w_pool = FLOOR4_ENEMY_WEIGHTS if c_depth == 4 else FLOOR5_ENEMY_WEIGHTS
            n_en = int(rng.integers(1, 4))
            en_list = [str(rng.choice(pool, p=w_pool)) for _ in range(n_en)]
            if all(e == "trojan" for e in en_list):
                en_list[0] = "rate_limiter"
            return TestRoom(
                depth=c_depth, enemies=tuple(en_list), layout=layout, door=door,
                player=self._augment_player(rng, None, allow_passive=True),
                end_on=("room_clear",), max_play_frames=self.max_play_frames,
            )

        # Bucket 7: Cleared-room BOMB_POINT across depths 1-5
        self._env_nav_mode[env_index] = "bomb"
        depth = int(rng.choice([1, 2, 3, 4, 5]))
        lay_roll = float(rng.random())
        if lay_roll < 0.45:
            layout = str(OBSTACLE_LAYOUTS[int(rng.integers(0, len(OBSTACLE_LAYOUTS)))])
        elif lay_roll < 0.80:
            layout = str(MAZE_NAV_LAYOUTS[int(rng.integers(0, len(MAZE_NAV_LAYOUTS)))])
        else:
            layout = str(LIGHT_LAYOUTS[int(rng.integers(0, len(LIGHT_LAYOUTS)))])
        max_hp = int(rng.choice([6, 6, 8, 10]))
        hp = int(rng.integers(2, max_hp + 1))
        bomb_player = Player(
            health=hp, max_health=max_hp,
            guardrails=int(rng.choice([0, 0, 1, 2])),
            credits=int(rng.integers(0, 20)),
            pushes=int(rng.choice([1, 2, 2, 3])),
            approvals=int(rng.integers(0, 3)),
        )
        return TestRoom(
            depth=depth, enemies=(), layout=layout, door=door,
            player=self._augment_player(rng, bomb_player, allow_passive=True),
            end_on=(), max_play_frames=self.bomb_max_play_frames,
        )


def make_task(name: str, reward_cfg: RewardConfig | None = None, **kwargs: Any) -> BaseCombatTask:
    """Create a Goal 0 / Goal 1 / Goal 2 / Goal 3 / Goal 4 training task by short name."""
    if name == "single_bug":
        return SingleBugTask(reward_cfg=reward_cfg, **kwargs)
    if name == "goal0_mix":
        return Goal0MixTask(reward_cfg=reward_cfg, **kwargs)
    if name == "goal0c_mix":
        return Goal0cMixTask(reward_cfg=reward_cfg, **kwargs)
    if name == "goal1_cerebellum":
        return Goal1CerebellumTask(reward_cfg=reward_cfg, **kwargs)
    if name == "goal2_floor2":
        return Goal2Floor2Task(reward_cfg=reward_cfg, **kwargs)
    if name == "goal3_floor3":
        return Goal3Floor3Task(reward_cfg=reward_cfg, **kwargs)
    if name == "goal4_floor45":
        return Goal4Floor45Task(reward_cfg=reward_cfg, **kwargs)
    return FixedScenarioCombatTask(name, reward_cfg=reward_cfg)
