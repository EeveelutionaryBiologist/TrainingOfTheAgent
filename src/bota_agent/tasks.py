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
from typing import Any, Sequence

import numpy as np

from bota_harness import EpisodeResult, Player, Scenario, StepData, Task, TestRoom, load_scenario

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
DOORS = ("up", "right", "down", "left")


@dataclass(frozen=True)
class RewardConfig:
    """Versioned Goal 0 reward parameters (recorded with every training run and checkpoint)."""

    version: int = 1
    gamma: float = 0.996                  # must match PPO gamma for exact potential-based invariance
    hp_potential: float = 1.0             # total normalized HP shaping across a normal room
    boss_hp_potential: float | None = None  # optional override for boss rooms (probe.boss_hp_max > 0); None = hp_potential
    kill_bonus: float = 0.0               # 0.0 prevents spawner farming
    clear_bonus: float = 3.0              # terminal win bonus on room_clear / boss_kill
    clean_hp_bonus: float = 1.2           # scaled by clamp(health / max_health, 0, 1) on win (= +0.2/half-heart at 6 HP)
    damage_taken_penalty: float = 0.4     # per half-heart lost
    death_penalty: float = 4.0            # flat death penalty
    timeout_penalty: float = 0.0          # optional terminal penalty on time_limit (0.0 = truncated bootstrap)
    time_penalty: float = 0.001           # per decision (~-0.9 over a 60 s timeout)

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

    def _ensure_buffers(self, n: int) -> None:
        if self._init_hp is None or len(self._init_hp) != n:
            self._init_hp = np.ones(n, dtype=np.float64)
            self._prev_phi = np.zeros(n, dtype=np.float64)
            self._pot_scale = np.full(n, float(self.reward_cfg.hp_potential), dtype=np.float64)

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
        m = np.ones(n, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        self._init_hp[m] = np.maximum(probe[m, idx_hp].astype(np.float64), 1.0)
        self._prev_phi[m] = 0.0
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

        if first_call:
            # Fallback if caller stepped without calling on_reset(): reconstruct initial HP from step 0.
            self._init_hp[:] = np.maximum(enemy_hp + step.events.damage_dealt.astype(np.float64), 1.0)
            self._prev_phi[:] = 0.0
            self._pot_scale[:] = self._scale_for_boss_max(boss_hp_max, n)

        # Environments that just autoreset on this step start a fresh episode with reward 0.
        reset = step.reset
        if reset.any():
            self._init_hp[reset] = np.maximum(enemy_hp[reset], 1.0)
            self._prev_phi[reset] = 0.0
            b_reset = boss_hp_max[reset] if boss_hp_max is not None else None
            self._pot_scale[reset] = self._scale_for_boss_max(b_reset, int(reset.sum()))

        # Active (non-reset) transitions: shifted potential Phi(s) = scale * (1 - enemy_hp / init_hp).
        curr_phi = self._pot_scale * (1.0 - enemy_hp / self._init_hp)
        r_shape = rc.gamma * curr_phi - self._prev_phi

        wins = step.ended("room_clear") | step.ended("boss_kill")
        deaths = step.ended("death")
        timeouts = step.ended("time_limit")

        hp = step.probe.health.astype(np.float64)
        max_hp = np.maximum(step.probe.max_health.astype(np.float64), 1.0)
        hp_frac = np.clip(hp / max_hp, 0.0, 1.0)

        r = (
            r_shape
            + rc.kill_bonus * step.events.kills.astype(np.float64)
            - rc.damage_taken_penalty * step.events.damage_taken.astype(np.float64)
            - rc.time_penalty
            + np.where(wins, rc.clear_bonus + rc.clean_hp_bonus * hp_frac, 0.0)
            - np.where(deaths, rc.death_penalty, 0.0)
            - np.where(timeouts, rc.timeout_penalty, 0.0)
        )

        # Update stored potential for active envs; zero reward for reset envs (and fault steps).
        active = ~reset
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


def make_task(name: str, reward_cfg: RewardConfig | None = None, **kwargs: Any) -> BaseCombatTask:
    """Create a Goal 0 training task by short name."""
    if name == "single_bug":
        return SingleBugTask(reward_cfg=reward_cfg, **kwargs)
    if name == "goal0_mix":
        return Goal0MixTask(reward_cfg=reward_cfg, **kwargs)
    if name == "goal0c_mix":
        return Goal0cMixTask(reward_cfg=reward_cfg, **kwargs)
    return FixedScenarioCombatTask(name, reward_cfg=reward_cfg)
