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

from .intent import DOOR_TARGET_XY, GRID_COLS, GRID_ROWS, INTENT_DIM, Intent, IntentMode, TILE_PX, encode_intent_batch_np, encode_intent_grid_np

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
    "rock_bands", "zigzag_blocks", "pit_cross", "pit_moat", "snake_pits",
    "rock_ring", "pit_lanes", "generated",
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


def _shortest_path_field(tiles: np.ndarray, target_col: int, target_row: int) -> np.ndarray:
    """Weighted shortest-path distance (in tile units) to `(target_col, target_row)` on the 9x15 tile grid.

    Floor(0) and door(6) cost 1.0; spikes(5) cost 6.0 (strongly prefers routing around spikes);
    walls/rocks/blocks/pits/props/cacti are impassable (inf). Runs in ~0.05 ms per waypoint.
    """
    dist = np.full((GRID_ROWS, GRID_COLS), np.inf, dtype=np.float64)
    dist[target_row, target_col] = 0.0
    pq: list[tuple[float, int, int]] = [(0.0, target_col, target_row)]
    while pq:
        d, c, r = heapq.heappop(pq)
        if d > dist[r, c]:
            continue
        for dc, dr in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            nc, nr = c + dc, r + dr
            if not (0 <= nc < GRID_COLS and 0 <= nr < GRID_ROWS):
                continue
            t = int(tiles[nr, nc])
            if t in (0, 6):
                step_cost = 1.0
            elif t == 5:
                step_cost = 6.0
            else:
                continue
            nd = d + step_cost
            if nd < dist[nr, nc]:
                dist[nr, nc] = nd
                heapq.heappush(pq, (nd, nc, nr))
    return dist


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
    ):
        super().__init__(reward_cfg)
        w = np.asarray(weights, dtype=np.float64)
        if len(w) != 6 or (w < 0).any() or w.sum() <= 0:
            raise ValueError(f"weights must be 6 non-negative numbers summing > 0, got {weights}")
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

        self._combat_rehearsal = Goal0cMixTask(
            reward_cfg=self.reward_cfg,
            weights=(0.45, 0.25, 0.30, 0.0, 0.0),
            max_play_frames=self.max_play_frames,
            randomize_door=self.randomize_door,
        )
        # Per-env bucket & navigation goal state (lazily sized to num_envs)
        self._env_bucket: dict[int, int] = {}
        self._intents: list[Intent] = []
        self._dist_fields: list[np.ndarray | None] = []
        self._nav_init_dist: np.ndarray | None = None
        self._nav_prev_phi: np.ndarray | None = None
        self._is_nav_only: np.ndarray | None = None
        self._prev_probe_hp: np.ndarray | None = None
        self._nav_in_combat: np.ndarray | None = None
        self._nav_rng = np.random.default_rng(12345)

    def _pick_door(self, rng: np.random.Generator) -> str | None:
        return str(DOORS[int(rng.integers(0, 4))]) if self.randomize_door else None

    def _ensure_nav_buffers(self, n: int) -> None:
        if len(self._intents) != n:
            self._intents = [Intent.combat() for _ in range(n)]
            self._dist_fields = [None for _ in range(n)]
            self._nav_init_dist = np.ones(n, dtype=np.float64)
            self._nav_prev_phi = np.zeros(n, dtype=np.float64)
            self._is_nav_only = np.zeros(n, dtype=bool)
            self._prev_probe_hp = np.zeros(n, dtype=np.float64)
            self._nav_in_combat = np.zeros(n, dtype=bool)

    def scenario(self, rng: np.random.Generator, env_index: int, episode_index: int) -> Scenario:
        bucket = int(rng.choice(6, p=self.weights))
        self._env_bucket[env_index] = bucket
        door = self._pick_door(rng)

        if bucket == 0:
            # Room combat rehearsal + Floor-1 generated/Hallucination rooms (clean low-chip focus)
            sub = float(rng.random())
            if sub < 0.40:
                return self._combat_rehearsal.scenario(rng, env_index, episode_index)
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
            player = Player(health=int(rng.choice([2, 3, 4, 6])), max_health=6) if rng.random() < 0.40 else None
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
            return TestRoom(
                depth=1,
                boss="monolith",
                layout=layout,
                door=door,
                end_on=("boss_kill",),
                max_play_frames=self.boss_max_play_frames,
            )

        if bucket == 2:
            # Stakeholder standard (Floor 1, 250 HP)
            layout = str(SPECIAL_LAYOUTS[int(rng.integers(0, len(SPECIAL_LAYOUTS)))])
            return TestRoom(
                depth=1,
                boss="stakeholder",
                layout=layout,
                door=door,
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
            # Cleared multi-waypoint obstacle/maze/hazard navigation (heavy C-pocket & generated Floor-1 focus)
            lay_roll = float(rng.random())
            if lay_roll < 0.50:
                layout = str(MAZE_NAV_LAYOUTS[int(rng.integers(0, len(MAZE_NAV_LAYOUTS)))])
            elif lay_roll < 0.60:
                layout = CUSTOM_ARENA_ROWS
            elif lay_roll < 0.80:
                layout = str(OBSTACLE_LAYOUTS[int(rng.integers(0, len(OBSTACLE_LAYOUTS)))])
            elif lay_roll < 0.94:
                layout = str(HAZARD_LAYOUTS[int(rng.integers(0, len(HAZARD_LAYOUTS)))])
            else:
                layout = str(SPECIAL_LAYOUTS[int(rng.integers(0, len(SPECIAL_LAYOUTS)))])
            return TestRoom(
                depth=1,
                enemies=(),
                layout=layout,
                door=door,
                end_on=(),
                max_play_frames=self.nav_max_play_frames,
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
        return TestRoom(
            depth=1,
            enemies=tuple(en_list),
            layout=layout,
            door=door,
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
    ) -> tuple[Intent, np.ndarray | None, float]:
        """Pick a guaranteed BFS-reachable safe floor tile or open door target in the current room."""
        pc = int(np.clip(px // TILE_PX, 0, GRID_COLS - 1))
        pr = int(np.clip(py // TILE_PX, 0, GRID_ROWS - 1))
        from_player = _shortest_path_field(tiles, pc, pr)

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

    def _init_env_goal(self, i: int, obs: Mapping[str, np.ndarray]) -> None:
        assert self._nav_init_dist is not None and self._nav_prev_phi is not None and self._is_nav_only is not None
        assert self._nav_in_combat is not None
        bucket = self._env_bucket.get(i, 0)
        self._nav_in_combat[i] = False
        if bucket in (4, 5):
            px, py = float(obs["player"][i, 0]), float(obs["player"][i, 1])
            intent, df, d0 = self._sample_waypoint(
                obs["tiles"][i], obs["doors"][i], px, py, allow_doors=(bucket == 4)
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

    def get_macro_goal(self, obs: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Encode current per-env `Intent`s into `(macro_goal [N, 9], goal_grid [N, 9, 15])`."""
        n = len(obs["player"])
        self._ensure_nav_buffers(n)
        player_xy = obs["player"][:, :2]
        goal_vec = encode_intent_batch_np(self._intents, player_xy)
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

        # If a cleared room (prev enemy_hp == 0) transitions into a populated room (enemy_hp > 0) —
        # e.g., crossing an open door in Bucket 4 or revealing a lone Hallucination — re-latch `_init_hp`
        # and `_prev_phi` BEFORE `BaseCombatTask.reward` so `r_shape` never emits a massive negative cliff!
        entered_combat = (~step.reset) & (self._prev_probe_hp <= 0.0) & (enemy_hp > 0.0)
        if entered_combat.any():
            self._init_hp[entered_combat] = np.maximum(enemy_hp[entered_combat], 1.0)
            self._prev_phi[entered_combat] = 0.0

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
        """Add `GOTO_POINT` shortest-path potential + arrival/door bonuses and update waypoints on transition."""
        n = len(base_rew)
        self._ensure_nav_buffers(n)
        assert self._nav_init_dist is not None and self._nav_prev_phi is not None and self._is_nav_only is not None
        assert self._nav_in_combat is not None

        rew = base_rew.astype(np.float32, copy=True)
        was_reset = info["reset"]
        gamma = float(self.reward_cfg.gamma)
        events = info.get("events")

        for i in range(n):
            if was_reset[i]:
                self._init_env_goal(i, next_obs)
                continue
            if term[i] or trunc[i]:
                continue

            enemies_now = int(round(float(next_obs["hud"][i, 7])))

            # If a Bucket-4 nav episode crossed a door into a combat room and just cleared it,
            # pay the full room-clear bonus and resume navigation!
            if self._is_nav_only[i] and self._nav_in_combat[i] and enemies_now == 0:
                self._nav_in_combat[i] = False
                hp = float(next_obs["player"][i, 9])
                max_hp = max(float(next_obs["player"][i, 10]), 1.0)
                rew[i] += float(self.reward_cfg.clear_bonus + self.reward_cfg.clean_hp_bonus * np.clip(hp / max_hp, 0.0, 1.0))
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
            if intent.mode != IntentMode.GOTO_POINT:
                continue

            prev_px, prev_py = float(prev_obs["player"][i, 0]), float(prev_obs["player"][i, 1])
            px, py = float(next_obs["player"][i, 0]), float(next_obs["player"][i, 1])
            fresh = bool(next_obs["player"][i, 4] > 0.5)
            jumped = abs(px - prev_px) > 350.0 or abs(py - prev_py) > 250.0
            crossed_room = fresh or jumped

            # Small penalty for wasting Force Push in a cleared nav room
            if enemies_now == 0 and events is not None and float(events[i, 5]) > 0.0:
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
                        next_obs["tiles"][i], next_obs["doors"][i], px, py, allow_doors=True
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
        return out


def make_task(name: str, reward_cfg: RewardConfig | None = None, **kwargs: Any) -> BaseCombatTask:
    """Create a Goal 0 / Goal 1 training task by short name."""
    if name == "single_bug":
        return SingleBugTask(reward_cfg=reward_cfg, **kwargs)
    if name == "goal0_mix":
        return Goal0MixTask(reward_cfg=reward_cfg, **kwargs)
    if name == "goal0c_mix":
        return Goal0cMixTask(reward_cfg=reward_cfg, **kwargs)
    if name == "goal1_cerebellum":
        return Goal1CerebellumTask(reward_cfg=reward_cfg, **kwargs)
    return FixedScenarioCombatTask(name, reward_cfg=reward_cfg)
