"""Cortex (Layer 2) — event-driven strategic planner & `TwoLayerPolicy` runner.

Defines:
  - `Cortex`: pluggable strategic planner protocol (`AlgorithmicCortex` v1 now; local LLM `Cortex` v2 next)
    consuming immutable `HippocampusSnapshot` + `WakeTrigger` and emitting `CortexDecision(intent, notes)`.
  - `AlgorithmicCortex`: fair deterministic graph-BFS planner over `Hippocampus` (baseline & synthetic goal
    generator for Goal 1 training).
  - `TwoLayerPolicy`: adapts `(Hippocampus, Cortex, Cerebellum)` to `bota_agent.Policy` for fixed-seed
    vectorized evaluation in `bota_agent.evaluate()`.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .hippocampus import DOOR_DIRS, Hippocampus, HippocampusSnapshot, RoomMemory, WakeTrigger
from .intent import (
    DOOR_STEP,
    GRID_COLS,
    GRID_ROWS,
    INTENT_DIM,
    Intent,
    IntentMode,
    LEGACY_INTENT_DIM,
    TILE_PX,
    encode_geodesic_grid_np,
    encode_intent_batch_np,
    encode_intent_grid_np,
)
from .model import (
    ControlNet,
    H_CLOCK,
    P_FLOAT,
    P_GUARD,
    P_HEARTS_VIS,
    P_HP,
    P_X,
    P_Y,
    configure_device,
    load_obs_vocab,
    obs_to_torch,
)
from .policy import Policy, episode_rng

# Pickups that are always beneficial to collect when free (price == 0).
ALWAYS_LOOT_PICKUPS = frozenset({
    "pickup_guardrail",
    "pickup_credit",
    "pickup_credit5",
    "pickup_push",
    "pickup_push2",
    "pickup_approval",
    "pickup_readme",
    "pickup_chest",
})
HEART_PICKUPS = frozenset({"pickup_heart", "pickup_heart_half"})


@dataclass(frozen=True)
class CortexDecision:
    """Output of a single `Cortex.plan(snapshot, trigger)` call."""

    intent: Intent
    notes: str | None = None


class Cortex(Protocol):
    """Pluggable Layer-2 planner interface (shared by Algorithmic v1 and Local LLM v2)."""

    def reset(self) -> None: ...

    def plan(self, snapshot: HippocampusSnapshot, trigger: WakeTrigger) -> CortexDecision: ...


class AlgorithmicCortex:
    """Cortex v1 — fair deterministic BFS planner over `HippocampusSnapshot` (zero privileged state).

    Floor-1 strategy:
      1. If enemies are active: `COMBAT` (unless `DAMAGE_SPIKE` at critical HP with a free heart on the floor).
      2. In cleared rooms: loot free/affordable pedestals -> take trapdoor if visible -> loot useful floor pickups.
      3. Otherwise BFS over the fair `Hippocampus` room graph:
           unvisited Treasure -> known Boss (once Treasure visited) -> unvisited Normal/Shop -> any unvisited.
      4. Remembers targets that triggered `STALLED` so it never infinite-loops on unreachable items.
    """

    def __init__(
        self,
        *,
        seek_treasure_first: bool = True,
        shop_credit_threshold: int = 15,
        bomb_secret_walls: bool = True,
        min_pushes_for_secret: int = 1,
    ):
        self.seek_treasure_first = bool(seek_treasure_first)
        self.shop_credit_threshold = int(shop_credit_threshold)
        self.bomb_secret_walls = bool(bomb_secret_walls)
        self.min_pushes_for_secret = max(1, int(min_pushes_for_secret))
        self._depth: int = 1
        self._skipped_targets: set[tuple[tuple[int, int], str]] = set()
        self._stalled_doors: set[tuple[tuple[int, int], str]] = set()

    def reset(self) -> None:
        self._depth = 1
        self._skipped_targets.clear()
        self._stalled_doors.clear()

    def _can_pass_current_door(self, snap: HippocampusSnapshot, d_name: str) -> bool:
        rm = snap.rooms.get(snap.current_room)
        if rm is None:
            return False
        d_info = rm.doors.get(d_name)
        if not d_info or not d_info.get("present"):
            return False
        if d_info.get("closed"):
            if d_info.get("locked") and snap.player.get("approvals", 0) > 0:
                return True
            return False
        return True

    def _pickup_label(self, pk: Mapping[str, Any]) -> str:
        if pk.get("type") == "pedestal" and pk.get("item_name"):
            return f"pedestal:{pk['item_name']}"
        return f"pickup:{pk.get('type', 'unknown')}@{int(round(pk['x']))},{int(round(pk['y']))}"

    def _select_room_pickup(self, snap: HippocampusSnapshot, *, urgent_heal_only: bool = False) -> Intent | None:
        px = float(snap.player.get("x", 480.0))
        py = float(snap.player.get("y", 288.0))
        credits = int(snap.player.get("credits", 0))
        approvals = int(snap.player.get("approvals", 0))
        hearts_vis = bool(snap.player.get("hearts_visible", True))
        need_hp = (not hearts_vis) or (float(snap.player.get("health", 6.0)) < float(snap.player.get("max_health", 6.0)))

        best_score: tuple[int, float] | None = None
        best_intent: Intent | None = None

        for pk in snap.current_pickups:
            ptype = pk.get("type", "")
            price = int(pk.get("price", 0))
            label = self._pickup_label(pk)
            if (snap.current_room, label) in self._skipped_targets:
                continue

            dist = float(np.hypot(float(pk["x"]) - px, float(pk["y"]) - py))

            if urgent_heal_only:
                if price == 0 and (ptype == "pickup_guardrail" or (ptype in HEART_PICKUPS and need_hp)):
                    cand = (0, dist)
                    if best_score is None or cand < best_score:
                        best_score = cand
                        best_intent = Intent.goto_point(
                            pk["x"], pk["y"], label=label, target_kind="pickup", reason="urgent heal"
                        )
                continue

            # 1. Occupied pedestal (free treasure/boss drop, or affordable shop item; skip Terms contracts)
            if ptype == "pedestal":
                if pk.get("terms"):
                    continue
                if pk.get("item_kind") in ("passive", "active") and price <= credits:
                    cand = (0, dist)
                    if best_score is None or cand < best_score:
                        best_score = cand
                        best_intent = Intent.goto_point(
                            pk["x"], pk["y"], label=label, target_kind="pedestal",
                            reason=f"loot {pk.get('item_name', 'item')}",
                        )
                continue

            # 2. Useful loose pickups
            want = False
            if price == 0:
                if ptype in ALWAYS_LOOT_PICKUPS:
                    want = True
                elif ptype in HEART_PICKUPS and need_hp:
                    want = True
                elif ptype == "pickup_chest_locked" and approvals > 0:
                    want = True
            elif price <= credits and ptype in HEART_PICKUPS and need_hp and float(snap.player.get("health", 6.0)) <= 2.0:
                want = True

            if want:
                cand = (1, dist)
                if best_score is None or cand < best_score:
                    best_score = cand
                    best_intent = Intent.goto_point(
                        pk["x"], pk["y"], label=label, target_kind="pickup", reason=f"collect {ptype}"
                    )

        return best_intent

    def _find_trapdoor(self, snap: HippocampusSnapshot) -> Intent | None:
        for pk in snap.current_pickups:
            if pk.get("type") == "trapdoor":
                return Intent.goto_point(
                    pk["x"], pk["y"], label="trapdoor", target_kind="trapdoor", reason="descend floor"
                )
        return None

    def _bfs_first_step(
        self,
        snap: HippocampusSnapshot,
        goal_pred: Callable[[tuple[int, int], RoomMemory], bool],
        *,
        avoid_stalled_doors: bool = True,
    ) -> tuple[str, tuple[int, int]] | None:
        """Shortest-path BFS over fair `snap.rooms`, returning `(first_door_dir, target_coord)`."""
        start = snap.current_room
        queue: deque[tuple[tuple[int, int], str | None]] = deque([(start, None)])
        visited: set[tuple[int, int]] = {start}
        approvals = int(snap.player.get("approvals", 0))

        while queue:
            coord, first_dir = queue.popleft()
            rm = snap.rooms.get(coord)
            if rm is None:
                continue
            if coord != start and goal_pred(coord, rm):
                assert first_dir is not None
                return first_dir, coord

            for d_name in DOOR_DIRS:
                if not rm.links.get(d_name):
                    continue
                if coord == start:
                    if not self._can_pass_current_door(snap, d_name):
                        continue
                    if avoid_stalled_doors and (start, d_name) in self._stalled_doors:
                        continue
                else:
                    d_info = rm.doors.get(d_name)
                    if d_info and d_info.get("locked") and approvals <= 0:
                        continue
                dx, dy = DOOR_STEP[d_name]
                nxt = (coord[0] + dx, coord[1] + dy)
                if nxt in visited or nxt not in snap.rooms:
                    continue
                visited.add(nxt)
                queue.append((nxt, d_name if first_dir is None else first_dir))
        return None

    def plan(self, snapshot: HippocampusSnapshot, trigger: WakeTrigger) -> CortexDecision:
        if snapshot.depth != self._depth:
            self._depth = snapshot.depth
            self._skipped_targets.clear()
            self._stalled_doors.clear()

        # Record stalled target (or doorway oscillation) so we break loops cleanly.
        if trigger == WakeTrigger.STALLED:
            if snapshot.active_intent is not None:
                ai = snapshot.active_intent
                if ai.target_kind in ("pickup", "pedestal", "secret_wall", "rock", "prop", "cactus"):
                    self._skipped_targets.add((snapshot.current_room, ai.label))
                elif ai.target_kind == "door" and ai.door_dir:
                    self._stalled_doors.add((snapshot.current_room, ai.door_dir))
            for lbl in snapshot.stalled_in_room:
                if lbl.startswith("exit:"):
                    d_name = lbl.split(":", 1)[1].split(" ", 1)[0]
                    if d_name in DOOR_DIRS:
                        self._stalled_doors.add((snapshot.current_room, d_name))
        elif trigger == WakeTrigger.ROOM_ENTERED:
            self._stalled_doors.clear()

        # 1. Active combat room
        if snapshot.current_enemies_total > 0:
            if trigger == WakeTrigger.DAMAGE_SPIKE and float(snapshot.player.get("health", 6.0)) <= 2.0:
                heal = self._select_room_pickup(snapshot, urgent_heal_only=True)
                if heal is not None:
                    return CortexDecision(heal)
            label = "fight_boss" if snapshot.boss_bar else "clear_room"
            return CortexDecision(Intent.combat(label=label, reason=f"{snapshot.current_enemies_total} enemies active"))

        # 2. Free/affordable pedestal in current room (including boss reward pedestal before trapdoor!)
        pickup_intent = self._select_room_pickup(snapshot)
        if pickup_intent is not None and pickup_intent.target_kind == "pedestal":
            return CortexDecision(pickup_intent)

        # 3. Useful loose floor pickup in current room (loot boss-room hearts/guardrails/resources BEFORE trapdoor!)
        if pickup_intent is not None:
            return CortexDecision(pickup_intent)

        # 4. Trapdoor visible -> descend once room loot is collected!
        trap = self._find_trapdoor(snapshot)
        if trap is not None:
            return CortexDecision(trap)

        # 4b. Bomb any visible cracked secret wall in this cleared room when we have Force Pushes
        if self.bomb_secret_walls and int(snapshot.player.get("pushes", 0)) >= self.min_pushes_for_secret:
            cur_rm = snapshot.rooms.get(snapshot.current_room)
            if cur_rm is not None:
                for d_name in DOOR_DIRS:
                    d_info = cur_rm.doors.get(d_name)
                    if d_info and not d_info.get("present") and d_info.get("crack"):
                        lbl = f"bomb_secret:{d_name}"
                        if (snapshot.current_room, lbl) not in self._skipped_targets:
                            return CortexDecision(
                                Intent.bomb_secret_wall(d_name, reason=f"open secret wall {d_name}")
                            )

        # 5. Navigate persistent floor graph via BFS
        treasure_visited = any(rm.icon == "treasure" and rm.state in ("visited", "current") for rm in snapshot.rooms.values())
        credits = int(snapshot.player.get("credits", 0))

        def _plan_bfs(avoid_stalled: bool) -> CortexDecision | None:
            # Priority 5a-secret: immediately enter a freshly opened unvisited Secret Room
            st = self._bfs_first_step(
                snapshot, lambda _c, rm: rm.icon == "secret" and rm.state == "seen", avoid_stalled_doors=avoid_stalled
            )
            if st is not None:
                return CortexDecision(Intent.exit_door(st[0], reason=f"enter secret room at {st[1]}"))

            # Priority 5a: unvisited Treasure Room (free item before boss)
            if self.seek_treasure_first and not treasure_visited:
                st = self._bfs_first_step(
                    snapshot, lambda _c, rm: rm.icon == "treasure" and rm.state == "seen", avoid_stalled_doors=avoid_stalled
                )
                if st is not None:
                    return CortexDecision(Intent.exit_door(st[0], reason=f"seek treasure at {st[1]}"))

            # Priority 5b: known Boss Room (once Treasure is visited, or if seek_treasure_first is disabled)
            if treasure_visited or not self.seek_treasure_first:
                st = self._bfs_first_step(
                    snapshot,
                    lambda _c, rm: (rm.icon == "boss" or rm.scan == "boss")
                    and (rm.state == "seen" or not rm.cleared or any(p.get("type") == "trapdoor" for p in rm.pickups)),
                    avoid_stalled_doors=avoid_stalled,
                )
                if st is not None:
                    return CortexDecision(Intent.exit_door(st[0], reason=f"head to boss at {st[1]}"))

            # Priority 5c: explore unvisited Normal rooms (or Shop when we can afford items) to find Treasure/Boss
            st = self._bfs_first_step(
                snapshot,
                lambda _c, rm: rm.state == "seen"
                and (rm.icon in ("", "normal") or (rm.icon == "shop" and credits >= self.shop_credit_threshold)),
                avoid_stalled_doors=avoid_stalled,
            )
            if st is not None:
                return CortexDecision(Intent.exit_door(st[0], reason=f"explore room {st[1]}"))

            # Priority 5d: any remaining unvisited reachable room (including Boss if Treasure wasn't found, or Shop/Secret; skip Terms)
            st = self._bfs_first_step(
                snapshot, lambda _c, rm: rm.state == "seen" and rm.icon != "terms", avoid_stalled_doors=avoid_stalled
            )
            if st is not None:
                return CortexDecision(Intent.exit_door(st[0], reason=f"visit remaining room {st[1]}"))

            return None

        dec_bfs = _plan_bfs(avoid_stalled=True)
        if dec_bfs is not None:
            return dec_bfs

        # If banning a stalled door hid the ONLY BFS path to unvisited rooms (e.g. tight rock_bands / pit_island gap),
        # back off to a walkable room-center tile once to unhook from the obstacle, then retry the true BFS door!
        if self._stalled_doors:
            dec_retry = _plan_bfs(avoid_stalled=False)
            if dec_retry is not None:
                prev_lbl = snapshot.active_intent.label if snapshot.active_intent is not None else ""
                if trigger == WakeTrigger.STALLED and prev_lbl != "unstick_center" and snapshot.room_tiles:
                    px = float(snapshot.player.get("x", 480.0))
                    py = float(snapshot.player.get("y", 288.0))
                    best_tile: tuple[float, float, float] | None = None
                    for tr in range(1, GRID_ROWS - 1):
                        for tc in range(1, GRID_COLS - 1):
                            if int(snapshot.room_tiles[tr][tc]) != 0:
                                continue
                            tx, ty = (tc + 0.5) * TILE_PX, (tr + 0.5) * TILE_PX
                            d_p = float(np.hypot(tx - px, ty - py))
                            if d_p < 96.0:
                                continue
                            d_c = float(np.hypot(tx - 480.0, ty - 288.0))
                            if best_tile is None or d_c < best_tile[0]:
                                best_tile = (d_c, tx, ty)
                    if best_tile is not None:
                        return CortexDecision(
                            Intent.goto_point(best_tile[1], best_tile[2], label="unstick_center", target_kind="point", reason="unstick from obstacle")
                        )
                self._stalled_doors = {k for k in self._stalled_doors if k[0] != snapshot.current_room}
                return dec_retry

        # Priority 5e: known Boss room even if previously entered and left
        step = self._bfs_first_step(
            snapshot,
            lambda _c, rm: (rm.icon == "boss" or rm.scan == "boss") and rm.coord != snapshot.current_room,
            avoid_stalled_doors=False,
        )
        if step is not None:
            return CortexDecision(Intent.exit_door(step[0], reason=f"return to boss at {step[1]}"))

        # Fallback: pick the passable door leading to the least-visited neighbor (prevents fixed-order A<->B ping-pong)
        best_fb: tuple[int, str] | None = None
        gx, gy = snapshot.current_room
        for d_name in DOOR_DIRS:
            if not self._can_pass_current_door(snapshot, d_name):
                continue
            dx, dy = DOOR_STEP[d_name]
            nb = snapshot.rooms.get((gx + dx, gy + dy))
            vc = nb.visit_count if nb is not None else 0
            if best_fb is None or vc < best_fb[0]:
                best_fb = (vc, d_name)
        if best_fb is not None:
            return CortexDecision(Intent.exit_door(best_fb[1], reason="fallback open door"))

        return CortexDecision(Intent.combat(label="hold", reason="no open doors"))


@dataclass
class _TwoLayerState:
    hippocampi: list[Hippocampus]
    cortices: list[Cortex]
    intents: list[Intent]
    hidden: torch.Tensor | None
    rngs: list[np.random.Generator | None] = field(default_factory=list)
    episode_keys: list[Any] = field(default_factory=list)
    room_entry_clock: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    goal_grid_cache: list[tuple[Any, np.ndarray] | None] = field(default_factory=list)
    decision_log: list[dict[str, Any]] = field(default_factory=list)
    episode_events: list[list[dict[str, Any]]] = field(default_factory=list)
    current_frames: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    cortex_calls: int = 0
    trigger_counts: dict[str, int] = field(default_factory=dict)


class TwoLayerPolicy(Policy):
    """Combines `(Hippocampus, Cortex, Cerebellum)` into a `bota_agent.Policy` for `evaluate()`.

    `cerebellum` is normally a `ControlNet` (either goal-conditioned with `cfg.goal_dim == INTENT_DIM`
    or legacy `cfg.goal_dim == 0` where `macro_goal` is ignored).
    """

    def __init__(
        self,
        cerebellum: ControlNet,
        cortex_factory: Callable[[], Cortex] = AlgorithmicCortex,
        *,
        vocab: Mapping[str, Sequence[str]] | None = None,
        device: str | torch.device | None = None,
        deterministic: bool = False,
        seed: int = 0,
        name: str = "two_layer",
        checkpoint: str | None = None,
        decisions_per_sec: float = 15.0,
        damage_spike_threshold: float = 2.0,
        stall_seconds: float = 5.0,
        cortex_meta: Mapping[str, Any] | None = None,
    ):
        self.device = configure_device(device)
        self.cerebellum = cerebellum.to(self.device)
        self.cerebellum.eval()
        self.cortex_factory = cortex_factory
        self.cortex_meta = dict(cortex_meta) if cortex_meta is not None else None
        self.vocab = dict(vocab) if vocab is not None else load_obs_vocab("v8")
        self.deterministic = bool(deterministic)
        self.seed = int(seed)
        self.name = name
        self.checkpoint = checkpoint
        self.decisions_per_sec = float(decisions_per_sec)
        self.damage_spike_threshold = float(damage_spike_threshold)
        self.stall_seconds = float(stall_seconds)

    def _make_hippocampus(self) -> Hippocampus:
        return Hippocampus(
            self.vocab,
            decisions_per_sec=self.decisions_per_sec,
            damage_spike_threshold=self.damage_spike_threshold,
            stall_seconds=self.stall_seconds,
        )

    def initial_state(self, n_envs: int) -> _TwoLayerState:
        return _TwoLayerState(
            hippocampi=[self._make_hippocampus() for _ in range(n_envs)],
            cortices=[self.cortex_factory() for _ in range(n_envs)],
            intents=[Intent.combat() for _ in range(n_envs)],
            hidden=self.cerebellum.initial_hidden(n_envs, device=self.device),
            rngs=[None] * n_envs,
            episode_keys=[None] * n_envs,
            room_entry_clock=np.zeros(n_envs, dtype=np.float64),
            goal_grid_cache=[None] * n_envs,
            episode_events=[[] for _ in range(n_envs)],
            current_frames=np.zeros(n_envs, dtype=np.int64),
        )

    def reset(self, state: _TwoLayerState, mask: np.ndarray, episode_keys: Sequence[Any]) -> _TwoLayerState:
        idxs = np.flatnonzero(mask)
        if len(idxs) == 0:
            return state
        if state.hidden is not None:
            state.hidden = state.hidden.clone()
            state.hidden[:, idxs, :] = 0.0
        for i in idxs:
            state.hippocampi[i].reset()
            state.cortices[i].reset()
            state.intents[i] = Intent.combat()
            state.rngs[i] = episode_rng(self.seed, episode_keys[i])
            state.episode_keys[i] = episode_keys[i]
            state.room_entry_clock[i] = 0.0
            state.goal_grid_cache[i] = None
            state.episode_events[i] = []
        return state

    def observe_frames(self, state: _TwoLayerState, frames: np.ndarray) -> None:
        state.current_frames = np.asarray(frames, dtype=np.int64)

    @torch.no_grad()
    def act(self, obs: Mapping[str, np.ndarray], state: _TwoLayerState) -> tuple[np.ndarray, _TwoLayerState]:
        n = obs["player"].shape[0]
        cfg = self.cerebellum.cfg
        hud_for_net: np.ndarray | None = obs["hud"].copy() if cfg.room_clock else None

        # 1. Layer 2 (`Hippocampus` + event-driven `Cortex`) per environment
        for i in range(n):
            single_obs = {k: v[i] for k, v in obs.items()}
            hip = state.hippocampi[i]
            frame_i = int(state.current_frames[i]) if i < len(state.current_frames) else int(hip.decision_idx * 4)
            trigger = hip.observe(single_obs)
            ev_buf = state.episode_events[i]
            for mem_ev in hip.drain_memory_events():
                mem_ev["frame"] = frame_i
                mem_ev["decision"] = int(hip.decision_idx)
                mem_ev["clock_s"] = round(float(hip.clock_s), 2)
                ev_buf.append(mem_ev)

            # Fair room-relative clock & optional room-entry GRU hidden reset for Cerebellum
            clk = float(obs["hud"][i, H_CLOCK])
            if hip.last_room_entered or clk < state.room_entry_clock[i]:
                state.room_entry_clock[i] = clk
                state.goal_grid_cache[i] = None
                if cfg.reset_hidden_on_room and state.hidden is not None and trigger != WakeTrigger.EPISODE_START:
                    state.hidden = state.hidden.clone()
                    state.hidden[:, i, :] = 0.0
            if hud_for_net is not None:
                hud_for_net[i, H_CLOCK] = max(0.0, clk - state.room_entry_clock[i])

            if trigger is not None:
                snap = hip.snapshot()
                decision = state.cortices[i].plan(snap, trigger)
                hip.record_plan(decision.intent, trigger, notes=decision.notes)
                state.intents[i] = decision.intent
                state.goal_grid_cache[i] = None
                state.cortex_calls += 1
                state.trigger_counts[trigger.value] = state.trigger_counts.get(trigger.value, 0) + 1
                log_entry: dict[str, Any] = {
                    "seed": state.episode_keys[i],
                    "env_index": int(i),
                    "frame": frame_i,
                    "decision_idx": int(snap.decision_idx),
                    "clock_s": round(float(snap.clock_s), 2),
                    "depth": int(snap.depth),
                    "room": [int(snap.current_room[0]), int(snap.current_room[1])],
                    "trigger": trigger.value,
                    "enemies_total": int(snap.current_enemies_total),
                    "hp": snap.player.get("health"),
                    "max_hp": snap.player.get("max_health"),
                    "credits": snap.player.get("credits"),
                    "approvals": snap.player.get("approvals"),
                    "intent": decision.intent.to_dict(),
                }
                if decision.notes:
                    log_entry["notes"] = decision.notes
                call_meta = getattr(state.cortices[i], "last_call_meta", None)
                if isinstance(call_meta, Mapping) and call_meta:
                    log_entry["llm"] = dict(call_meta)
                state.decision_log.append(log_entry)

                cortex_ev: dict[str, Any] = {
                    "source": "cortex",
                    "kind": "decision",
                    "frame": frame_i,
                    "decision": int(snap.decision_idx),
                    "clock_s": round(float(snap.clock_s), 2),
                    "depth": int(snap.depth),
                    "room": [int(snap.current_room[0]), int(snap.current_room[1])],
                    "trigger": trigger.value,
                    "enemies_total": int(snap.current_enemies_total),
                    "hp": snap.player.get("health"),
                    "max_hp": snap.player.get("max_health"),
                    "intent": decision.intent.to_dict(),
                }
                if decision.notes:
                    cortex_ev["notes"] = decision.notes
                if isinstance(call_meta, Mapping) and call_meta:
                    if call_meta.get("thinking"):
                        cortex_ev["thinking"] = str(call_meta["thinking"])
                    if call_meta.get("raw"):
                        cortex_ev["raw"] = str(call_meta["raw"])
                    cortex_ev["llm"] = {
                        k: v for k, v in call_meta.items() if k not in ("thinking", "raw")
                    }
                ev_buf.append(cortex_ev)
                for mem_ev in hip.drain_memory_events():
                    mem_ev["frame"] = frame_i
                    mem_ev["decision"] = int(hip.decision_idx)
                    mem_ev["clock_s"] = round(float(hip.clock_s), 2)
                    ev_buf.append(mem_ev)

        # 2. Layer 1 (`Cerebellum`) vectorized 15 Hz motor forward pass
        obs_for_net: Mapping[str, np.ndarray] = obs
        if hud_for_net is not None:
            obs_for_net = dict(obs)
            obs_for_net["hud"] = hud_for_net  # type: ignore[index]
        t_obs = obs_to_torch(obs_for_net, self.device, include_items=cfg.use_items)
        macro_goal: torch.Tensor | None = None
        goal_grid: torch.Tensor | None = None
        if cfg.goal_dim > 0:
            if cfg.goal_dim not in (LEGACY_INTENT_DIM, INTENT_DIM):
                raise ValueError(
                    f"Cerebellum goal_dim={cfg.goal_dim} does not match supported dims ({LEGACY_INTENT_DIM}, {INTENT_DIM})"
                )
            player_xy = np.stack([obs["player"][:, P_X], obs["player"][:, P_Y]], axis=-1)
            goal_np = encode_intent_batch_np(state.intents, player_xy, goal_dim=cfg.goal_dim)
            macro_goal = torch.from_numpy(goal_np).to(self.device, non_blocking=True)
        if cfg.use_goal_grid:
            if cfg.goal_grid_mode == "geodesic":
                gg_list: list[np.ndarray] = []
                for i, it in enumerate(state.intents):
                    if it.mode not in (IntentMode.GOTO_POINT, IntentMode.BOMB_POINT):
                        gg_list.append(np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32))
                        continue
                    # During BOMB_POINT, once a bomb is visibly ticking on screen, clear the pull beacon so
                    # Cerebellum retreats cleanly outside the blast radius instead of walking back onto the bomb.
                    if it.mode == IntentMode.BOMB_POINT and state.hippocampi[i].bomb_live:
                        gg_list.append(np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32))
                        continue
                    floating = bool(obs["player"][i, P_FLOAT] > 0.5)
                    hearts_vis = bool(obs["player"][i, P_HEARTS_VIS] > 0.5)
                    eff_hp = float(obs["player"][i, P_HP]) + float(obs["player"][i, P_GUARD])
                    spike_cost = 8.0 if (hearts_vis and eff_hp <= 2.0) else 4.0
                    tc = int(np.clip(it.target_x // TILE_PX, 0, GRID_COLS - 1))
                    tr = int(np.clip(it.target_y // TILE_PX, 0, GRID_ROWS - 1))
                    pipe_tiles = tuple(
                        (int(pk["tile"][0]), int(pk["tile"][1]))
                        for pk in state.hippocampi[i].current_pickups
                        if pk.get("type") == "pipe" and pk.get("tile")
                    )
                    cache_key = (state.hippocampi[i].current_room, int(it.mode), tc, tr, floating, spike_cost, pipe_tiles)
                    cached = state.goal_grid_cache[i]
                    if cached is not None and cached[0] == cache_key:
                        gg_list.append(cached[1])
                    else:
                        gg_i = encode_geodesic_grid_np(
                            it, obs["tiles"][i], floating=floating, spike_cost=spike_cost, avoid_tiles=pipe_tiles
                        )
                        state.goal_grid_cache[i] = (cache_key, gg_i)
                        gg_list.append(gg_i)
                gg_np = np.stack(gg_list, axis=0)
            else:
                gg_np = np.stack([encode_intent_grid_np(it) for it in state.intents], axis=0)
            goal_grid = torch.from_numpy(gg_np).to(self.device, non_blocking=True)

        logits, _, next_h = self.cerebellum.forward_step(
            t_obs, state.hidden, macro_goal=macro_goal, goal_grid=goal_grid
        )
        if self.deterministic:
            actions = torch.stack([l.argmax(dim=-1) for l in logits], dim=-1).cpu().numpy().astype(np.int64)
        else:
            if any(r is None for r in state.rngs):
                raise RuntimeError("act() before reset(): start the episodes of all environments first")
            probs = [F.softmax(l, dim=-1).cpu().numpy() for l in logits]
            actions = np.empty((n, 4), dtype=np.int64)
            for i, rng in enumerate(state.rngs):
                for h_idx, p in enumerate(probs):
                    u = rng.random()
                    cdf = np.cumsum(p[i])
                    actions[i, h_idx] = int(np.searchsorted(cdf, u, side="right").clip(0, len(cdf) - 1))
        state.hidden = next_h
        return actions, state

    def describe(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "name": self.name,
            "architecture": "two_layer",
            "cortex": self.cortex_factory.__name__ if hasattr(self.cortex_factory, "__name__") else str(self.cortex_factory),
            "core": self.cerebellum.cfg.core,
            "goal_dim": self.cerebellum.cfg.goal_dim,
            "deterministic": self.deterministic,
            "seed": self.seed,
            "params": self.cerebellum.parameter_breakdown()["total"],
        }
        if self.cortex_meta:
            info["cortex_meta"] = dict(self.cortex_meta)
        if self.checkpoint:
            info["checkpoint"] = self.checkpoint
        return info

    def metrics(self, state: _TwoLayerState) -> dict[str, Any]:
        """Aggregate Layer-2 telemetry (Cortex calls, wake triggers, and LLM latency/error stats)."""
        out: dict[str, Any] = {
            "cortex_calls": int(state.cortex_calls),
            "trigger_counts": dict(sorted(state.trigger_counts.items())),
        }
        llm_stats = [getattr(c, "stats", None) for c in state.cortices]
        llm_stats = [s for s in llm_stats if s is not None and hasattr(s, "latencies_ms")]
        if llm_stats:
            lats: list[float] = []
            for s in llm_stats:
                lats.extend(s.latencies_ms)
            arr = np.asarray(lats, dtype=np.float64) if lats else np.zeros(1)
            out["llm"] = {
                "calls": sum(s.calls for s in llm_stats),
                "retries": sum(s.retries for s in llm_stats),
                "schema_errors": sum(s.schema_errors for s in llm_stats),
                "http_errors": sum(s.http_errors for s in llm_stats),
                "fallbacks": sum(s.fallbacks for s in llm_stats),
                "prompt_tokens": sum(s.prompt_tokens for s in llm_stats),
                "completion_tokens": sum(s.completion_tokens for s in llm_stats),
                "latency_ms_mean": round(float(arr.mean()), 1) if lats else 0.0,
                "latency_ms_p50": round(float(np.percentile(arr, 50)), 1) if lats else 0.0,
                "latency_ms_p95": round(float(np.percentile(arr, 95)), 1) if lats else 0.0,
                "total_llm_s": round(float(arr.sum() / 1000.0), 2) if lats else 0.0,
            }
            last_errs = [getattr(s, "last_http_error", "") for s in llm_stats if getattr(s, "last_http_error", "")]
            if last_errs:
                out["llm"]["last_http_error"] = last_errs[-1]
        return out

    def decision_log(self, state: _TwoLayerState) -> list[dict[str, Any]]:
        """Return all per-decision `Cortex` records logged during this evaluation run."""
        return list(state.decision_log)

    def episode_telemetry(self, state: _TwoLayerState, env_index: int) -> dict[str, Any] | None:
        """Build a frame-indexed telemetry block for embedding into a replay transcript JSON."""
        if env_index < 0 or env_index >= len(state.episode_events):
            return None
        cortex_obj = state.cortices[env_index]
        cortex_name = type(cortex_obj).__name__
        if self.cortex_meta and self.cortex_meta.get("model"):
            cortex_name = f"{cortex_name} ({self.cortex_meta['model']})"
        cerebellum_name = Path(self.checkpoint).name if self.checkpoint else f"ControlNet({self.cerebellum.cfg.core})"
        return {
            "version": 1,
            "architecture": "two_layer",
            "policy": self.name,
            "cortex": cortex_name,
            "cerebellum": f"{cerebellum_name} ({self.cerebellum.cfg.core}, {self.cerebellum.parameter_breakdown()['total']:,} params)",
            "events": list(state.episode_events[env_index]),
        }
