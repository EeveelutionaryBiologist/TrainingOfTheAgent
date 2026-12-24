"""Hippocampus — persistent fair spatial & episodic memory for `Cortex` (REQUIREMENTS §3.3).

Reconstructs the explored floor graph, current room state, pickup/pedestal inventory, and rolling
action-outcome decision history (`recent_history`) **exclusively** from fair `obs_v5` arrays (zero
privileged game state). Also evaluates the event-driven `WakeTrigger`s that wake `Cortex`.

See `docs/LAB_NOTEBOOK.md` (Entry 13) for the locked schema and wakeup specification.
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .intent import DOOR_STEP, GRID_COLS, GRID_ROWS, Intent, IntentMode, OPPOSITE_DIR, TILE_PX
from .model import (
    H_BOSS_BAR,
    H_BOSS_RATIO,
    H_BOSS_SQ,
    H_BOSS_TYPE,
    H_CLOCK,
    H_DEPTH,
    H_ENEMIES_TOT,
    H_ITEMS_TOT,
    H_MINIMAP_VIS,
    P_ACTIVE_CHG,
    P_ACTIVE_ITEM,
    P_ACTIVE_MAX,
    P_ACTIVE_VIS,
    P_APPROVALS,
    P_CREDITS,
    P_DMG,
    P_FIRE_RATE,
    P_FLOAT,
    P_FRESH,
    P_GUARD,
    P_HEARTS_VIS,
    P_HP,
    P_MAX_HP,
    P_PUSHES,
    P_SPEED,
    P_STATS_VIS,
    P_X,
    P_Y,
    load_obs_vocab,
)

# `obs_v6` pickups (16 x 14) column indices (backwards-compatible with 11-col obs_v5)
K_TYPE, K_X, K_Y, K_VX, K_VY, K_FRESH, K_R, K_ALPHA, K_PRICE, K_ITEM_KIND, K_ITEM_ID = range(11)
K_TERMS_MARKED, K_TERMS_CLAUSE, K_TERMS_READ = 11, 12, 13

# Static visible UI effect text for each Terms of Service clause (`src/data/text.js` TERMS_CLAUSES, §3.3 fair).
TERMS_CLAUSE_FX: dict[str, str] = {
    "4.2": "Speed -0.1",
    "7.1": "Damage -0.3",
    "9.3": "Shot speed -0.1",
    "12.8": "Luck -1",
    "15.4": "Fire delay +0.03 s",
    "18.6": "Range -40",
    "2.1": "No measurable effect",
    "3.7": "No measurable effect",
    "11.2": "No measurable effect",
    "14.9": "No measurable effect",
    "21.5": "No measurable effect",
    "30.0": "No measurable effect",
}

# `obs_v5` doors (4 x 5) column indices & order
DOOR_DIRS = ("up", "right", "down", "left")
D_PRESENT, D_KIND, D_LOCKED, D_CLOSED, D_CRACK = range(5)

# `obs_v5` minimap (5 x 7 x 8) column indices (center cell is row=2, col=3)
MAP_ROWS, MAP_COLS = 5, 7
MAP_CENTER_R, MAP_CENTER_C = 2, 3
M_STATE, M_ICON, M_LINK_UP, M_LINK_RIGHT, M_LINK_DOWN, M_LINK_LEFT, M_SCAN, M_SCAN_EDGE = range(8)
MAP_STATE_NAMES = ("none", "seen", "visited", "current")
SPECIAL_DOOR_ICONS = frozenset({"boss", "treasure", "shop", "secret", "terms"})

# Exact tile-grid mapping for `obs_v5` `vocab.tile_classes`:
# 0:floor, 1:wall, 2:rock, 3:block, 4:pit, 5:spikes, 6:door, 7:prop, 8:cactus
TILE_ASCII = (".", "#", "R", "B", "~", "^", "D", "p", "C")
DOOR_TILE_CR: dict[str, tuple[int, int]] = {
    "up": (7, 0),
    "right": (14, 4),
    "down": (7, 8),
    "left": (0, 4),
}
ROOM_ASCII_LEGEND = (
    ".=floor #=wall R=rock B=block ~=pit ^=spikes "
    "D=open_door L=locked_door X=closed_door S=cracked_secret_wall p=prop C=cactus "
    "@=player E=enemy T=trapdoor *=pedestal $=pickup"
)
FLOOR_ASCII_LEGEND = "@=current B=boss T=treasure $=shop %=terms ?=unvisited .=cleared !=uncleared"


def px_to_tile(x: float, y: float) -> tuple[int, int]:
    """Convert room pixel coordinates `(x, y)` to `(col, row)` in `[0..14] x [0..8]`."""
    col = int(np.clip(float(x) // TILE_PX, 0, GRID_COLS - 1))
    row = int(np.clip(float(y) // TILE_PX, 0, GRID_ROWS - 1))
    return col, row


def tile_to_px(col: int, row: int) -> tuple[float, float]:
    """Convert tile `(col, row)` to its room pixel center `(x, y)`."""
    c = int(np.clip(col, 0, GRID_COLS - 1))
    r = int(np.clip(row, 0, GRID_ROWS - 1))
    return (c + 0.5) * TILE_PX, (r + 0.5) * TILE_PX


def render_room_ascii(
    tiles: np.ndarray | None,
    *,
    player_xy: tuple[float, float] | None = None,
    doors: Mapping[str, Mapping[str, Any]] | None = None,
    pickups: Sequence[Mapping[str, Any]] | None = None,
    enemies: np.ndarray | None = None,
    enemy_mask: np.ndarray | None = None,
) -> str:
    """Render the fair 9x15 room tile layout with dynamic entity overlays as compact ASCII.

    Uses strictly fair `obs_v5` arrays (`tiles`, `doors`, `pickups`, `enemies`, `player`).
    Includes a 2-line column ruler (`0..14`) and `r:` row prefixes (`0..8`) for direct `(col, row)` lookup.
    """
    if tiles is None or tiles.shape != (GRID_ROWS, GRID_COLS):
        return ""
    grid = [
        [TILE_ASCII[int(t)] if 0 <= int(t) < len(TILE_ASCII) else "?" for t in tiles[r]]
        for r in range(GRID_ROWS)
    ]

    # Mark visible door states (and cracked secret walls) cleanly on outer wall door tiles
    if doors:
        for d_name, (dc, dr) in DOOR_TILE_CR.items():
            info = doors.get(d_name)
            if not info:
                continue
            if not info.get("present"):
                if info.get("crack"):
                    grid[dr][dc] = "S"
                continue
            if info.get("locked"):
                grid[dr][dc] = "L"
            elif info.get("closed"):
                grid[dr][dc] = "X"
            else:
                grid[dr][dc] = "D"

    # Layer 1: floor pickups, pedestals, trapdoor
    if pickups:
        for pk in pickups:
            c, r = px_to_tile(float(pk["x"]), float(pk["y"]))
            ptype = pk.get("type", "")
            if ptype == "trapdoor":
                grid[r][c] = "T"
            elif ptype == "pedestal" and pk.get("item_kind") not in (None, "", "empty"):
                grid[r][c] = "*"
            elif grid[r][c] not in ("T", "*"):
                grid[r][c] = "$"

    # Layer 2: visible enemies (fair `obs["enemies"]`)
    if enemies is not None and enemy_mask is not None:
        for i in range(len(enemy_mask)):
            if not enemy_mask[i]:
                continue
            c, r = px_to_tile(float(enemies[i, 1]), float(enemies[i, 2]))
            grid[r][c] = "E"

    # Layer 3: player (top priority so `@` is never obscured)
    if player_xy is not None:
        pc, pr = px_to_tile(player_xy[0], player_xy[1])
        grid[pr][pc] = "@"

    lines = [
        "             11111",
        "   012345678901234",
    ]
    for r in range(GRID_ROWS):
        lines.append(f"{r}: " + "".join(grid[r]))
    return "\n".join(lines)


def render_floor_ascii(
    rooms: Mapping[tuple[int, int], RoomMemory],
    current_room: tuple[int, int],
) -> str:
    """Render the fairly explored `Hippocampus` floor graph as a compact ASCII minimap."""
    if not rooms:
        return ""
    xs = [c[0] for c in rooms]
    ys = [c[1] for c in rooms]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    def _cell_char(coord: tuple[int, int], rm: RoomMemory) -> str:
        if coord == current_room:
            return "@"
        if rm.icon == "boss" or rm.scan == "boss":
            return "B"
        if rm.icon == "treasure":
            return "T"
        if rm.icon == "shop":
            return "$"
        if rm.icon == "terms":
            return "%"
        if rm.state == "seen":
            return "?"
        return "." if rm.cleared else "!"

    lines = [f"origin=({min_x},{min_y}) x→right y→down"]
    for y in range(min_y, max_y + 1):
        row_parts: list[str] = []
        link_parts: list[str] = []
        for x in range(min_x, max_x + 1):
            rm = rooms.get((x, y))
            if rm is not None:
                row_parts.append(f"[{_cell_char((x, y), rm)}]")
                has_right = bool(rm.links.get("right") and (x + 1, y) in rooms)
                row_parts.append("-" if has_right else " ")
                has_down = bool(rm.links.get("down") and (x, y + 1) in rooms)
                link_parts.append(" | " if has_down else "   ")
                link_parts.append(" ")
            else:
                row_parts.append("    ")
                link_parts.append("    ")
        lines.append("".join(row_parts).rstrip())
        if y < max_y:
            link_line = "".join(link_parts).rstrip()
            if link_line.strip():
                lines.append(link_line)
            else:
                lines.append("")
    return "\n".join(lines)


class WakeTrigger(str, Enum):
    """Fair `obs`-detectable events that wake `Cortex` to issue or revise an `Intent`."""

    EPISODE_START = "episode_start"
    ROOM_ENTERED = "room_entered"
    THREAT_APPEARED = "threat_appeared"
    ROOM_CLEARED = "room_cleared"
    INTENT_COMPLETED = "intent_completed"
    DAMAGE_SPIKE = "damage_spike"
    STALLED = "stalled"


@dataclass
class RoomMemory:
    """Fairly observed memory of a single floor room keyed by relative grid coordinate `(gx, gy)`."""

    coord: tuple[int, int]
    state: str = "seen"                                 # "seen" | "visited" | "current"
    icon: str = ""                                      # "", "boss", "treasure", "shop", "secret", "terms"
    cleared: bool = False
    links: dict[str, bool] = field(default_factory=lambda: {d: False for d in DOOR_DIRS})
    doors: dict[str, dict[str, Any]] = field(default_factory=dict)
    pickups: list[dict[str, Any]] = field(default_factory=list)
    scan: str = ""                                      # "", "boss", "secret" (Deep Packet Inspection)
    visit_count: int = 0

    def copy(self) -> RoomMemory:
        return RoomMemory(
            coord=self.coord,
            state=self.state,
            icon=self.icon,
            cleared=self.cleared,
            links=dict(self.links),
            doors={k: dict(v) for k, v in self.doors.items()},
            pickups=[dict(p) for p in self.pickups],
            scan=self.scan,
            visit_count=self.visit_count,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "coord": [self.coord[0], self.coord[1]],
            "state": self.state,
            "cleared": self.cleared,
            "links": [d for d in DOOR_DIRS if self.links.get(d)],
        }
        if self.icon:
            out["icon"] = self.icon
        if self.scan:
            out["scan"] = self.scan
        if self.visit_count:
            out["visits"] = self.visit_count
        if self.doors:
            out["doors"] = {
                d: {k: v for k, v in info.items() if k != "present"}
                for d, info in self.doors.items()
                if info.get("present") or info.get("crack")
            }
        if self.pickups:
            out["pickups"] = [dict(p) for p in self.pickups]
        return out


@dataclass
class DecisionRecord:
    """One closed or in-flight `Cortex` decision stored in `Hippocampus.recent_history`."""

    decision_idx: int
    room: tuple[int, int]
    trigger: str
    intent: dict[str, Any]
    outcome: str = "pending"
    dmg_delta: float = 0.0
    hp_after: float = 0.0
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.decision_idx,
            "room": [self.room[0], self.room[1]],
            "trigger": self.trigger,
            "intent": dict(self.intent),
            "outcome": self.outcome,
            "dmg_delta": round(self.dmg_delta, 2),
            "hp_after": round(self.hp_after, 2),
            "elapsed_s": round(self.elapsed_s, 2),
        }


@dataclass(frozen=True)
class HippocampusSnapshot:
    """Immutable, JSON-serializable fair memory view handed to `Cortex.plan(snapshot, trigger)`."""

    depth: int
    clock_s: float
    decision_idx: int
    current_room: tuple[int, int]
    rooms: dict[tuple[int, int], RoomMemory]
    current_enemies_total: int
    boss_bar: dict[str, Any] | None
    current_pickups: tuple[dict[str, Any], ...]
    player: dict[str, Any]
    active_intent: Intent | None
    recent_history: tuple[DecisionRecord, ...]
    notes: str
    room_ascii: str = ""
    floor_ascii: str = ""
    room_tiles: tuple[tuple[int, ...], ...] = ()
    stalled_in_room: tuple[str, ...] = ()

    def to_json_dict(self, *, include_room_map: bool = True, include_floor_map: bool = True) -> dict[str, Any]:
        """Compact, LLM-friendly structured JSON dictionary (100% fair state)."""
        floor_dict: dict[str, Any] = {
            "depth": self.depth,
            "clock_s": round(self.clock_s, 1),
            "current_room": [self.current_room[0], self.current_room[1]],
            "rooms": {
                f"{gx},{gy}": rm.to_dict()
                for (gx, gy), rm in sorted(self.rooms.items())
            },
        }
        if include_floor_map and self.floor_ascii:
            floor_dict["ascii_map"] = self.floor_ascii

        room_dict: dict[str, Any] = {
            "coord": [self.current_room[0], self.current_room[1]],
            "enemies_total": self.current_enemies_total,
            "boss_bar": dict(self.boss_bar) if self.boss_bar else None,
            "pickups": [dict(p) for p in self.current_pickups],
            "doors": self.rooms[self.current_room].to_dict().get("doors", {})
            if self.current_room in self.rooms
            else {},
            "active_intent": self.active_intent.to_dict() if self.active_intent else None,
        }
        if self.stalled_in_room:
            # Compact deduplicated stall summary (prevents unbounded JSON growth on wedged rooms)
            counts: dict[str, int] = {}
            for lbl in self.stalled_in_room:
                counts[lbl] = counts.get(lbl, 0) + 1
            room_dict["stalled_in_room"] = [
                f"{lbl} (x{n})" if n > 1 else lbl for lbl, n in counts.items()
            ]
        if include_room_map and self.room_ascii:
            room_dict["grid_size"] = [GRID_COLS, GRID_ROWS]
            room_dict["tile_px"] = int(TILE_PX)
            room_dict["ascii_map"] = self.room_ascii

        return {
            "floor": floor_dict,
            "room": room_dict,
            "player": dict(self.player),
            "recent_history": [r.to_dict() for r in self.recent_history],
            "notes": self.notes,
        }


def _vocab_lookup(names: Sequence[str], idx1: int) -> str:
    if 1 <= idx1 <= len(names):
        return names[idx1 - 1]
    return ""


_SCHEMA_DIR = Path(__file__).resolve().parents[2] / "schema"


@lru_cache(maxsize=1)
def load_item_catalog() -> dict[str, dict[str, Any]]:
    """Load the frozen fair item text catalog (`schema/item_catalog.json`: name, tagline, desc, max_charge).

    Contains strictly the strings rendered on pickup banners (`player.js`) and the pause screen (`screens.js`)
    for the 50 passive + 5 active items in `BindingOfTheAgent v1.0` (§3.3 fair).
    """
    path = _SCHEMA_DIR / "item_catalog.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data.get("items", {})
    return {str(k): dict(v) for k, v in items.items()}


def _item_card(item_id: str, catalog: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Build a compact fair item descriptor `{id, name, tagline, desc}` from the static UI catalog."""
    meta = catalog.get(item_id)
    if not meta:
        return {"id": item_id, "name": item_id}
    card: dict[str, Any] = {
        "id": item_id,
        "name": str(meta.get("name") or item_id),
    }
    if meta.get("tagline"):
        card["tagline"] = str(meta["tagline"])
    if meta.get("desc"):
        card["desc"] = str(meta["desc"])
    if "max_charge" in meta:
        card["max_charge"] = int(meta["max_charge"])
    return card


class Hippocampus:
    """Per-environment fair spatial & episodic memory tracker + `Cortex` wake-trigger detector."""

    def __init__(
        self,
        vocab: Mapping[str, Sequence[str]] | None = None,
        *,
        item_catalog: Mapping[str, Mapping[str, Any]] | None = None,
        decisions_per_sec: float = 15.0,
        damage_spike_threshold: float = 2.0,
        stall_seconds: float = 5.0,
        arrival_radius: float = 28.0,
        max_history: int = 10,
        max_notes_chars: int = 512,
    ):
        self.vocab = dict(vocab) if vocab is not None else load_obs_vocab("v8")
        self.item_catalog: dict[str, dict[str, Any]] = (
            {str(k): dict(v) for k, v in item_catalog.items()}
            if item_catalog is not None
            else load_item_catalog()
        )
        self.decisions_per_sec = float(decisions_per_sec)
        self.damage_spike_threshold = float(damage_spike_threshold)
        self.stall_decisions = max(1, int(round(stall_seconds * decisions_per_sec)))
        self.arrival_radius = float(arrival_radius)
        self.max_history = int(max_history)
        self.max_notes_chars = int(max_notes_chars)
        sprites = list(self.vocab.get("sprites", ()))
        self._bomb_sprite_id: int = (sprites.index("bomb") + 1) if "bomb" in sprites else 0
        self.reset()

    def reset(self) -> None:
        self.initialized = False
        self.decision_idx = 0
        self.depth = 1
        self.clock_s = 0.0
        self.current_room: tuple[int, int] = (0, 0)
        self.rooms: dict[tuple[int, int], RoomMemory] = {}
        self.current_enemies_total = 0
        self.boss_bar: dict[str, Any] | None = None
        self.current_pickups: list[dict[str, Any]] = []
        self.player_state: dict[str, Any] = {}
        self.active_intent: Intent | None = None
        self.recent_history: deque[DecisionRecord] = deque(maxlen=self.max_history)
        self.notes: str = ""

        # Delta & trigger tracking
        self._prev_xy: tuple[float, float] | None = None
        self._prev_eff_hp: float | None = None
        self._prev_enemies_total: int = 0
        self._prev_combat_closed: bool = False
        self._damage_in_room: float = 0.0
        self._damage_since_cortex: float = 0.0
        self._intent_start_decision: int = 0
        self._best_dist: float = float("inf")
        self._last_progress_decision: int = 0
        self._target_seen_since_plan: bool = False
        self._bomb_seen_since_plan: bool = False
        self._last_tiles: np.ndarray | None = None
        self._last_enemies: np.ndarray | None = None
        self._last_enemy_mask: np.ndarray | None = None
        self._stalled_in_room: list[str] = []
        self._recent_rooms: deque[tuple[int, int]] = deque(maxlen=8)
        self._last_entry_door: str | None = None
        self.last_room_entered: bool = False
        self.bomb_live: bool = False
        self._pending_memory_events: list[dict[str, Any]] = []
        self._mem_seen_cracks: set[tuple[tuple[int, int], str]] = set()
        self._mem_opened_secrets: set[tuple[tuple[int, int], str]] = set()
        self._mem_seen_pedestals: set[tuple[tuple[int, int], str]] = set()
        self._mem_seen_items: list[str] = []

    def _emit_memory(self, op: str, summary: str, **data: Any) -> None:
        ev: dict[str, Any] = {
            "source": "hippocampus",
            "kind": "memory",
            "op": op,
            "summary": summary,
            "depth": int(self.depth),
            "room": [int(self.current_room[0]), int(self.current_room[1])],
        }
        if data:
            ev["data"] = data
        self._pending_memory_events.append(ev)

    def drain_memory_events(self) -> list[dict[str, Any]]:
        """Return and clear memory-write events recorded since the last drain."""
        if not self._pending_memory_events:
            return []
        out = list(self._pending_memory_events)
        self._pending_memory_events.clear()
        return out

    def _ensure_room(self, coord: tuple[int, int]) -> RoomMemory:
        rm = self.rooms.get(coord)
        if rm is None:
            rm = RoomMemory(coord=coord)
            self.rooms[coord] = rm
        return rm

    def _detect_room_step(self, px: float, py: float, fresh: bool) -> tuple[tuple[int, int] | None, bool]:
        """Classify a room transition into `(door_step, teleported)` strictly from fair player kinematics.

        A wall-to-wall door crossing starts near one wall door and spawns near the opposite wall door.
        A Warp Pipe teleport spawns near `(480, 416)` with `fresh == True` (not wall-to-wall) and must
        be relocalized via the fair `7x5` minimap rather than miscounted as an adjacent door step.
        """
        if self._prev_xy is None:
            return None, False
        prev_x, prev_y = self._prev_xy
        dx = px - prev_x
        dy = py - prev_y
        # Strict wall-to-wall door crossing checks on BOTH entry and exit coordinates (prevents corner
        # Warp Pipe jumps like (800, 160) -> (480, 416) from being misclassified as an up-door step!).
        if prev_x < 190.0 and px > 770.0 and abs(prev_y - 288.0) < 105.0 and abs(py - 288.0) < 105.0:
            return (-1, 0), False   # walked through left door -> spawned at right door (~874, 288)
        if prev_x > 770.0 and px < 190.0 and abs(prev_y - 288.0) < 105.0 and abs(py - 288.0) < 105.0:
            return (1, 0), False    # walked through right door -> spawned at left door (~86, 288)
        if prev_y < 160.0 and py > 430.0 and abs(prev_x - 480.0) < 105.0 and abs(px - 480.0) < 105.0:
            return (0, -1), False   # walked through up door -> spawned at down door (~480, 490)
        if prev_y > 416.0 and py < 150.0 and abs(prev_x - 480.0) < 105.0 and abs(px - 480.0) < 105.0:
            return (0, 1), False    # walked through down door -> spawned at up door (~480, 86)
        if fresh or abs(dx) > 280.0 or abs(dy) > 220.0:
            # Non-wall-to-wall jump (e.g. Warp Pipe) -> relocalize via fair 7x5 minimap!
            return None, True
        return None, False

    def _relocalize_from_minimap(
        self,
        minimap: np.ndarray | None,
        doors: Mapping[str, Mapping[str, Any]],
    ) -> tuple[int, int] | None:
        """Relocalize `current_room` among known rooms after a Warp Pipe teleport using only fair obs."""
        if not self.rooms:
            return None
        present_doors = {d for d, info in doors.items() if info.get("present")}
        icons = self.vocab["map_icons"]

        best_coord: tuple[int, int] | None = None
        best_score = -10**9

        for cand, cand_rm in self.rooms.items():
            # Hard check: if candidate was already visited and has recorded doors, present doors must match.
            if cand_rm.doors:
                cand_doors = {d for d, info in cand_rm.doors.items() if info.get("present")}
                if cand_doors != present_doors:
                    continue
            # Also check recorded links on candidate against present doors.
            score = 0
            if cand_rm.state in ("visited", "current"):
                score += 6
            for d_name in DOOR_DIRS:
                if d_name in present_doors:
                    if cand_rm.links.get(d_name):
                        score += 2
                elif cand_rm.doors and not cand_rm.doors.get(d_name, {}).get("present"):
                    score += 1

            # Match visible 7x5 minimap cells centered at `cand`
            if minimap is not None:
                contradiction = False
                gx, gy = cand
                for r in range(MAP_ROWS):
                    for c in range(MAP_COLS):
                        cell = minimap[r, c]
                        state_id = int(cell[M_STATE])
                        if state_id == 0:
                            continue
                        nb_coord = (gx + (c - MAP_CENTER_C), gy + (r - MAP_CENTER_R))
                        rm = self.rooms.get(nb_coord)
                        st_name = MAP_STATE_NAMES[state_id] if state_id < len(MAP_STATE_NAMES) else "seen"
                        if rm is None:
                            # If minimap says a cell is already visited/current, it should exist in memory
                            if st_name in ("visited", "current"):
                                score -= 12
                            continue
                        if st_name in ("visited", "current") and rm.state in ("visited", "current"):
                            score += 4
                        elif st_name == "seen" and rm.state in ("seen", "visited", "current"):
                            score += 2
                        icon_name = _vocab_lookup(icons, int(cell[M_ICON]))
                        if icon_name and rm.icon:
                            if icon_name == rm.icon:
                                score += 6
                            else:
                                contradiction = True
                                break
                        for d_idx, d_name in enumerate(DOOR_DIRS):
                            has_link = bool(cell[M_LINK_UP + d_idx])
                            if has_link and rm.links.get(d_name):
                                score += 1
                    if contradiction:
                        break
                if contradiction:
                    continue

            if score > best_score:
                best_score = score
                best_coord = cand

        return best_coord

    def _parse_pickups(self, pickups_arr: np.ndarray, pickup_mask: np.ndarray) -> list[dict[str, Any]]:
        sprites = self.vocab["sprites"]
        passives = self.vocab["passive_items"]
        actives = self.vocab["active_items"]
        terms_clauses = self.vocab.get("terms_clauses", ())
        out: list[dict[str, Any]] = []
        has_ped_cols = pickups_arr.shape[-1] >= 11
        has_terms_cols = pickups_arr.shape[-1] >= 14
        for i in range(len(pickup_mask)):
            if not pickup_mask[i]:
                continue
            row = pickups_arr[i]
            t_name = _vocab_lookup(sprites, int(round(float(row[K_TYPE]))))
            px_val = round(float(row[K_X]), 1)
            py_val = round(float(row[K_Y]), 1)
            tc, tr = px_to_tile(px_val, py_val)
            entry: dict[str, Any] = {
                "type": t_name,
                "x": px_val,
                "y": py_val,
                "tile": [tc, tr],
                "r": round(float(row[K_R]), 1),
            }
            price = int(round(float(row[K_PRICE])))
            if price > 0:
                entry["price"] = price
            if t_name == "pipe":
                entry["alpha"] = round(float(row[K_ALPHA]), 2)
            if has_ped_cols:
                ik = int(round(float(row[K_ITEM_KIND])))
                iid = int(round(float(row[K_ITEM_ID])))
                if ik in (1, 2):
                    slug = _vocab_lookup(passives if ik == 1 else actives, iid)
                    card = _item_card(slug, self.item_catalog) if slug else {}
                    entry["item_kind"] = "passive" if ik == 1 else "active"
                    entry["item_id"] = slug
                    entry["item_name"] = card.get("name", slug)
                    if card.get("tagline"):
                        entry["item_tagline"] = card["tagline"]
                    if card.get("desc"):
                        entry["item_desc"] = card["desc"]
                    if "max_charge" in card:
                        entry["item_max_charge"] = card["max_charge"]
                    if has_terms_cols and float(row[K_TERMS_MARKED]) > 0.5:
                        entry["terms"] = True
                        cl_id = int(round(float(row[K_TERMS_CLAUSE])))
                        if cl_id > 0:
                            sec = _vocab_lookup(terms_clauses, cl_id)
                            if sec:
                                entry["terms_clause"] = sec
                                entry["terms_fx"] = TERMS_CLAUSE_FX.get(sec, "")
                            entry["terms_read"] = round(float(row[K_TERMS_READ]), 2)
                elif t_name == "pedestal":
                    entry["item_kind"] = "empty"
            out.append(entry)
        return out

    def _parse_doors(self, doors_arr: np.ndarray) -> tuple[dict[str, dict[str, Any]], bool]:
        door_kinds = self.vocab["door_kinds"]
        doors: dict[str, dict[str, Any]] = {}
        any_combat_closed = False
        for d_idx, d_name in enumerate(DOOR_DIRS):
            row = doors_arr[d_idx]
            present = bool(row[D_PRESENT])
            kind = _vocab_lookup(door_kinds, int(row[D_KIND])) if present else ""
            locked = bool(row[D_LOCKED])
            closed = bool(row[D_CLOSED])
            crack = bool(row[D_CRACK])
            doors[d_name] = {
                "present": present,
                "kind": kind,
                "locked": locked,
                "closed": closed,
                "crack": crack,
            }
            if present and closed and not locked:
                any_combat_closed = True
        return doors, any_combat_closed

    def _ingest_minimap(self, minimap: np.ndarray) -> None:
        icons = self.vocab["map_icons"]
        scans = self.vocab["scan_types"]
        gx, gy = self.current_room
        for r in range(MAP_ROWS):
            for c in range(MAP_COLS):
                cell = minimap[r, c]
                state_id = int(cell[M_STATE])
                scan_id = int(cell[M_SCAN])
                if state_id == 0 and scan_id == 0:
                    continue
                coord = (gx + (c - MAP_CENTER_C), gy + (r - MAP_CENTER_R))
                is_new = coord not in self.rooms
                rm = self._ensure_room(coord)
                prev_icon = rm.icon
                st_name = MAP_STATE_NAMES[state_id] if state_id < len(MAP_STATE_NAMES) else "seen"
                if st_name in ("visited", "current"):
                    rm.state = "current" if coord == self.current_room else "visited"
                elif rm.state == "none":
                    rm.state = "seen"
                icon_name = _vocab_lookup(icons, int(cell[M_ICON]))
                if icon_name:
                    rm.icon = icon_name
                if is_new and coord != self.current_room:
                    tag = f" [{rm.icon}]" if rm.icon else ""
                    self._emit_memory("room_discovered", f"Mapped room ({coord[0]}, {coord[1]}){tag}", coord=[coord[0], coord[1]], icon=rm.icon or None)
                elif rm.icon and rm.icon != prev_icon:
                    self._emit_memory("room_tagged", f"Tagged ({coord[0]}, {coord[1]}) as {rm.icon}", coord=[coord[0], coord[1]], icon=rm.icon)
                scan_name = _vocab_lookup(scans, scan_id)
                if scan_name and not bool(cell[M_SCAN_EDGE]):
                    rm.scan = scan_name
                for d_idx, d_name in enumerate(DOOR_DIRS):
                    if cell[M_LINK_UP + d_idx]:
                        rm.links[d_name] = True
                        dx, dy = DOOR_STEP[d_name]
                        nb = self._ensure_room((coord[0] + dx, coord[1] + dy))
                        nb.links[OPPOSITE_DIR[d_name]] = True

    def _ingest_current_room(
        self,
        doors: dict[str, dict[str, Any]],
        pickups: list[dict[str, Any]],
        enemies_total: int,
        any_combat_closed: bool,
        room_entered: bool,
    ) -> None:
        # Downgrade previous "current" states to "visited"
        for coord, rm in self.rooms.items():
            if rm.state == "current" and coord != self.current_room:
                rm.state = "visited"
        cur = self._ensure_room(self.current_room)
        was_cleared = cur.cleared
        cur.state = "current"
        if room_entered or cur.visit_count == 0:
            cur.visit_count += 1
        cur.doors = doors
        cur.pickups = [dict(p) for p in pickups]
        if enemies_total == 0 and not any_combat_closed:
            cur.cleared = True
            if not was_cleared and not room_entered and cur.visit_count > 0:
                self._emit_memory("room_cleared", f"Marked room ({self.current_room[0]}, {self.current_room[1]}) cleared")
        elif enemies_total > 0:
            cur.cleared = False

        # Track secret wall cracks / openings & pedestal items spotted in this room
        for d_name, d_info in doors.items():
            key = (self.current_room, d_name)
            if not d_info["present"] and d_info.get("crack") and key not in self._mem_seen_cracks:
                self._mem_seen_cracks.add(key)
                self._emit_memory("secret_crack", f"Noted cracked {d_name} wall in ({self.current_room[0]}, {self.current_room[1]})", dir=d_name)
            elif d_info["present"] and d_info.get("kind") == "secret" and key not in self._mem_opened_secrets:
                self._mem_opened_secrets.add(key)
                if key in self._mem_seen_cracks:
                    self._emit_memory("secret_opened", f"Secret {d_name} doorway opened!", dir=d_name)
        for pk in pickups:
            if pk.get("type") == "pedestal" and pk.get("item_kind") in ("passive", "active"):
                slug = str(pk.get("item_id") or pk.get("item_name") or "item")
                pkey = (self.current_room, slug)
                if pkey not in self._mem_seen_pedestals:
                    self._mem_seen_pedestals.add(pkey)
                    name = pk.get("item_name", slug)
                    extra = f" ({pk['price']}c)" if pk.get("price") else (" (Terms)" if pk.get("terms") else "")
                    self._emit_memory("item_seen", f"Pedestal spotted: {name}{extra}", item=name, price=pk.get("price", 0), terms=bool(pk.get("terms")))

        # Every present visible door also proves a fair link + visible frame icon (boss/treasure/shop) to that neighbor.
        gx, gy = self.current_room
        for d_name, d_info in doors.items():
            if not d_info["present"]:
                continue
            cur.links[d_name] = True
            dx, dy = DOOR_STEP[d_name]
            nb_coord = (gx + dx, gy + dy)
            nb_new = nb_coord not in self.rooms
            nb = self._ensure_room(nb_coord)
            nb_prev_icon = nb.icon
            nb.links[OPPOSITE_DIR[d_name]] = True
            if d_info["kind"] in SPECIAL_DOOR_ICONS and cur.icon != d_info["kind"] and not nb.icon:
                nb.icon = d_info["kind"]
            if nb_new:
                tag = f" [{nb.icon}]" if nb.icon else ""
                self._emit_memory("room_discovered", f"Linked {d_name} → ({nb_coord[0]}, {nb_coord[1]}){tag}", coord=[nb_coord[0], nb_coord[1]], dir=d_name, icon=nb.icon or None)
            elif nb.icon and nb.icon != nb_prev_icon:
                self._emit_memory("room_tagged", f"Door {d_name} leads to {nb.icon} ({nb_coord[0]}, {nb_coord[1]})", coord=[nb_coord[0], nb_coord[1]], icon=nb.icon)

    def _has_live_bomb(self, obs: Mapping[str, np.ndarray]) -> bool:
        """Return True iff a ticking Force Push bomb is visibly on screen in `obs['shots']`."""
        if self._bomb_sprite_id <= 0 or "shots" not in obs or "shot_mask" not in obs:
            return False
        shots = obs["shots"]
        mask = obs["shot_mask"]
        for i in range(len(mask)):
            if mask[i] and int(round(float(shots[i, 0]))) == self._bomb_sprite_id:
                return True
        return False

    def _check_intent_completed(
        self,
        px: float,
        py: float,
        pickups: list[dict[str, Any]],
        doors: Mapping[str, Mapping[str, Any]],
        tiles: np.ndarray | None,
        pushes: int,
        hearts_vis: bool,
        bomb_live: bool,
    ) -> bool:
        intent = self.active_intent
        if intent is None:
            return False
        if intent.mode == IntentMode.BOMB_POINT:
            if bomb_live:
                self._bomb_seen_since_plan = True
                return False
            # Secret wall opened (or crack gone)
            if intent.target_kind == "secret_wall" and intent.door_dir:
                d_info = doors.get(intent.door_dir)
                if d_info and (d_info.get("present") or not d_info.get("crack")):
                    return True
            # Destructible rock / prop / cactus cleared to floor
            if intent.target_kind in ("rock", "prop", "cactus") and tiles is not None:
                tc, tr = px_to_tile(intent.target_x, intent.target_y)
                if int(tiles[tr, tc]) == 0:
                    return True
            # Planted bomb has finished detonating
            if self._bomb_seen_since_plan:
                return True
            # Out of bombs with no live bomb on screen -> wake Cortex immediately instead of stalling 5 s
            if hearts_vis and pushes <= 0:
                return True
            return False
        if intent.mode != IntentMode.GOTO_POINT:
            return False
        # Door & trapdoor crossings complete via ROOM_ENTERED (or episode end), never prematurely at the edge.
        if intent.target_kind in ("door", "trapdoor"):
            return False
        dist = float(np.hypot(px - intent.target_x, py - intent.target_y))
        if intent.target_kind in ("pickup", "pedestal"):
            still_present = False
            for pk in pickups:
                if float(np.hypot(pk["x"] - intent.target_x, pk["y"] - intent.target_y)) <= 44.0:
                    if intent.target_kind == "pedestal":
                        if pk.get("type") == "pedestal" and pk.get("item_kind") not in (None, "", "empty"):
                            still_present = True
                            break
                    else:
                        if pk.get("type") != "pickup_chest_open":
                            still_present = True
                            break
            if still_present:
                self._target_seen_since_plan = True
                return False
            # Target pickup vanished or pedestal became empty (or chest opened)
            return self._target_seen_since_plan or dist <= self.arrival_radius
        return dist <= self.arrival_radius

    def _close_pending_record(self, outcome: str) -> None:
        if not self.recent_history:
            return
        rec = self.recent_history[-1]
        if rec.outcome != "pending":
            return
        rec.outcome = outcome
        rec.dmg_delta = float(self._damage_since_cortex)
        rec.hp_after = float(self.player_state.get("effective_hp", 0.0))
        rec.elapsed_s = max(0.0, (self.decision_idx - self._intent_start_decision) / self.decisions_per_sec)

    def observe(self, obs: Mapping[str, np.ndarray]) -> WakeTrigger | None:
        """Ingest one single-environment `obs_v5` dict and return a `WakeTrigger` if `Cortex` should run."""
        pl = obs["player"]
        hud = obs["hud"]
        px, py = float(pl[P_X]), float(pl[P_Y])
        fresh = bool(pl[P_FRESH] > 0.5)
        depth = int(round(float(hud[H_DEPTH]))) or 1
        clock_s = float(hud[H_CLOCK])
        enemies_total = int(round(float(hud[H_ENEMIES_TOT])))

        doors, any_combat_closed = self._parse_doors(obs["doors"])
        pickups = self._parse_pickups(obs["pickups"], obs["pickup_mask"])

        # Visible player HUD (respecting Graphics Glitch masks!)
        hearts_vis = bool(pl[P_HEARTS_VIS] > 0.5)
        stats_vis = bool(pl[P_STATS_VIS] > 0.5)
        active_vis = bool(pl[P_ACTIVE_VIS] > 0.5)

        if hearts_vis:
            hp = float(pl[P_HP])
            max_hp = float(pl[P_MAX_HP])
            guard = float(pl[P_GUARD])
            eff_hp = hp + guard
        else:
            hp = self.player_state.get("health", 0.0)
            max_hp = self.player_state.get("max_health", 0.0)
            guard = self.player_state.get("guardrails", 0.0)
            eff_hp = self._prev_eff_hp if self._prev_eff_hp is not None else 0.0

        # Detect floor change / episode start / room transition (door crossing OR warp-pipe teleport)
        episode_start = not self.initialized
        floor_changed = self.initialized and depth != self.depth
        room_entered = False
        oscillating = False

        if episode_start:
            self.initialized = True
            self.depth = depth
            self.current_room = (0, 0)
            self.rooms.clear()
            self._mem_seen_cracks.clear()
            self._mem_opened_secrets.clear()
            self._mem_seen_pedestals.clear()
            self._mem_seen_items.clear()
            self._recent_rooms.clear()
            self._recent_rooms.append(self.current_room)
            self._last_entry_door = None
            room_entered = True
            self._emit_memory("floor_reset", f"Initialized Floor {depth} map at (0, 0)", depth=depth)
        elif floor_changed:
            self.depth = depth
            self.current_room = (0, 0)
            self.rooms.clear()
            self._mem_seen_cracks.clear()
            self._mem_opened_secrets.clear()
            self._mem_seen_pedestals.clear()
            self._damage_in_room = 0.0
            self._stalled_in_room.clear()
            self._recent_rooms.clear()
            self._recent_rooms.append(self.current_room)
            self._last_entry_door = None
            room_entered = True
            self._emit_memory("floor_reset", f"Descended to Floor {depth} — reset floor map", depth=depth)
        else:
            self.decision_idx += 1
            step, teleported = self._detect_room_step(px, py, fresh)
            prev_room = self.current_room
            if step is not None:
                cand_room = (prev_room[0] + step[0], prev_room[1] + step[1])
                # Guard against rare coordinate desync: if cand_room's known doors or minimap icon
                # contradict the live room, relocalize via the fair 7x5 minimap instead of corrupting memory!
                cand_rm = self.rooms.get(cand_room)
                desync = False
                if cand_rm is not None:
                    if cand_rm.doors:
                        live_present = {d for d, info in doors.items() if info.get("present")}
                        mem_present = {d for d, info in cand_rm.doors.items() if info.get("present")}
                        if live_present != mem_present:
                            desync = True
                    if not desync and cand_rm.icon and hud[H_MINIMAP_VIS] > 0.5 and "minimap" in obs:
                        live_icon = _vocab_lookup(self.vocab["map_icons"], int(obs["minimap"][MAP_CENTER_R, MAP_CENTER_C, M_ICON]))
                        if live_icon != cand_rm.icon:
                            desync = True
                if desync:
                    mm = obs["minimap"] if (hud[H_MINIMAP_VIS] > 0.5 and "minimap" in obs) else None
                    reloc = self._relocalize_from_minimap(mm, doors)
                    if reloc is not None:
                        cand_room = reloc
                        self._emit_memory("room_relocalized", f"Relocalized via minimap → ({reloc[0]}, {reloc[1]})", cause="desync", coord=[reloc[0], reloc[1]])
                self.current_room = cand_room
                self._damage_in_room = 0.0
                self._stalled_in_room.clear()
                for d_name, d_step in DOOR_STEP.items():
                    if d_step == step:
                        self._last_entry_door = OPPOSITE_DIR[d_name]
                        break
                room_entered = True
            elif teleported:
                mm = obs["minimap"] if (hud[H_MINIMAP_VIS] > 0.5 and "minimap" in obs) else None
                reloc = self._relocalize_from_minimap(mm, doors)
                if reloc is not None:
                    self.current_room = reloc
                    self._emit_memory("room_relocalized", f"Warp Pipe relocalized → ({reloc[0]}, {reloc[1]})", cause="pipe", coord=[reloc[0], reloc[1]])
                self._damage_in_room = 0.0
                self._stalled_in_room.clear()
                self._last_entry_door = None
                room_entered = True

            if room_entered:
                self._recent_rooms.append(self.current_room)
                # Detect A -> B -> A -> B -> A -> B doorway oscillation (3 round-trips with zero progress)
                if len(self._recent_rooms) >= 6:
                    tail = list(self._recent_rooms)[-6:]
                    if tail[0] != tail[1] and tail[0] == tail[2] == tail[4] and tail[1] == tail[3] == tail[5]:
                        oscillating = True
                        if self._last_entry_door:
                            self._stalled_in_room.append(f"exit:{self._last_entry_door}")
                            self._emit_memory("stall_recorded", f"Doorway oscillation guard: exit:{self._last_entry_door}", label=f"exit:{self._last_entry_door}")

        # Track visible damage deltas
        if hearts_vis and self._prev_eff_hp is not None and not episode_start and eff_hp < self._prev_eff_hp:
            dmg = self._prev_eff_hp - eff_hp
            self._damage_in_room += dmg
            self._damage_since_cortex += dmg
        if hearts_vis:
            self._prev_eff_hp = eff_hp

        # Passive items list (fair screen memory: banner name/tagline + pause-screen description)
        held_items: list[dict[str, Any]] = []
        if "items" in obs and "item_mask" in obs:
            passives = self.vocab["passive_items"]
            for i in range(len(obs["item_mask"])):
                if obs["item_mask"][i]:
                    slug = _vocab_lookup(passives, int(obs["items"][i]))
                    if slug:
                        held_items.append(_item_card(slug, self.item_catalog))
            if len(held_items) > len(self._mem_seen_items):
                for card in held_items[len(self._mem_seen_items):]:
                    self._mem_seen_items.append(card.get("id", card.get("name", "")))
                    if not episode_start:
                        self._emit_memory("item_acquired", f"Acquired item: {card.get('name', card.get('id', '?'))}", item=card.get("name", ""))

        active_slug = _vocab_lookup(self.vocab["active_items"], int(round(float(pl[P_ACTIVE_ITEM])))) if active_vis else ""
        active_max = float(pl[P_ACTIVE_MAX]) if active_vis else 0.0
        active_chg = float(pl[P_ACTIVE_CHG]) if active_vis else 0.0

        self.clock_s = clock_s
        self.current_enemies_total = enemies_total
        self.current_pickups = pickups
        if hud[H_BOSS_BAR] > 0.5:
            self.boss_bar = {
                "type": _vocab_lookup(self.vocab["bosses"], int(round(float(hud[H_BOSS_TYPE])))),
                "ratio": round(float(hud[H_BOSS_RATIO]), 3),
                "side_quest": bool(hud[H_BOSS_SQ] > 0.5),
            }
        else:
            self.boss_bar = None

        pc, pr = px_to_tile(px, py)
        self.player_state = {
            "x": round(px, 1),
            "y": round(py, 1),
            "tile": [pc, pr],
            "floating": bool(pl[P_FLOAT] > 0.5),
            "hearts_visible": hearts_vis,
            "health": hp,
            "max_health": max_hp,
            "guardrails": guard,
            "effective_hp": eff_hp,
            "credits": int(round(float(pl[P_CREDITS]))),
            "pushes": int(round(float(pl[P_PUSHES]))),
            "approvals": int(round(float(pl[P_APPROVALS]))),
            "damage_in_room": round(self._damage_in_room, 2),
            "items": held_items,
            "items_total": int(round(float(hud[H_ITEMS_TOT]))),
        }
        if stats_vis:
            self.player_state["damage"] = round(float(pl[P_DMG]), 2)
            self.player_state["fire_rate"] = round(float(pl[P_FIRE_RATE]), 2)
            self.player_state["speed"] = round(float(pl[P_SPEED]), 2)
        if active_vis and active_slug:
            active_card = _item_card(active_slug, self.item_catalog)
            active_card["charge"] = int(round(active_chg))
            active_card["max_charge"] = int(round(active_max)) if active_max > 0 else active_card.get("max_charge", 0)
            active_card["ready"] = active_max > 0 and active_chg >= active_max - 1e-4
            self.player_state["active_item"] = active_card
            self.player_state["active_ready"] = active_card["ready"]

        # Ingest persistent map & room memory
        if hud[H_MINIMAP_VIS] > 0.5 and "minimap" in obs:
            self._ingest_minimap(obs["minimap"])
        self._ingest_current_room(doors, pickups, enemies_total, any_combat_closed, room_entered)

        # Evaluate wakeup triggers in strict priority order
        bomb_live = self._has_live_bomb(obs)
        self.bomb_live = bomb_live
        cur_tiles = obs["tiles"] if "tiles" in obs else None
        pushes_now = int(round(float(pl[P_PUSHES])))
        trigger: WakeTrigger | None = None
        if episode_start:
            trigger = WakeTrigger.EPISODE_START
        elif room_entered:
            trigger = WakeTrigger.STALLED if oscillating else WakeTrigger.ROOM_ENTERED
        elif self._prev_enemies_total == 0 and enemies_total > 0:
            trigger = WakeTrigger.THREAT_APPEARED
        elif (self._prev_enemies_total > 0 and enemies_total == 0) or (
            self._prev_combat_closed and not any_combat_closed and enemies_total == 0
        ):
            self._recent_rooms.clear()
            self._recent_rooms.append(self.current_room)
            trigger = WakeTrigger.ROOM_CLEARED
        elif self._check_intent_completed(px, py, pickups, doors, cur_tiles, pushes_now, hearts_vis, bomb_live):
            if self.active_intent is not None and self.active_intent.target_kind in (
                "pickup", "pedestal", "secret_wall", "rock", "prop", "cactus"
            ):
                self._recent_rooms.clear()
                self._recent_rooms.append(self.current_room)
            trigger = WakeTrigger.INTENT_COMPLETED
        elif self._damage_since_cortex >= self.damage_spike_threshold:
            trigger = WakeTrigger.DAMAGE_SPIKE
        elif self.active_intent is not None and self.active_intent.mode in (
            IntentMode.GOTO_POINT, IntentMode.BOMB_POINT
        ):
            if self.active_intent.mode == IntentMode.BOMB_POINT and bomb_live:
                # Retreating from a ticking bomb is expected progress, never a stall.
                self._last_progress_decision = self.decision_idx
            else:
                dist = float(np.hypot(px - self.active_intent.target_x, py - self.active_intent.target_y))
                if dist < self._best_dist - 16.0:
                    self._best_dist = dist
                    self._last_progress_decision = self.decision_idx
                elif (self.decision_idx - self._last_progress_decision) >= self.stall_decisions:
                    trigger = WakeTrigger.STALLED
                    lbl = self.active_intent.label or self.active_intent.target_kind
                    if lbl:
                        self._stalled_in_room.append(lbl)
                        self._emit_memory("stall_recorded", f"Stall detected on '{lbl}'", label=lbl)

        # Close previous decision record if waking up
        if trigger is not None and not episode_start:
            self._close_pending_record(trigger.value)

        self._prev_xy = (px, py)
        self._prev_enemies_total = enemies_total
        self._prev_combat_closed = any_combat_closed
        self._last_tiles = obs["tiles"].copy() if "tiles" in obs else None
        self._last_enemies = obs["enemies"].copy() if "enemies" in obs else None
        self._last_enemy_mask = obs["enemy_mask"].copy() if "enemy_mask" in obs else None
        self.last_room_entered = room_entered
        return trigger

    def record_plan(self, intent: Intent, trigger: WakeTrigger, notes: str | None = None) -> None:
        """Store a newly issued `Cortex` `Intent` (and optional LLM notes) into `Hippocampus`."""
        self.active_intent = intent
        self._damage_since_cortex = 0.0
        self._intent_start_decision = self.decision_idx
        self._last_progress_decision = self.decision_idx
        self._target_seen_since_plan = False
        self._bomb_seen_since_plan = False
        if intent.mode in (IntentMode.GOTO_POINT, IntentMode.BOMB_POINT) and self._prev_xy is not None:
            self._best_dist = float(np.hypot(self._prev_xy[0] - intent.target_x, self._prev_xy[1] - intent.target_y))
        else:
            self._best_dist = float("inf")

        if notes is not None:
            cleaned = str(notes).strip()
            if cleaned:
                clipped = cleaned[: self.max_notes_chars]
                if clipped != self.notes:
                    self._emit_memory("notes_written", f"Updated scratchpad notes", notes=clipped)
                self.notes = clipped

        self.recent_history.append(
            DecisionRecord(
                decision_idx=self.decision_idx,
                room=self.current_room,
                trigger=trigger.value,
                intent=intent.to_dict(),
                outcome="pending",
                dmg_delta=0.0,
                hp_after=float(self.player_state.get("effective_hp", 0.0)),
                elapsed_s=0.0,
            )
        )

    def snapshot(self, *, include_ascii: bool = True) -> HippocampusSnapshot:
        """Create an immutable snapshot of all fair memory for `Cortex.plan(...)`."""
        cur_rm = self.rooms.get(self.current_room)
        room_ascii = ""
        floor_ascii = ""
        if include_ascii:
            room_ascii = render_room_ascii(
                self._last_tiles,
                player_xy=self._prev_xy,
                doors=cur_rm.doors if cur_rm is not None else None,
                pickups=self.current_pickups,
                enemies=self._last_enemies,
                enemy_mask=self._last_enemy_mask,
            )
            floor_ascii = render_floor_ascii(self.rooms, self.current_room)
        room_tiles: tuple[tuple[int, ...], ...] = ()
        if self._last_tiles is not None and self._last_tiles.shape == (GRID_ROWS, GRID_COLS):
            room_tiles = tuple(tuple(int(x) for x in row) for row in self._last_tiles)
        return HippocampusSnapshot(
            depth=self.depth,
            clock_s=self.clock_s,
            decision_idx=self.decision_idx,
            current_room=self.current_room,
            rooms={k: v.copy() for k, v in self.rooms.items()},
            current_enemies_total=self.current_enemies_total,
            boss_bar=dict(self.boss_bar) if self.boss_bar else None,
            current_pickups=tuple(dict(p) for p in self.current_pickups),
            player=dict(self.player_state),
            active_intent=self.active_intent,
            recent_history=tuple(self.recent_history),
            notes=self.notes,
            room_ascii=room_ascii,
            floor_ascii=floor_ascii,
            room_tiles=room_tiles,
            stalled_in_room=tuple(self._stalled_in_room),
        )
