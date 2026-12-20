"""Intent — compact grounded command interface from `Cortex` (Layer 2) to `Cerebellum` (Layer 1).

See `docs/LAB_NOTEBOOK.md` (Entry 13) for the two-layer architecture spec:
  - `COMBAT`: survive and clear the current room/boss (ignores target coordinates; avoids leaving open doors).
  - `GOTO_POINT`: navigate around obstacles, pits, and spikes to room pixel `(target_x, target_y)` while staying
    alive. Unifies doors, trapdoor, pickups, chests, and pedestals into one grounded spatial primitive.

The mode enum is intentionally extensible (future `BOMB_POINT`, `COMBAT_KITE`, `COMBAT_AGGRO`, etc.).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import heapq
from typing import Any, Mapping, Sequence

import numpy as np

# Room geometry constants matching `BindingOfTheAgent` (`B.C`) and `model.py`.
ROOM_W = 960.0
ROOM_H = 576.0
TILE_PX = 64.0
GRID_ROWS = 9
GRID_COLS = 15
ISO_PX_SCALE = ROOM_W

# Exact door tile centers in room pixels (`B.C.DOOR_TILES`: up=(7,0), right=(14,4), down=(7,8), left=(0,4)).
DOOR_TARGET_XY: dict[str, tuple[float, float]] = {
    "up": (7.5 * TILE_PX, 0.5 * TILE_PX),        # (480, 32)
    "right": (14.5 * TILE_PX, 4.5 * TILE_PX),    # (928, 288)
    "down": (7.5 * TILE_PX, 8.5 * TILE_PX),      # (480, 544)
    "left": (0.5 * TILE_PX, 4.5 * TILE_PX),      # (32, 288)
}

DOOR_STEP: dict[str, tuple[int, int]] = {
    "up": (0, -1),
    "right": (1, 0),
    "down": (0, 1),
    "left": (-1, 0),
}

OPPOSITE_DIR: dict[str, str] = {
    "up": "down",
    "right": "left",
    "down": "up",
    "left": "right",
}


class IntentMode(IntEnum):
    """Macro-command mode passed from `Cortex` to `Cerebellum`."""

    COMBAT = 0
    GOTO_POINT = 1


NUM_INTENT_MODES = len(IntentMode)
# [mode one-hot (2), dx/960, dy/960, dist/960, ux, uy, tx/960, ty/576] = 9 floats
INTENT_DIM = NUM_INTENT_MODES + 7


@dataclass(frozen=True)
class Intent:
    """One grounded room-level command issued by `Cortex` for `Cerebellum` to execute."""

    mode: IntentMode
    target_x: float = 0.0
    target_y: float = 0.0
    label: str = ""
    target_kind: str = ""          # "", "door", "pickup", "pedestal", "trapdoor", "point"
    door_dir: str | None = None    # "up" | "right" | "down" | "left" when target_kind == "door"
    reason: str = ""

    @classmethod
    def combat(cls, label: str = "clear_room", reason: str = "") -> Intent:
        return cls(mode=IntentMode.COMBAT, label=label, reason=reason)

    @classmethod
    def goto_point(
        cls,
        x: float,
        y: float,
        *,
        label: str = "goto",
        target_kind: str = "point",
        door_dir: str | None = None,
        reason: str = "",
    ) -> Intent:
        return cls(
            mode=IntentMode.GOTO_POINT,
            target_x=float(x),
            target_y=float(y),
            label=label,
            target_kind=target_kind,
            door_dir=door_dir,
            reason=reason,
        )

    @classmethod
    def exit_door(cls, direction: str, reason: str = "") -> Intent:
        if direction not in DOOR_TARGET_XY:
            raise ValueError(f"unknown door direction {direction!r}")
        tx, ty = DOOR_TARGET_XY[direction]
        return cls.goto_point(
            tx,
            ty,
            label=f"exit:{direction}",
            target_kind="door",
            door_dir=direction,
            reason=reason,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "mode": self.mode.name,
            "label": self.label,
        }
        if self.mode == IntentMode.GOTO_POINT:
            out["target"] = [round(self.target_x, 1), round(self.target_y, 1)]
        if self.target_kind:
            out["target_kind"] = self.target_kind
        if self.door_dir:
            out["door_dir"] = self.door_dir
        if self.reason:
            out["reason"] = self.reason
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Intent:
        raw_mode = data["mode"]
        mode = IntentMode[raw_mode] if isinstance(raw_mode, str) else IntentMode(int(raw_mode))
        target = data.get("target")
        tx = float(target[0]) if target is not None else float(data.get("target_x", 0.0))
        ty = float(target[1]) if target is not None else float(data.get("target_y", 0.0))
        return cls(
            mode=mode,
            target_x=tx,
            target_y=ty,
            label=str(data.get("label", "")),
            target_kind=str(data.get("target_kind", "")),
            door_dir=data.get("door_dir"),
            reason=str(data.get("reason", "")),
        )


def encode_intent_np(intent: Intent, player_xy: tuple[float, float] | np.ndarray) -> np.ndarray:
    """Encode a single `Intent` + current player `(px, py)` into an isotropic `(INTENT_DIM,)` float32 vector.

    Layout (`INTENT_DIM = 9`):
      `[is_combat, is_goto, dx/960, dy/960, dist/960, ux, uy, tx/960, ty/576]`
    Target features are exact zeros whenever `mode == IntentMode.COMBAT`.
    """
    vec = np.zeros(INTENT_DIM, dtype=np.float32)
    vec[int(intent.mode)] = 1.0
    if intent.mode == IntentMode.GOTO_POINT:
        px = float(player_xy[0])
        py = float(player_xy[1])
        dx_px = intent.target_x - px
        dy_px = intent.target_y - py
        dist_px = float(np.hypot(dx_px, dy_px))
        inv = 1.0 / max(dist_px, 1e-3)
        vec[NUM_INTENT_MODES + 0] = dx_px / ISO_PX_SCALE
        vec[NUM_INTENT_MODES + 1] = dy_px / ISO_PX_SCALE
        vec[NUM_INTENT_MODES + 2] = dist_px / ISO_PX_SCALE
        vec[NUM_INTENT_MODES + 3] = dx_px * inv if dist_px > 1e-3 else 0.0
        vec[NUM_INTENT_MODES + 4] = dy_px * inv if dist_px > 1e-3 else 0.0
        vec[NUM_INTENT_MODES + 5] = intent.target_x / ROOM_W
        vec[NUM_INTENT_MODES + 6] = intent.target_y / ROOM_H
    return vec


def encode_intent_batch_np(intents: Sequence[Intent], player_xy: np.ndarray) -> np.ndarray:
    """Vectorized batch encoding `(B,)` intents + `(B, 2)` player positions -> `(B, INTENT_DIM)` float32."""
    n = len(intents)
    out = np.zeros((n, INTENT_DIM), dtype=np.float32)
    for i, intent in enumerate(intents):
        out[i] = encode_intent_np(intent, player_xy[i])
    return out


def shortest_path_field(
    tiles: np.ndarray,
    target_col: int,
    target_row: int,
    *,
    floating: bool = False,
    spike_cost: float = 4.0,
) -> np.ndarray:
    """Fair Dijkstra shortest-path distance (in tiles) from every tile to `(target_col, target_row)`.

    Uses ONLY the visible `9x15` `obs_v5` tile classes (`0:floor`, `5:spikes`, `6:door`; `4:pit` passable
    when `floating=True`). All other tiles (`wall/rock/block/prop/cactus`) are impassable (`inf`), except
    the target tile itself is always seeded at `0.0` (so open doors on outer wall borders work seamlessly).
    """
    dist = np.full((GRID_ROWS, GRID_COLS), np.inf, dtype=np.float64)
    tc = int(np.clip(target_col, 0, GRID_COLS - 1))
    tr = int(np.clip(target_row, 0, GRID_ROWS - 1))
    dist[tr, tc] = 0.0
    pq: list[tuple[float, int, int]] = [(0.0, tc, tr)]
    sp_cost = max(1.0, float(spike_cost))
    while pq:
        d, c, r = heapq.heappop(pq)
        if d > dist[r, c]:
            continue
        for dc, dr in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            nc, nr = c + dc, r + dr
            if not (0 <= nc < GRID_COLS and 0 <= nr < GRID_ROWS):
                continue
            t = int(tiles[nr, nc])
            if t == 0 or t == 6:
                step_cost = 1.0
            elif t == 4 and floating:
                step_cost = 1.0
            elif t == 5:
                step_cost = 1.0 if floating else sp_cost
            else:
                continue
            nd = d + step_cost
            if nd < dist[nr, nc]:
                dist[nr, nc] = nd
                heapq.heappush(pq, (nd, nc, nr))
    return dist


def encode_intent_grid_np(intent: Intent) -> np.ndarray:
    """Encode a `GOTO_POINT` target as a one-hot `(9, 15)` float32 tile-grid channel (all zeros in `COMBAT`)."""
    grid = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)
    if intent.mode == IntentMode.GOTO_POINT:
        col = int(np.clip(intent.target_x // TILE_PX, 0, GRID_COLS - 1))
        row = int(np.clip(intent.target_y // TILE_PX, 0, GRID_ROWS - 1))
        grid[row, col] = 1.0
    return grid


def encode_geodesic_grid_np(
    intent: Intent,
    tiles: np.ndarray,
    *,
    floating: bool = False,
    spike_cost: float = 4.0,
    decay: float = 8.0,
    dist_field: np.ndarray | None = None,
) -> np.ndarray:
    """Encode a `GOTO_POINT` target as a smooth fair geodesic potential field `exp(-d / decay)` in `(9, 15)`.

    Target tile = `1.0`, reachable tiles decay monotonically with shortest-path distance around rocks/pits/spikes,
    impassable/unreachable tiles = `0.0`, and `COMBAT` mode = all zeros. A `3x3` conv at `(px, py)` directly
    reads the local steepest-ascent direction along the shortest path around arbitrary room obstacles.
    """
    if intent.mode != IntentMode.GOTO_POINT:
        return np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)
    if dist_field is None:
        col = int(np.clip(intent.target_x // TILE_PX, 0, GRID_COLS - 1))
        row = int(np.clip(intent.target_y // TILE_PX, 0, GRID_ROWS - 1))
        dist_field = shortest_path_field(tiles, col, row, floating=floating, spike_cost=spike_cost)
    finite = np.isfinite(dist_field)
    grid = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)
    if finite.any():
        grid[finite] = np.exp(-dist_field[finite] / max(float(decay), 1e-3)).astype(np.float32)
    return grid
