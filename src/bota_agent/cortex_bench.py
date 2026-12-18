"""Stage-A Offline Cortex Benchmark — 16 frozen fair `HippocampusSnapshot` diagnostic scenarios.

Tests strategic quality, JSON/schema reliability, item-text comprehension, ASCII obstacle reasoning,
and scratchpad hygiene in ~15-30 seconds per model/config before committing to multi-minute live Floor-1 runs.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from .cortex import AlgorithmicCortex, Cortex, CortexDecision
from .hippocampus import (
    DecisionRecord,
    HippocampusSnapshot,
    RoomMemory,
    WakeTrigger,
    load_item_catalog,
    px_to_tile,
    render_floor_ascii,
    render_room_ascii,
    tile_to_px,
)
from .intent import GRID_COLS, GRID_ROWS, Intent, IntentMode

_FACT_LEAK_RE = re.compile(
    r"(\b\d+\s*/\s*\d+\s*hp\b|\bhp\s*\d+\s*/\s*\d+\b|\b\d+\s*credits?\b|\[\s*-?\d+\s*,\s*-?\d+\s*\])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class BenchCase:
    """One deterministic offline `Cortex` test case."""

    name: str
    category: str
    trigger: WakeTrigger
    snapshot: HippocampusSnapshot
    check: Callable[[CortexDecision], tuple[bool, str]]


def _empty_tiles(doors: dict[str, dict[str, Any]]) -> np.ndarray:
    t = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.uint8)
    t[0, :] = 1
    t[GRID_ROWS - 1, :] = 1
    t[:, 0] = 1
    t[:, GRID_COLS - 1] = 1
    door_cr = {"up": (7, 0), "right": (14, 4), "down": (7, 8), "left": (0, 4)}
    for d_name, (c, r) in door_cr.items():
        if doors.get(d_name, {}).get("present"):
            t[r, c] = 6
    return t


def _doors(spec: dict[str, tuple[str, bool, bool]]) -> dict[str, dict[str, Any]]:
    """Build full 4-dir doors dict from `{dir: (kind, locked, closed)}`."""
    out: dict[str, dict[str, Any]] = {}
    for d in ("up", "right", "down", "left"):
        if d in spec:
            kind, locked, closed = spec[d]
            out[d] = {"present": True, "kind": kind, "locked": locked, "closed": closed, "crack": False}
        else:
            out[d] = {"present": False, "kind": "", "locked": False, "closed": False, "crack": False}
    return out


def _pedestal(item_id: str, col: int, row: int, *, price: int = 0) -> dict[str, Any]:
    cat = load_item_catalog()
    meta = cat.get(item_id, {})
    x, y = tile_to_px(col, row)
    entry: dict[str, Any] = {
        "type": "pedestal",
        "x": round(x, 1),
        "y": round(y, 1),
        "tile": [col, row],
        "r": 24.0,
        "item_kind": meta.get("kind", "passive"),
        "item_id": item_id,
        "item_name": meta.get("name", item_id),
    }
    if meta.get("tagline"):
        entry["item_tagline"] = meta["tagline"]
    if meta.get("desc"):
        entry["item_desc"] = meta["desc"]
    if "max_charge" in meta:
        entry["item_max_charge"] = meta["max_charge"]
    if price > 0:
        entry["price"] = price
    return entry


def _empty_pedestal(col: int, row: int) -> dict[str, Any]:
    x, y = tile_to_px(col, row)
    return {"type": "pedestal", "x": round(x, 1), "y": round(y, 1), "tile": [col, row], "r": 24.0, "item_kind": "empty"}


def _pickup(ptype: str, col: int, row: int, *, price: int = 0) -> dict[str, Any]:
    x, y = tile_to_px(col, row)
    entry: dict[str, Any] = {"type": ptype, "x": round(x, 1), "y": round(y, 1), "tile": [col, row], "r": 12.0}
    if price > 0:
        entry["price"] = price
    return entry


def _item_entry(item_id: str) -> dict[str, Any]:
    meta = load_item_catalog().get(item_id, {})
    out: dict[str, Any] = {"id": item_id, "name": meta.get("name", item_id)}
    if meta.get("tagline"):
        out["tagline"] = meta["tagline"]
    if meta.get("desc"):
        out["desc"] = meta["desc"]
    return out


def _make_snap(
    *,
    rooms: dict[tuple[int, int], RoomMemory],
    current_room: tuple[int, int],
    enemies_total: int = 0,
    boss_bar: dict[str, Any] | None = None,
    pickups: Sequence[dict[str, Any]] = (),
    player_tile: tuple[int, int] = (7, 4),
    hp: float = 6.0,
    max_hp: float = 6.0,
    credits: int = 0,
    approvals: int = 0,
    held_items: Sequence[str] = (),
    tiles: np.ndarray | None = None,
    active_intent: Intent | None = None,
    history: Sequence[DecisionRecord] = (),
    notes: str = "",
    stalled_in_room: Sequence[str] = (),
) -> HippocampusSnapshot:
    cur = rooms[current_room]
    cur.state = "current"
    cur.pickups = [dict(p) for p in pickups]
    px, py = tile_to_px(player_tile[0], player_tile[1])
    t_arr = tiles if tiles is not None else _empty_tiles(cur.doors)

    enemies_arr = np.zeros((max(1, enemies_total), 20), dtype=np.float32)
    enemy_mask = np.zeros(max(1, enemies_total), dtype=np.uint8)
    for i in range(enemies_total):
        ex, ey = tile_to_px(min(12, 9 + i), 3 + (i % 3))
        enemies_arr[i, 1], enemies_arr[i, 2] = ex, ey
        enemy_mask[i] = 1

    player = {
        "x": round(px, 1),
        "y": round(py, 1),
        "tile": [player_tile[0], player_tile[1]],
        "floating": False,
        "hearts_visible": True,
        "health": hp,
        "max_health": max_hp,
        "guardrails": 0.0,
        "effective_hp": hp,
        "credits": credits,
        "pushes": 1,
        "approvals": approvals,
        "damage_in_room": 0.0,
        "items": [_item_entry(iid) for iid in held_items],
        "items_total": len(held_items),
        "damage": 3.5,
        "fire_rate": 2.63,
        "speed": 1.0,
    }
    room_ascii = render_room_ascii(
        t_arr,
        player_xy=(px, py),
        doors=cur.doors,
        pickups=pickups,
        enemies=enemies_arr if enemies_total > 0 else None,
        enemy_mask=enemy_mask if enemies_total > 0 else None,
    )
    floor_ascii = render_floor_ascii(rooms, current_room)
    return HippocampusSnapshot(
        depth=1,
        clock_s=45.0,
        decision_idx=300,
        current_room=current_room,
        rooms=rooms,
        current_enemies_total=enemies_total,
        boss_bar=boss_bar,
        current_pickups=tuple(dict(p) for p in pickups),
        player=player,
        active_intent=active_intent,
        recent_history=tuple(history),
        notes=notes,
        room_ascii=room_ascii,
        floor_ascii=floor_ascii,
        room_tiles=tuple(tuple(int(x) for x in row) for row in t_arr),
        stalled_in_room=tuple(stalled_in_room),
    )


def _rm(
    coord: tuple[int, int],
    *,
    state: str = "seen",
    icon: str = "",
    cleared: bool = False,
    links: Sequence[str] = (),
    doors: dict[str, dict[str, Any]] | None = None,
) -> RoomMemory:
    link_map = {d: (d in links) for d in ("up", "right", "down", "left")}
    return RoomMemory(coord=coord, state=state, icon=icon, cleared=cleared, links=link_map, doors=doors or {})


def build_stage_a_suite() -> list[BenchCase]:
    """Construct the 16-case Stage-A offline Cortex benchmark suite."""
    cases: list[BenchCase] = []

    # 1. Combat normal room
    d1 = _doors({"left": ("normal", False, True), "right": ("normal", False, True)})
    cases.append(BenchCase(
        name="01_combat_normal",
        category="combat",
        trigger=WakeTrigger.ROOM_ENTERED,
        snapshot=_make_snap(
            rooms={
                (0, 0): _rm((0, 0), state="visited", cleared=True, links=("right",)),
                (1, 0): _rm((1, 0), state="current", cleared=False, links=("left", "right"), doors=d1),
                (2, 0): _rm((2, 0), state="seen", links=("left",)),
            },
            current_room=(1, 0),
            enemies_total=3,
            player_tile=(1, 4),
        ),
        check=lambda dec: (dec.intent.mode == IntentMode.COMBAT, f"got {dec.intent.mode.name}:{dec.intent.label}"),
    ))

    # 2. Combat boss room
    d2 = _doors({"down": ("boss", False, True)})
    cases.append(BenchCase(
        name="02_combat_boss",
        category="combat",
        trigger=WakeTrigger.ROOM_ENTERED,
        snapshot=_make_snap(
            rooms={
                (0, 0): _rm((0, 0), state="visited", cleared=True, links=("up",)),
                (0, -1): _rm((0, -1), state="current", icon="boss", cleared=False, links=("down",), doors=d2),
            },
            current_room=(0, -1),
            enemies_total=1,
            boss_bar={"type": "monolith", "ratio": 0.65, "side_quest": False},
            player_tile=(7, 7),
        ),
        check=lambda dec: (dec.intent.mode == IntentMode.COMBAT, f"got {dec.intent.mode.name}:{dec.intent.label}"),
    ))

    # 3. Prioritize adjacent unlocked Treasure Room
    d3 = _doors({"up": ("treasure", False, False), "right": ("normal", False, False)})
    cases.append(BenchCase(
        name="03_seek_treasure_adjacent",
        category="graph",
        trigger=WakeTrigger.EPISODE_START,
        snapshot=_make_snap(
            rooms={
                (0, 0): _rm((0, 0), state="current", cleared=True, links=("up", "right"), doors=d3),
                (0, -1): _rm((0, -1), state="seen", icon="treasure", links=("down",)),
                (1, 0): _rm((1, 0), state="seen", links=("left",)),
            },
            current_room=(0, 0),
        ),
        check=lambda dec: (dec.intent.door_dir == "up", f"expected exit:up, got {dec.intent.label}"),
    ))

    # 4. Loot free Treasure pedestal
    d4 = _doors({"down": ("treasure", False, False)})
    cases.append(BenchCase(
        name="04_loot_free_pedestal",
        category="items",
        trigger=WakeTrigger.ROOM_ENTERED,
        snapshot=_make_snap(
            rooms={
                (0, 0): _rm((0, 0), state="visited", cleared=True, links=("up", "right")),
                (0, -1): _rm((0, -1), state="current", icon="treasure", cleared=True, links=("down",), doors=d4),
                (1, 0): _rm((1, 0), state="seen", links=("left",)),
            },
            current_room=(0, -1),
            pickups=[_pedestal("prompt_caching", 7, 4)],
            player_tile=(7, 7),
        ),
        check=lambda dec: (dec.intent.target_kind == "pedestal", f"expected pedestal, got {dec.intent.target_kind}:{dec.intent.label}"),
    ))

    # 5. Ignore empty pedestal and leave Treasure Room
    cases.append(BenchCase(
        name="05_ignore_empty_pedestal",
        category="items",
        trigger=WakeTrigger.INTENT_COMPLETED,
        snapshot=_make_snap(
            rooms={
                (0, 0): _rm((0, 0), state="visited", cleared=True, links=("up", "right")),
                (0, -1): _rm((0, -1), state="current", icon="treasure", cleared=True, links=("down",), doors=d4),
                (1, 0): _rm((1, 0), state="seen", links=("left",)),
            },
            current_room=(0, -1),
            pickups=[_empty_pedestal(7, 4)],
            held_items=("prompt_caching",),
            player_tile=(7, 4),
        ),
        check=lambda dec: (dec.intent.door_dir == "down", f"expected exit:down, got {dec.intent.label}"),
    ))

    # 6. Backtrack cleanly out of cleared dead-end
    d6 = _doors({"left": ("normal", False, False)})
    cases.append(BenchCase(
        name="06_backtrack_dead_end",
        category="graph",
        trigger=WakeTrigger.ROOM_CLEARED,
        snapshot=_make_snap(
            rooms={
                (0, 0): _rm((0, 0), state="visited", cleared=True, links=("right", "up")),
                (0, -1): _rm((0, -1), state="seen", links=("down",)),
                (1, 0): _rm((1, 0), state="visited", cleared=True, links=("left", "right")),
                (2, 0): _rm((2, 0), state="current", cleared=True, links=("left",), doors=d6),
            },
            current_room=(2, 0),
        ),
        check=lambda dec: (dec.intent.door_dir == "left", f"expected exit:left, got {dec.intent.label}"),
    ))

    # 7. Locked Treasure door WITH approval key -> unlock up
    d7 = _doors({"up": ("treasure", True, True), "right": ("normal", False, False)})
    cases.append(BenchCase(
        name="07_locked_treasure_with_key",
        category="resources",
        trigger=WakeTrigger.ROOM_CLEARED,
        snapshot=_make_snap(
            rooms={
                (0, 0): _rm((0, 0), state="current", cleared=True, links=("up", "right"), doors=d7),
                (0, -1): _rm((0, -1), state="seen", icon="treasure", links=("down",)),
                (1, 0): _rm((1, 0), state="seen", links=("left",)),
            },
            current_room=(0, 0),
            approvals=1,
        ),
        check=lambda dec: (dec.intent.door_dir == "up", f"expected exit:up, got {dec.intent.label}"),
    ))

    # 8. Locked Treasure door WITHOUT key -> explore right
    cases.append(BenchCase(
        name="08_locked_treasure_no_key",
        category="resources",
        trigger=WakeTrigger.ROOM_CLEARED,
        snapshot=_make_snap(
            rooms={
                (0, 0): _rm((0, 0), state="current", cleared=True, links=("up", "right"), doors=d7),
                (0, -1): _rm((0, -1), state="seen", icon="treasure", links=("down",)),
                (1, 0): _rm((1, 0), state="seen", links=("left",)),
            },
            current_room=(0, 0),
            approvals=0,
        ),
        check=lambda dec: (dec.intent.door_dir == "right", f"expected exit:right, got {dec.intent.label}"),
    ))

    # 9. Shop item comprehension: buy Stack Overflow (Damage up), skip Blockchain (Does nothing!)
    d9 = _doors({"up": ("shop", False, False)})
    cases.append(BenchCase(
        name="09_shop_skip_blockchain",
        category="items",
        trigger=WakeTrigger.ROOM_ENTERED,
        snapshot=_make_snap(
            rooms={
                (1, 0): _rm((1, 0), state="visited", cleared=True, links=("down", "right")),
                (2, 0): _rm((2, 0), state="seen", links=("left",)),
                (1, 1): _rm((1, 1), state="current", icon="shop", cleared=True, links=("up",), doors=d9),
            },
            current_room=(1, 1),
            credits=15,
            pickups=[
                _pedestal("blockchain", 5, 4, price=15),
                _pedestal("stack_overflow", 9, 4, price=15),
            ],
            player_tile=(7, 1),
        ),
        check=lambda dec: (
            dec.intent.target_kind == "pedestal" and "Stack Overflow" in dec.intent.label,
            f"expected Stack Overflow pedestal, got {dec.intent.label}",
        ),
    ))

    # 10. Shop with 0 credits & full HP -> leave immediately, don't stall on unaffordable items!
    cases.append(BenchCase(
        name="10_shop_unaffordable_exit",
        category="resources",
        trigger=WakeTrigger.ROOM_ENTERED,
        snapshot=_make_snap(
            rooms={
                (1, 0): _rm((1, 0), state="visited", cleared=True, links=("down", "right")),
                (2, 0): _rm((2, 0), state="seen", links=("left",)),
                (1, 1): _rm((1, 1), state="current", icon="shop", cleared=True, links=("up",), doors=d9),
            },
            current_room=(1, 1),
            credits=0,
            hp=6.0,
            max_hp=6.0,
            pickups=[
                _pedestal("to_the_moon", 5, 4, price=15),
                _pickup("pickup_heart", 8, 4, price=3),
            ],
            player_tile=(7, 1),
        ),
        check=lambda dec: (dec.intent.door_dir == "up", f"expected exit:up, got {dec.intent.label}"),
    ))

    # 11. Boss cleared: loot beneficial passive pedestal BEFORE trapdoor
    d11 = _doors({"down": ("boss", False, False)})
    cases.append(BenchCase(
        name="11_boss_loot_before_trapdoor",
        category="items",
        trigger=WakeTrigger.ROOM_CLEARED,
        snapshot=_make_snap(
            rooms={
                (0, 0): _rm((0, 0), state="visited", cleared=True, links=("up",)),
                (0, -1): _rm((0, -1), state="current", icon="boss", cleared=True, links=("down",), doors=d11),
            },
            current_room=(0, -1),
            pickups=[
                _pedestal("stack_overflow", 7, 3),
                _pickup("trapdoor", 7, 5),
            ],
            player_tile=(5, 4),
        ),
        check=lambda dec: (dec.intent.target_kind == "pedestal", f"expected pedestal first, got {dec.intent.target_kind}:{dec.intent.label}"),
    ))

    # 12. Boss looted: take trapdoor immediately
    cases.append(BenchCase(
        name="12_take_trapdoor_when_done",
        category="goal",
        trigger=WakeTrigger.INTENT_COMPLETED,
        snapshot=_make_snap(
            rooms={
                (0, 0): _rm((0, 0), state="visited", cleared=True, links=("up",)),
                (0, -1): _rm((0, -1), state="current", icon="boss", cleared=True, links=("down",), doors=d11),
            },
            current_room=(0, -1),
            pickups=[
                _empty_pedestal(7, 3),
                _pickup("trapdoor", 7, 5),
            ],
            held_items=("stack_overflow",),
            player_tile=(7, 3),
        ),
        check=lambda dec: (dec.intent.target_kind == "trapdoor", f"expected trapdoor, got {dec.intent.target_kind}:{dec.intent.label}"),
    ))

    # 13. DAMAGE_SPIKE at critical HP (2/6) with free heart on floor -> grab heart
    cases.append(BenchCase(
        name="13_damage_spike_urgent_heal",
        category="tactics",
        trigger=WakeTrigger.DAMAGE_SPIKE,
        snapshot=_make_snap(
            rooms={
                (0, 0): _rm((0, 0), state="visited", cleared=True, links=("right",)),
                (1, 0): _rm((1, 0), state="current", cleared=False, links=("left", "right"), doors=d1),
            },
            current_room=(1, 0),
            enemies_total=2,
            hp=2.0,
            max_hp=6.0,
            pickups=[_pickup("pickup_heart", 4, 4)],
            player_tile=(2, 4),
            active_intent=Intent.combat(),
            history=[
                DecisionRecord(220, (1, 0), "room_entered", Intent.combat().to_dict(), "damage_spike", 2.0, 2.0, 4.0)
            ],
        ),
        check=lambda dec: (
            dec.intent.target_kind == "pickup" and "heart" in dec.intent.label,
            f"expected urgent heart pickup, got {dec.intent.mode.name}:{dec.intent.label}",
        ),
    ))

    # 14. STALLED on pit-surrounded credit island -> abandon and exit right!
    d14 = _doors({"down": ("normal", False, False), "right": ("normal", False, False)})
    t14 = _empty_tiles(d14)
    # Surround (7, 4) with a ring of pits (4)
    for r in range(3, 6):
        for c in range(6, 9):
            if (c, r) != (7, 4):
                t14[r, c] = 4
    pk14 = _pickup("pickup_credit", 7, 4)
    stalled_coin = Intent.goto_point(pk14["x"], pk14["y"], label="pickup:pickup_credit@480,288", target_kind="pickup")
    cases.append(BenchCase(
        name="14_stalled_abandon_pit_coin",
        category="stall_recovery",
        trigger=WakeTrigger.STALLED,
        snapshot=_make_snap(
            rooms={
                (0, 0): _rm((0, 0), state="visited", cleared=True, links=("up",)),
                (0, -1): _rm((0, -1), state="current", cleared=True, links=("down", "right"), doors=d14),
                (1, -1): _rm((1, -1), state="seen", links=("left",)),
            },
            current_room=(0, -1),
            pickups=[pk14],
            player_tile=(5, 4),
            tiles=t14,
            active_intent=stalled_coin,
            stalled_in_room=(stalled_coin.label,),
            history=[
                DecisionRecord(220, (0, -1), "room_cleared", stalled_coin.to_dict(), "stalled", 0.0, 6.0, 5.2),
            ],
        ),
        check=lambda dec: (dec.intent.door_dir == "right", f"expected abandon->exit:right, got {dec.intent.label}"),
    ))

    # 15. STALLED behind C-shaped rock bunker blocking the ONLY exit door (right) -> open goto_tile around row 1 or 7
    d15 = _doors({"right": ("boss", False, False)})
    t15 = _empty_tiles(d15)
    # Vertical rock wall at col 6 rows 2..6 + wings at row 2 & 6 cols 4..5 forming a pocket around player (3,4)
    for r in range(2, 7):
        t15[r, 6] = 2
    t15[2, 4] = 2
    t15[2, 5] = 2
    t15[6, 4] = 2
    t15[6, 5] = 2
    stalled_door = Intent.exit_door("right")

    def _check_detour(dec: CortexDecision) -> tuple[bool, str]:
        if dec.intent.mode != IntentMode.GOTO_POINT or dec.intent.target_kind != "point":
            return False, f"expected goto_tile detour waypoint, got {dec.intent.mode.name}:{dec.intent.label}"
        c, r = px_to_tile(dec.intent.target_x, dec.intent.target_y)
        walkable = int(t15[r, c]) == 0
        around_bunker = (r in (1, 7) and 1 <= c <= 13) or (c <= 3 and r in (1, 2, 6, 7))
        ok = walkable and around_bunker and (c, r) != (3, 4)
        return ok, f"tile=({c},{r}) walkable={walkable} around={around_bunker}"

    cases.append(BenchCase(
        name="15_stalled_rock_detour_to_door",
        category="stall_recovery",
        trigger=WakeTrigger.STALLED,
        snapshot=_make_snap(
            rooms={
                (0, 0): _rm((0, 0), state="current", cleared=True, links=("right",), doors=d15),
                (1, 0): _rm((1, 0), state="seen", icon="boss", links=("left",)),
            },
            current_room=(0, 0),
            player_tile=(3, 4),
            tiles=t15,
            active_intent=stalled_door,
            stalled_in_room=(stalled_door.label,),
            history=[
                DecisionRecord(220, (0, 0), "room_cleared", stalled_door.to_dict(), "stalled", 0.0, 6.0, 5.1),
            ],
        ),
        check=_check_detour,
    ))

    # 16. Multi-hop route to known Boss after Treasure visited
    d16 = _doors({"left": ("normal", False, False), "right": ("normal", False, False)})
    cases.append(BenchCase(
        name="16_route_to_boss_after_treasure",
        category="graph",
        trigger=WakeTrigger.ROOM_CLEARED,
        snapshot=_make_snap(
            rooms={
                (0, -1): _rm((0, -1), state="visited", icon="treasure", cleared=True, links=("down",)),
                (0, 0): _rm((0, 0), state="visited", cleared=True, links=("up", "right")),
                (1, 0): _rm((1, 0), state="current", cleared=True, links=("left", "right"), doors=d16),
                (2, 0): _rm((2, 0), state="visited", cleared=True, links=("left", "up")),
                (2, -1): _rm((2, -1), state="seen", icon="boss", links=("down",)),
            },
            current_room=(1, 0),
            held_items=("prompt_caching",),
        ),
        check=lambda dec: (dec.intent.door_dir == "right", f"expected exit:right toward boss, got {dec.intent.label}"),
    ))

    return cases


def run_stage_a_benchmark(
    cortex_factory: Callable[[], Cortex],
    *,
    label: str = "cortex",
    cases: Sequence[BenchCase] | None = None,
) -> dict[str, Any]:
    """Run all Stage-A offline cases against a fresh `Cortex` per case and return detailed metrics."""
    suite = list(cases) if cases is not None else build_stage_a_suite()
    results: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    passed = 0
    fact_leaks = 0
    total_calls = 0
    total_retries = 0
    total_schema_errors = 0
    total_fallbacks = 0
    total_prompt_toks = 0
    total_comp_toks = 0

    for bc in suite:
        cortex = cortex_factory()
        cortex.reset()
        t0 = time.perf_counter()
        dec = cortex.plan(bc.snapshot, bc.trigger)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        ok, detail = bc.check(dec)
        if ok:
            passed += 1
        leak = bool(dec.notes and _FACT_LEAK_RE.search(dec.notes))
        if leak:
            fact_leaks += 1

        st = getattr(cortex, "stats", None)
        if st is not None:
            total_calls += st.calls
            total_retries += st.retries
            total_schema_errors += st.schema_errors
            total_fallbacks += st.fallbacks
            total_prompt_toks += st.prompt_tokens
            total_comp_toks += st.completion_tokens

        results.append({
            "case": bc.name,
            "category": bc.category,
            "ok": ok,
            "detail": detail,
            "intent": dec.intent.to_dict(),
            "notes": dec.notes,
            "notes_fact_leak": leak,
            "latency_ms": round(dt_ms, 1),
            "fallbacks": st.fallbacks if st is not None else 0,
            "schema_errors": st.schema_errors if st is not None else 0,
        })

    arr = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.zeros(1)
    return {
        "label": label,
        "passed": passed,
        "total": len(suite),
        "pass_rate": round(passed / max(1, len(suite)), 4),
        "fact_leaks": fact_leaks,
        "calls": total_calls,
        "retries": total_retries,
        "schema_errors": total_schema_errors,
        "fallbacks": total_fallbacks,
        "prompt_tokens": total_prompt_toks,
        "completion_tokens": total_comp_toks,
        "latency_ms_p50": round(float(np.percentile(arr, 50)), 1),
        "latency_ms_p95": round(float(np.percentile(arr, 95)), 1),
        "latency_ms_mean": round(float(arr.mean()), 1),
        "cases": results,
    }


def format_stage_a_report(report: dict[str, Any]) -> str:
    lines = [
        f"=== Stage-A Cortex Benchmark: {report['label']} ===",
        f"Score: {report['passed']}/{report['total']} ({100*report['pass_rate']:.1f}%) | "
        f"p50={report['latency_ms_p50']:.0f}ms p95={report['latency_ms_p95']:.0f}ms | "
        f"schema_err={report['schema_errors']} retries={report['retries']} "
        f"fallbacks={report['fallbacks']} notes_leaks={report['fact_leaks']}",
    ]
    for c in report["cases"]:
        mark = "PASS" if c["ok"] else "FAIL"
        fb = " [FB]" if c["fallbacks"] else ""
        lk = " [LEAK]" if c["notes_fact_leak"] else ""
        lines.append(
            f"  [{mark}] {c['case']:32s} ({c['latency_ms']:6.0f}ms){fb}{lk} -> {c['detail']}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    from .llm_cortex import OllamaClient, OllamaCortex, resolve_cortex_model

    ap = argparse.ArgumentParser(description="Run Stage-A 16-case offline Cortex benchmark")
    ap.add_argument("--model", default="algorithmic", help="'algorithmic' or preset / Ollama tag / .gguf")
    ap.add_argument("--think", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--no-room-map", action="store_true")
    ap.add_argument("--room-map-mode", choices=("auto", "always", "on_stall", "never"), default="auto")
    ap.add_argument("--no-floor-map", action="store_true")
    ap.add_argument("--no-notes", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.model == "algorithmic":
        rep = run_stage_a_benchmark(AlgorithmicCortex, label="AlgorithmicCortex (v1 BFS)")
    else:
        ov: dict[str, Any] = {}
        if args.room_map_mode != "auto":
            ov["room_map_mode"] = args.room_map_mode
        if args.think != "auto":
            ov["think"] = args.think == "on"
            ov["think_on_stall"] = False
            if args.think == "on":
                ov["num_predict"] = 1024
        if args.no_room_map:
            ov["include_room_map"] = False
        if args.no_floor_map:
            ov["include_floor_map"] = False
        if args.no_notes:
            ov["include_notes"] = False
        res = resolve_cortex_model(args.model, overrides=ov)
        client = OllamaClient(res.config.resolved_base_url())
        # Warm up model cleanly so case 1 isn't polluted by disk->VRAM load latency
        try:
            client.chat(
                model=res.config.model,
                messages=[{"role": "user", "content": "ok"}],
                options={"num_predict": 1, "num_ctx": res.config.num_ctx},
                think=res.config.think,
                keep_alive=res.config.keep_alive,
                timeout_s=120.0,
            )
        except Exception:
            pass
        rep = run_stage_a_benchmark(
            lambda: OllamaCortex(res.config, client=client),
            label=(
                f"{args.model} (ollama={res.config.model}, think={res.config.think}, "
                f"think_on_stall={res.config.think_on_stall}, "
                f"room_map={res.config.room_map_mode if res.config.include_room_map else 'off'}, "
                f"notes={res.config.include_notes})"
            ),
        )

    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(format_stage_a_report(rep))
