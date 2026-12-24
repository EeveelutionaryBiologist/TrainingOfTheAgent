"""Ollama-backed Local LLM `Cortex` (Layer 2) for Binding of the Agent.

Plugs directly behind the `Cortex` protocol in `cortex.py` (`reset()` / `plan(snapshot, trigger)`),
consuming strictly fair `HippocampusSnapshot` state (including compact ASCII floor & 9x15 room maps)
and compiling validated JSON actions into grounded `Intent` objects for `Cerebellum` (Layer 1).
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

import numpy as np
import yaml

from .cortex import CortexDecision
from .hippocampus import (
    DOOR_DIRS,
    FLOOR_ASCII_LEGEND,
    HippocampusSnapshot,
    ROOM_ASCII_LEGEND,
    WakeTrigger,
    tile_to_px,
)
from .intent import DOOR_STEP, GRID_COLS, GRID_ROWS, Intent, ROOM_H, ROOM_W

_NOTES_SCHEMA_PROP: dict[str, Any] = {
    "type": "string",
    "description": (
        "Strategy-only scratchpad (<= 512 chars): build plan and tactical rules only "
        "(e.g., 'going for fire-rate build, skip shop unless damage up'). Never restate "
        "room coords, visited/cleared flags, HP, credits, items, or history facts."
    ),
}


def build_response_schema(*, include_notes: bool = True, enable_bomb: bool = True) -> dict[str, Any]:
    """Build a discriminated-union (`oneOf`) JSON Schema for Ollama structured decoding.

    Using `oneOf` with exact per-action `required` keys guarantees Ollama's GBNF grammar
    never omits `dir` on `exit_door`/`bomb_wall`, `index` on `pickup`, or `col`/`row` on `goto_tile`/`bomb_tile`.
    Placing `reason` first gives the model a short micro-CoT before committing to `action`.
    """
    def _variant(action_name: str, extra_props: dict[str, Any], extra_req: list[str]) -> dict[str, Any]:
        props: dict[str, Any] = {
            "reason": {"type": "string"},
            "action": {"const": action_name},
        }
        props.update(extra_props)
        if include_notes:
            props["notes"] = dict(_NOTES_SCHEMA_PROP)
        return {
            "type": "object",
            "properties": props,
            "required": ["reason", "action", *extra_req],
            "additionalProperties": False,
        }

    variants = [
        _variant("combat", {}, []),
        _variant("exit_door", {"dir": {"type": "string", "enum": list(DOOR_DIRS)}}, ["dir"]),
        _variant("pickup", {"index": {"type": "integer", "minimum": 0, "maximum": 15}}, ["index"]),
        _variant(
            "goto_tile",
            {
                "col": {"type": "integer", "minimum": 0, "maximum": GRID_COLS - 1},
                "row": {"type": "integer", "minimum": 0, "maximum": GRID_ROWS - 1},
            },
            ["col", "row"],
        ),
    ]
    if enable_bomb:
        variants.append(
            _variant("bomb_wall", {"dir": {"type": "string", "enum": list(DOOR_DIRS)}}, ["dir"])
        )
        variants.append(
            _variant(
                "bomb_tile",
                {
                    "col": {"type": "integer", "minimum": 1, "maximum": GRID_COLS - 2},
                    "row": {"type": "integer", "minimum": 1, "maximum": GRID_ROWS - 2},
                },
                ["col", "row"],
            )
        )
    return {"oneOf": variants}


# Default grounded JSON schema passed to Ollama's `format` parameter.
CORTEX_RESPONSE_SCHEMA: dict[str, Any] = build_response_schema(include_notes=True)

DEFAULT_SYSTEM_PROMPT = (
    "You are Cortex, the strategic planner for an autonomous player in a top-down roguelike dungeon.\n"
    "A fast motor policy (Cerebellum) handles dodging, aiming, and walking to your chosen target.\n"
    "Your job is room-level and floor-level strategy using ONLY the provided fair state and ASCII maps.\n\n"
    "Goal: Explore Floor 1 efficiently (visit the Treasure Room for a free item when reachable), defeat the "
    "Floor Boss, and enter the Trapdoor to descend.\n\n"
    "Respond ONLY with a single JSON object (put concise `reason` <= 12 words FIRST, then `action` + required fields):\n"
    '- {"reason": "...", "action": "combat"} -> Fight enemies/boss in the current room.\n'
    '- {"reason": "...", "action": "exit_door", "dir": "up|right|down|left"} -> Walk through a passable door listed in DOORS_HERE.\n'
    '- {"reason": "...", "action": "pickup", "index": 0} -> Collect/enter a COLLECTIBLE item/pedestal/trapdoor in PICKUPS_HERE.\n'
    '- {"reason": "...", "action": "goto_tile", "col": 0..14, "row": 0..8} -> Move to an open walkable `.` tile on ROOM_MAP.\n'
    '- {"reason": "...", "action": "bomb_wall", "dir": "up|right|down|left"} -> Place a Force Push bomb at a CRACKED secret wall listed in CRACKED_WALLS_HERE (requires player.pushes > 0) and step back safely.\n'
    '- {"reason": "...", "action": "bomb_tile", "col": 1..13, "row": 1..7} -> Place a Force Push bomb at a rock `R` / prop `p` / cactus `C` tile on ROOM_MAP (requires player.pushes > 0) and step back safely.\n'
    '- Optional "notes": STRATEGY-ONLY scratchpad (<= 512 chars, persisted across calls; omit to keep unchanged). '
    'Record ONLY high-level build direction or tactical intent (e.g., "going for fire-rate build, skip shop unless '
    'damage item; kite boss at range"). NEVER write factual state (room coords, visited/cleared rooms, HP, credits, '
    'inventory, or past outcomes) here — `floor`, `room`, `player`, and `recent_history` already hold all facts '
    'authoritatively.\n\n'
    "Rules:\n"
    "1. COMBAT: If enemies_total > 0, choose `combat` — EXCEPT on `damage_spike` when HP <= 2 and a FREE heart/guardrail "
    "is collectible on the floor, in which case grab the heart first.\n"
    "2. DOORS & KEYS: Only pick a passable door from DOORS_HERE. If a locked Treasure Room door can be unlocked "
    "(player.approvals > 0), prioritize unlocking it for the free item!\n"
    "3. ITEMS & SHOPS: Never pick EMPTY pedestals, UNAFFORDABLE shop items, or hearts at FULL HP. Read item names, "
    "taglines, and descriptions to buy strong upgrades and skip joke/useless items (like Blockchain). After killing "
    "the boss, collect any beneficial free pedestal before taking the Trapdoor.\n"
    "4. FLOOR ROUTING: Use FLOOR_MAP to prefer Treasure Room -> unvisited rooms / Boss -> Trapdoor; backtrack cleanly "
    "out of cleared dead-ends.\n"
    "5. STALLED RECOVERY: If `trigger` is `stalled` on a non-essential pickup (credit, push, heart) or a pickup "
    "surrounded by pits `~` / rocks `R`, ABANDON it immediately and take a passable door instead. Only use `goto_tile` "
    "when a REQUIRED exit door, free pedestal, or trapdoor is blocked by rocks/blocks (`R`/`B`) — and choose an open `.` "
    "corridor gap/corner tile AROUND the obstacle (e.g. row 1 or row 7 around a central rock wall, NOT on the far side "
    "directly behind the wall and NOT your current tile).\n"
    "6. SECRET WALLS: In a cleared room, if CRACKED_WALLS_HERE lists a cracked wall and player.pushes >= 1, use "
    "`bomb_wall` to open the secret room (free Secret-pool item or credits + bomb refund), then enter it!"
)


class OllamaError(RuntimeError):
    """Raised when the Ollama HTTP backend fails or returns an unreadable payload."""


class CortexValidationError(ValueError):
    """Raised when an LLM response is invalid JSON or specifies an illegal action for the current state."""


def normalize_ollama_base_url(base_url: str | None = None) -> str:
    raw = (base_url or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").strip()
    if not raw.startswith(("http://", "https://")):
        raw = f"http://{raw}"
    return raw.rstrip("/")


@dataclass(frozen=True)
class OllamaConfig:
    """Configuration for `OllamaCortex`."""

    model: str = "qwen3:8b"
    base_url: str | None = None
    temperature: float = 0.0
    num_ctx: int = 4096
    num_predict: int = 256
    think: bool | None = False          # False disables unbounded CoT on thinking models; True enables; None omits field
    think_on_stall: bool = False        # Selective System-2 thinking ONLY on the first N `STALLED` triggers per room
    max_think_stalls_per_room: int = 2  # Caps System-2 thinking per room so wedged seeds never burn minutes
    think_num_predict: int = 1536       # Token budget when thinking is active (avoids truncating JSON after <think>)
    timeout_s: float = 120.0
    max_retries: int = 1
    include_room_map: bool = True
    room_map_mode: str = "on_stall"     # "always" | "on_stall" | "never"
    include_floor_map: bool = True
    include_notes: bool = True
    enable_bomb: bool = True
    history_turns: int = 0              # 0 = stateless snapshot-per-call; >0 = rolling multi-turn chat window
    keep_alive: str | None = "10m"
    system_prompt: str | None = None
    raise_on_error: bool = False
    record_trace: bool = False
    preset: str | None = None
    source_gguf: str | None = None

    def resolved_base_url(self) -> str:
        return normalize_ollama_base_url(self.base_url)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "model": self.model,
            "base_url": self.resolved_base_url(),
            "temperature": self.temperature,
            "num_ctx": self.num_ctx,
            "num_predict": self.num_predict,
            "think": self.think,
            "think_on_stall": self.think_on_stall,
            "think_num_predict": self.think_num_predict,
            "timeout_s": self.timeout_s,
            "max_retries": self.max_retries,
            "include_room_map": self.include_room_map,
            "room_map_mode": self.room_map_mode,
            "include_floor_map": self.include_floor_map,
            "include_notes": self.include_notes,
            "enable_bomb": self.enable_bomb,
            "history_turns": self.history_turns,
            "keep_alive": self.keep_alive,
        }
        if self.preset:
            out["preset"] = self.preset
        if self.source_gguf:
            out["source_gguf"] = self.source_gguf
        return out


@dataclass(frozen=True)
class OllamaChatResult:
    """Normalized result of one Ollama `/api/chat` call."""

    content: str
    thinking: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)


class ChatTransport(Protocol):
    """Minimal transport interface implemented by `OllamaClient` (and mockable in tests)."""

    def chat(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, str]],
        format_schema: Mapping[str, Any] | None = None,
        options: Mapping[str, Any] | None = None,
        think: bool | None = None,
        keep_alive: str | None = None,
        timeout_s: float = 30.0,
    ) -> OllamaChatResult: ...


class OllamaClient:
    """Zero-dependency HTTP client for a local Ollama server (`/api/chat`, `/api/tags`) + GGUF import."""

    def __init__(self, base_url: str | None = None):
        self.base_url = normalize_ollama_base_url(base_url)
        self._no_think_models: set[str] = set()

    def _request_json(
        self,
        path: str,
        payload: Mapping[str, Any] | None = None,
        *,
        timeout_s: float = 30.0,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                pass
            raise OllamaError(f"Ollama HTTP {exc.code} at {url}: {err_body}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise OllamaError(f"Ollama connection failed at {url}: {exc}") from exc

        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            raise OllamaError(f"Ollama returned non-JSON body from {url}: {body[:200]!r}") from exc
        if not isinstance(parsed, dict):
            raise OllamaError(f"Ollama returned unexpected JSON type {type(parsed).__name__} from {url}")
        return parsed

    def is_alive(self, timeout_s: float = 2.0) -> bool:
        try:
            self._request_json("/api/tags", timeout_s=timeout_s)
            return True
        except OllamaError:
            return False

    def list_models(self, timeout_s: float = 5.0) -> list[str]:
        data = self._request_json("/api/tags", timeout_s=timeout_s)
        models = data.get("models") or []
        return [str(m["name"]) for m in models if isinstance(m, Mapping) and "name" in m]

    def ensure_gguf_model(
        self,
        gguf_path: str | Path,
        *,
        tag: str | None = None,
        runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    ) -> str:
        """Ensure a local `.gguf` file is registered in Ollama via `ollama create` (idempotent)."""
        path = Path(gguf_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"GGUF model file not found: {path}")
        if path.suffix.lower() != ".gguf":
            raise ValueError(f"expected a .gguf model file, got: {path}")

        model_tag = tag or gguf_model_tag(path)
        existing: list[str] = []
        try:
            existing = self.list_models()
        except OllamaError:
            existing = []
        if model_tag in existing or f"{model_tag}:latest" in existing:
            return model_tag

        run_fn = runner or subprocess.run
        env = dict(os.environ)
        env["OLLAMA_HOST"] = self.base_url
        with tempfile.NamedTemporaryFile("w", suffix=".Modelfile", encoding="utf-8", delete=False) as tf:
            tf.write(f"FROM {path}\n")
            modelfile_path = tf.name
        try:
            proc = run_fn(
                ["ollama", "create", model_tag, "-f", modelfile_path],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout or "").strip()
                raise OllamaError(f"`ollama create {model_tag}` failed (rc={proc.returncode}): {err}")
        except FileNotFoundError as exc:
            raise OllamaError("`ollama` CLI not found on PATH; cannot register local .gguf file") from exc
        finally:
            try:
                os.unlink(modelfile_path)
            except OSError:
                pass
        return model_tag

    def chat(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, str]],
        format_schema: Mapping[str, Any] | None = None,
        options: Mapping[str, Any] | None = None,
        think: bool | None = None,
        keep_alive: str | None = None,
        timeout_s: float = 30.0,
    ) -> OllamaChatResult:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [dict(m) for m in messages],
            "stream": False,
        }
        if format_schema is not None:
            payload["format"] = dict(format_schema)
        if options:
            payload["options"] = dict(options)
        if think is not None and model not in self._no_think_models:
            payload["think"] = bool(think)
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive

        t0 = time.perf_counter()
        try:
            raw = self._request_json("/api/chat", payload, timeout_s=timeout_s)
        except OllamaError as exc:
            # Some Ollama models / custom GGUFs reject the `think` parameter with HTTP 400; retry cleanly once.
            if "think" in payload and "HTTP 400" in str(exc) and "think" in str(exc).lower():
                self._no_think_models.add(model)
                payload.pop("think", None)
                raw = self._request_json("/api/chat", payload, timeout_s=timeout_s)
            else:
                raise
        latency_ms = (time.perf_counter() - t0) * 1000.0

        msg = raw.get("message")
        if not isinstance(msg, Mapping):
            raise OllamaError(f"Ollama `/api/chat` response missing `message`: {raw}")
        content = str(msg.get("content", ""))
        thinking = str(msg.get("thinking", ""))
        return OllamaChatResult(
            content=content,
            thinking=thinking,
            prompt_tokens=int(raw.get("prompt_eval_count") or 0),
            completion_tokens=int(raw.get("eval_count") or 0),
            latency_ms=latency_ms,
            raw=raw,
        )


_RED_HEART_TYPES = frozenset({"pickup_heart", "pickup_heart_half"})
_IMPASSABLE_TILES = frozenset({1, 2, 3, 7, 8})  # wall, rock, block, prop, cactus (4=pit handled via floating)


def _has_swap_file(snapshot: HippocampusSnapshot) -> bool:
    for it in snapshot.player.get("items") or ():
        if isinstance(it, Mapping) and it.get("id") == "swap_file":
            return True
        if it == "swap_file":
            return True
    return False


def _pickup_block_reason(pk: Mapping[str, Any], snapshot: HippocampusSnapshot) -> str | None:
    """Return a fair human-visible reason why `pk` cannot be collected right now, or `None` if collectible."""
    ptype = str(pk.get("type", ""))
    if ptype == "pedestal" and pk.get("item_kind") in (None, "", "empty"):
        return "pedestal is EMPTY"
    if ptype == "pedestal" and pk.get("terms"):
        hearts_vis = bool(snapshot.player.get("hearts_visible", True))
        hp = float(snapshot.player.get("health", 0.0))
        if hearts_vis and hp <= 2.0:
            return f"TERMS declined (costs 1 full heart, have {hp:g} half-hearts)"
    if ptype == "pickup_chest_open":
        return "chest is already OPEN"
    price = int(pk.get("price", 0) or 0)
    credits = int(snapshot.player.get("credits", 0) or 0)
    if price > credits:
        return f"UNAFFORDABLE (costs {price}c, have {credits}c)"
    if ptype == "pickup_chest_locked" and int(snapshot.player.get("approvals", 0) or 0) <= 0:
        return "LOCKED chest (have 0 approvals)"
    if ptype in _RED_HEART_TYPES:
        hearts_vis = bool(snapshot.player.get("hearts_visible", True))
        hp = float(snapshot.player.get("health", 0.0))
        max_hp = float(snapshot.player.get("max_health", 0.0))
        if hearts_vis and max_hp > 0 and hp >= max_hp - 1e-4 and not _has_swap_file(snapshot):
            return f"FULL HP ({hp:g}/{max_hp:g})"
    return None


def _summarize_doors(snapshot: HippocampusSnapshot) -> str:
    rm = snapshot.rooms.get(snapshot.current_room)
    if rm is None:
        return "none"
    approvals = int(snapshot.player.get("approvals", 0) or 0)
    gx, gy = snapshot.current_room
    items: list[str] = []
    for d_name in DOOR_DIRS:
        info = rm.doors.get(d_name)
        if not info or not info.get("present"):
            continue
        kind = info.get("kind") or "normal"
        dx, dy = DOOR_STEP[d_name]
        nb = snapshot.rooms.get((gx + dx, gy + dy))
        nb_desc = ""
        if nb is not None:
            nb_tag = nb.icon or "normal"
            nb_state = "unvisited" if nb.state == "seen" else ("cleared" if nb.cleared else "visited")
            nb_desc = f" -> [{gx + dx},{gy + dy}] {nb_tag} ({nb_state})"
        if info.get("locked"):
            if approvals > 0:
                status = f"PASSABLE (LOCKED {kind}; can unlock with {approvals} approval)"
            else:
                status = f"BLOCKED (LOCKED {kind}; 0 approvals)"
        elif info.get("closed"):
            status = f"BLOCKED (COMBAT-CLOSED {kind})"
        else:
            status = f"PASSABLE (OPEN {kind})"
        items.append(f"  - {d_name}: {status}{nb_desc}")
    return "\n".join(items) if items else "  (none)"


def _cracked_walls(snapshot: HippocampusSnapshot) -> list[str]:
    rm = snapshot.rooms.get(snapshot.current_room)
    if rm is None:
        return []
    return [
        d_name
        for d_name in DOOR_DIRS
        if (info := rm.doors.get(d_name)) and not info.get("present") and info.get("crack")
    ]


def _summarize_pickups(snapshot: HippocampusSnapshot) -> str:
    if not snapshot.current_pickups:
        return "  (none)"
    lines: list[str] = []
    for idx, pk in enumerate(snapshot.current_pickups):
        ptype = str(pk.get("type", "pickup"))
        tile = pk.get("tile")
        tile_s = f" @ tile ({tile[0]},{tile[1]})" if tile else ""
        price = int(pk.get("price", 0) or 0)
        blocked = _pickup_block_reason(pk, snapshot)
        if blocked:
            status = f"NOT COLLECTIBLE: {blocked}"
        elif pk.get("terms"):
            if pk.get("terms_clause"):
                status = f"TERMS §{pk['terms_clause']} (costs 1 heart + {pk.get('terms_fx', 'clause')}, read={int(round(100*float(pk.get('terms_read', 0))))}%)"
            else:
                status = "TERMS (costs 1 heart + fine print; approach to read)"
        else:
            status = "FREE" if price == 0 else f"SHOP {price}c (affordable)"
        if ptype == "pedestal" and pk.get("item_kind") not in (None, "", "empty"):
            nm = pk.get("item_name") or pk.get("item_id") or "item"
            tag = f" — {pk['item_tagline']!r}" if pk.get("item_tagline") else ""
            desc = f" ({pk['item_desc']})" if pk.get("item_desc") else ""
            lines.append(f"  - [{idx}] PEDESTAL ({pk['item_kind']}): {nm}{tag}{desc}{tile_s} [{status}]")
        else:
            lines.append(f"  - [{idx}] {ptype}{tile_s} [{status}]")
    return "\n".join(lines)


def build_user_prompt(
    snapshot: HippocampusSnapshot,
    trigger: WakeTrigger,
    *,
    include_room_map: bool = True,
    room_map_mode: str = "always",
    include_floor_map: bool = True,
    include_notes: bool = True,
) -> str:
    """Format a `HippocampusSnapshot` + `WakeTrigger` into a compact prompt with unescaped 2D ASCII maps."""
    # Keep multi-line ASCII maps outside JSON so the LLM reads true 2D grids instead of `\n`-escaped strings.
    state = snapshot.to_json_dict(include_room_map=False, include_floor_map=False)
    if not include_notes:
        state.pop("notes", None)

    # Index room pickups explicitly so `{"action": "pickup", "index": i}` is unambiguous.
    indexed_pickups = []
    for idx, pk in enumerate(state["room"]["pickups"]):
        entry = {"index": idx}
        entry.update(pk)
        indexed_pickups.append(entry)
    state["room"]["pickups"] = indexed_pickups

    parts: list[str] = [
        f"TRIGGER: {trigger.value}",
        f"DOORS_HERE:\n{_summarize_doors(snapshot)}",
        f"PICKUPS_HERE:\n{_summarize_pickups(snapshot)}",
    ]
    cracks = _cracked_walls(snapshot)
    if cracks:
        pushes = int(snapshot.player.get("pushes", 0) or 0)
        parts.append(f"CRACKED_WALLS_HERE: {cracks} (player.pushes={pushes})")
    if include_floor_map and snapshot.floor_ascii:
        parts.append(f"FLOOR_MAP ({FLOOR_ASCII_LEGEND}):\n{snapshot.floor_ascii}")

    show_room = include_room_map and (
        room_map_mode == "always" or (room_map_mode == "on_stall" and trigger == WakeTrigger.STALLED)
    )
    if show_room and snapshot.room_ascii:
        parts.append(
            f"ROOM_MAP (cols 0..{GRID_COLS - 1}, rows 0..{GRID_ROWS - 1}, 64px/tile; {ROOM_ASCII_LEGEND}):\n"
            f"{snapshot.room_ascii}"
        )
    parts.append("STATE_JSON:\n" + json.dumps(state, separators=(",", ":")))
    return "\n\n".join(parts)


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if not text:
        raise CortexValidationError("empty LLM response")
    # Strip accidental `<think>...</think>` prefix if a model emits it inside content
    if "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = _JSON_FENCE_RE.search(text)
        if m:
            try:
                obj = json.loads(m.group(1))
            except json.JSONDecodeError as exc:
                raise CortexValidationError(f"invalid fenced JSON: {exc}") from exc
        else:
            start = text.find("{")
            end = text.rfind("}")
            if start == -1 or end == -1 or end <= start:
                raise CortexValidationError(f"no JSON object found in response: {text[:160]!r}")
            try:
                obj = json.loads(text[start : end + 1])
            except json.JSONDecodeError as exc:
                raise CortexValidationError(f"malformed JSON object: {exc}") from exc
    if not isinstance(obj, dict):
        raise CortexValidationError(f"expected JSON object, got {type(obj).__name__}")
    return obj


def _passable_doors(snapshot: HippocampusSnapshot) -> list[str]:
    rm = snapshot.rooms.get(snapshot.current_room)
    if rm is None:
        return []
    approvals = int(snapshot.player.get("approvals", 0))
    ok: list[str] = []
    for d_name in DOOR_DIRS:
        info = rm.doors.get(d_name)
        if not info or not info.get("present"):
            continue
        if info.get("closed"):
            if info.get("locked") and approvals > 0:
                ok.append(d_name)
        else:
            ok.append(d_name)
    return ok


def parse_cortex_response(raw_text: str, snapshot: HippocampusSnapshot) -> CortexDecision:
    """Parse and validate a grounded LLM JSON response against `snapshot`, returning a `CortexDecision`."""
    obj = _extract_json_object(raw_text)
    action = str(obj.get("action", "")).strip().lower()
    reason = str(obj.get("reason", "")).strip()[:160]
    notes_raw = obj.get("notes", None)
    notes_clean = str(notes_raw).strip() if notes_raw is not None else ""
    notes = notes_clean if notes_clean else None

    if action == "combat":
        label = "fight_boss" if snapshot.boss_bar else "clear_room"
        return CortexDecision(Intent.combat(label=label, reason=reason or "llm combat"), notes=notes)

    if action == "exit_door":
        d_name = str(obj.get("dir", "")).strip().lower()
        if d_name not in DOOR_DIRS:
            raise CortexValidationError(f"`exit_door` requires `dir` in {list(DOOR_DIRS)}, got {d_name!r}")
        passable = _passable_doors(snapshot)
        if d_name not in passable:
            raise CortexValidationError(
                f"door {d_name!r} is not passable in room {list(snapshot.current_room)}; passable doors: {passable}"
            )
        return CortexDecision(Intent.exit_door(d_name, reason=reason or f"exit {d_name}"), notes=notes)

    if action == "pickup":
        raw_idx = obj.get("index", None)
        if isinstance(raw_idx, bool) or not isinstance(raw_idx, (int, float)):
            raise CortexValidationError(f"`pickup` requires integer `index`, got {raw_idx!r}")
        idx = int(raw_idx)
        n_pk = len(snapshot.current_pickups)
        if idx < 0 or idx >= n_pk:
            raise CortexValidationError(f"`pickup` index {idx} out of range (current pickups count: {n_pk})")
        pk = snapshot.current_pickups[idx]
        block_reason = _pickup_block_reason(pk, snapshot)
        if block_reason is not None:
            raise CortexValidationError(f"`pickup` index {idx} cannot be collected: {block_reason}")
        ptype = str(pk.get("type", "pickup"))
        if ptype == "trapdoor":
            t_kind = "trapdoor"
            label = "trapdoor"
        elif ptype == "pedestal":
            t_kind = "pedestal"
            label = f"pedestal:{pk.get('item_name') or idx}"
        else:
            t_kind = "pickup"
            label = f"pickup:{ptype}@{int(round(float(pk['x'])))},{int(round(float(pk['y'])))}"
        return CortexDecision(
            Intent.goto_point(
                float(pk["x"]),
                float(pk["y"]),
                label=label,
                target_kind=t_kind,
                reason=reason or f"pickup {ptype}",
            ),
            notes=notes,
        )

    if action == "goto_tile":
        raw_col = obj.get("col", None)
        raw_row = obj.get("row", None)
        if isinstance(raw_col, bool) or isinstance(raw_row, bool) or not isinstance(raw_col, (int, float)) or not isinstance(raw_row, (int, float)):
            raise CortexValidationError(f"`goto_tile` requires integer `col` and `row`, got col={raw_col!r}, row={raw_row!r}")
        col, row = int(raw_col), int(raw_row)
        if not (0 <= col < GRID_COLS and 0 <= row < GRID_ROWS):
            raise CortexValidationError(
                f"`goto_tile` ({col}, {row}) out of bounds [0..{GRID_COLS - 1}] x [0..{GRID_ROWS - 1}]"
            )
        p_tile = snapshot.player.get("tile")
        if p_tile and len(p_tile) == 2 and (col, row) == (int(p_tile[0]), int(p_tile[1])):
            raise CortexValidationError(f"`goto_tile` ({col}, {row}) is already the player's current tile")
        if snapshot.room_tiles and row < len(snapshot.room_tiles) and col < len(snapshot.room_tiles[row]):
            t_cls = int(snapshot.room_tiles[row][col])
            floating = bool(snapshot.player.get("floating", False))
            if t_cls in _IMPASSABLE_TILES or (t_cls == 4 and not floating):
                raise CortexValidationError(
                    f"`goto_tile` ({col}, {row}) is impassable (tile class {t_cls}); pick an open `.` floor tile"
                )
        tx, ty = tile_to_px(col, row)
        return CortexDecision(
            Intent.goto_point(tx, ty, label=f"tile:{col},{row}", target_kind="point", reason=reason or f"tile {col},{row}"),
            notes=notes,
        )

    if action == "goto_xy":
        raw_x = obj.get("x", None)
        raw_y = obj.get("y", None)
        if isinstance(raw_x, bool) or isinstance(raw_y, bool) or not isinstance(raw_x, (int, float)) or not isinstance(raw_y, (int, float)):
            raise CortexValidationError(f"`goto_xy` requires numeric `x` and `y`, got x={raw_x!r}, y={raw_y!r}")
        tx, ty = float(raw_x), float(raw_y)
        if not (0.0 <= tx <= ROOM_W and 0.0 <= ty <= ROOM_H):
            raise CortexValidationError(f"`goto_xy` ({tx}, {ty}) out of bounds [0..{ROOM_W}] x [0..{ROOM_H}]")
        return CortexDecision(
            Intent.goto_point(
                tx, ty, label=f"xy:{int(round(tx))},{int(round(ty))}", target_kind="point", reason=reason or "waypoint"
            ),
            notes=notes,
        )

    if action == "bomb_wall":
        d_name = str(obj.get("dir", "")).strip().lower()
        if d_name not in DOOR_DIRS:
            raise CortexValidationError(f"`bomb_wall` requires `dir` in {list(DOOR_DIRS)}, got {d_name!r}")
        hearts_vis = bool(snapshot.player.get("hearts_visible", True))
        pushes = int(snapshot.player.get("pushes", 0) or 0)
        if hearts_vis and pushes <= 0:
            raise CortexValidationError("`bomb_wall` requires player.pushes >= 1 (have 0 pushes)")
        cracks = _cracked_walls(snapshot)
        if d_name not in cracks:
            raise CortexValidationError(
                f"no cracked secret wall on {d_name!r} in room {list(snapshot.current_room)}; cracked walls: {cracks}"
            )
        return CortexDecision(Intent.bomb_secret_wall(d_name, reason=reason or f"bomb secret {d_name}"), notes=notes)

    if action == "bomb_tile":
        raw_col = obj.get("col", None)
        raw_row = obj.get("row", None)
        if isinstance(raw_col, bool) or isinstance(raw_row, bool) or not isinstance(raw_col, (int, float)) or not isinstance(raw_row, (int, float)):
            raise CortexValidationError(f"`bomb_tile` requires integer `col` and `row`, got col={raw_col!r}, row={raw_row!r}")
        hearts_vis = bool(snapshot.player.get("hearts_visible", True))
        pushes = int(snapshot.player.get("pushes", 0) or 0)
        if hearts_vis and pushes <= 0:
            raise CortexValidationError("`bomb_tile` requires player.pushes >= 1 (have 0 pushes)")
        col, row = int(raw_col), int(raw_row)
        if not (1 <= col <= GRID_COLS - 2 and 1 <= row <= GRID_ROWS - 2):
            raise CortexValidationError(
                f"`bomb_tile` ({col}, {row}) must be an interior tile [1..{GRID_COLS - 2}] x [1..{GRID_ROWS - 2}]"
            )
        t_kind = "point"
        if snapshot.room_tiles and row < len(snapshot.room_tiles) and col < len(snapshot.room_tiles[row]):
            t_cls = int(snapshot.room_tiles[row][col])
            if t_cls in (1, 3, 4):  # wall, indestructible block, pit
                raise CortexValidationError(
                    f"`bomb_tile` ({col}, {row}) is indestructible/pit (tile class {t_cls}); pick rock/prop/cactus or floor"
                )
            if t_cls == 2:
                t_kind = "rock"
            elif t_cls == 7:
                t_kind = "prop"
            elif t_cls == 8:
                t_kind = "cactus"
        tx, ty = tile_to_px(col, row)
        return CortexDecision(
            Intent.bomb_point(
                tx, ty, label=f"bomb_tile:{col},{row}", target_kind=t_kind, reason=reason or f"bomb {col},{row}"
            ),
            notes=notes,
        )

    raise CortexValidationError(
        f"unknown `action` {action!r}; must be one of ['combat', 'exit_door', 'pickup', 'goto_tile', 'goto_xy', 'bomb_wall', 'bomb_tile']"
    )


@dataclass
class OllamaCortexStats:
    """Cumulative runtime & quality telemetry for an `OllamaCortex` instance."""

    calls: int = 0
    retries: int = 0
    schema_errors: int = 0
    http_errors: int = 0
    fallbacks: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latencies_ms: list[float] = field(default_factory=list)
    last_http_error: str = ""

    def summary(self) -> dict[str, Any]:
        if self.latencies_ms:
            arr = np.asarray(self.latencies_ms, dtype=np.float64)
            p50 = float(np.percentile(arr, 50))
            p95 = float(np.percentile(arr, 95))
            mean = float(arr.mean())
            total_s = float(arr.sum() / 1000.0)
        else:
            p50 = p95 = mean = total_s = 0.0
        out: dict[str, Any] = {
            "calls": self.calls,
            "retries": self.retries,
            "schema_errors": self.schema_errors,
            "http_errors": self.http_errors,
            "fallbacks": self.fallbacks,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "latency_ms_mean": round(mean, 1),
            "latency_ms_p50": round(p50, 1),
            "latency_ms_p95": round(p95, 1),
            "total_llm_s": round(total_s, 2),
        }
        if self.last_http_error:
            out["last_http_error"] = self.last_http_error
        return out


def _minimal_safe_fallback(snapshot: HippocampusSnapshot, error: str) -> CortexDecision:
    """Minimal safe fallback when the LLM fails after retries (intentionally NOT BFS so scores stay honest)."""
    if snapshot.current_enemies_total > 0:
        return CortexDecision(Intent.combat(label="fallback_combat", reason=f"fallback: {error[:60]}"))
    passable = _passable_doors(snapshot)
    if passable:
        return CortexDecision(Intent.exit_door(passable[0], reason=f"fallback: {error[:60]}"))
    return CortexDecision(Intent.combat(label="fallback_hold", reason=f"fallback: {error[:60]}"))


class OllamaCortex:
    """Cortex v2 — Local LLM strategic planner backed by Ollama `/api/chat` with structured JSON output."""

    def __init__(
        self,
        config: OllamaConfig | None = None,
        *,
        client: ChatTransport | None = None,
    ):
        self.config = config or OllamaConfig()
        self.client: ChatTransport = client or OllamaClient(self.config.resolved_base_url())
        self.stats = OllamaCortexStats()
        self.trace: list[dict[str, Any]] = []
        self.last_call_meta: dict[str, Any] = {}
        self._chat_history: deque[tuple[str, str]] = deque(maxlen=max(0, int(self.config.history_turns)))

    def reset(self) -> None:
        self._chat_history.clear()
        self.last_call_meta = {}

    def plan(self, snapshot: HippocampusSnapshot, trigger: WakeTrigger) -> CortexDecision:
        system_prompt = self.config.system_prompt or DEFAULT_SYSTEM_PROMPT
        schema = build_response_schema(
            include_notes=self.config.include_notes,
            enable_bomb=self.config.enable_bomb,
        )
        user_prompt = build_user_prompt(
            snapshot,
            trigger,
            include_room_map=self.config.include_room_map,
            room_map_mode=self.config.room_map_mode,
            include_floor_map=self.config.include_floor_map,
            include_notes=self.config.include_notes,
        )
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        if self.config.history_turns > 0:
            for prev_u, prev_a in self._chat_history:
                messages.append({"role": "user", "content": prev_u})
                messages.append({"role": "assistant", "content": prev_a})
        messages.append({"role": "user", "content": user_prompt})
        use_stall_think = (
            self.config.think_on_stall
            and trigger == WakeTrigger.STALLED
            and len(snapshot.stalled_in_room) <= max(1, int(self.config.max_think_stalls_per_room))
        )
        base_think = True if use_stall_think else self.config.think

        last_err = ""
        last_raw = ""
        last_lat_ms = 0.0
        attempts = 1 + max(0, int(self.config.max_retries))

        for attempt in range(attempts):
            if attempt > 0:
                self.stats.retries += 1
            self.stats.calls += 1
            # On retries, fall back to fast non-thinking mode so validation/overflow retries never stall.
            call_think = False if (attempt > 0 and base_think is True) else base_think
            call_predict = (
                max(int(self.config.num_predict), int(self.config.think_num_predict))
                if call_think is True
                else self.config.num_predict
            )
            options: dict[str, Any] = {
                "temperature": self.config.temperature,
                "num_ctx": self.config.num_ctx,
                "num_predict": call_predict,
            }
            try:
                res = self.client.chat(
                    model=self.config.model,
                    messages=messages,
                    format_schema=schema,
                    options=options,
                    think=call_think,
                    keep_alive=self.config.keep_alive,
                    timeout_s=self.config.timeout_s,
                )
            except OllamaError as exc:
                self.stats.http_errors += 1
                self.stats.last_http_error = str(exc)[:240]
                last_err = str(exc)
                if self.config.raise_on_error:
                    raise
                break

            self.stats.prompt_tokens += res.prompt_tokens
            self.stats.completion_tokens += res.completion_tokens
            self.stats.latencies_ms.append(res.latency_ms)
            last_raw = res.content
            last_lat_ms = res.latency_ms

            try:
                decision = parse_cortex_response(res.content, snapshot)
                if not self.config.include_notes:
                    decision = CortexDecision(decision.intent, notes=None)
                self.last_call_meta = {
                    "model": self.config.model,
                    "attempt": attempt,
                    "latency_ms": round(res.latency_ms, 1),
                    "prompt_tokens": res.prompt_tokens,
                    "completion_tokens": res.completion_tokens,
                    "think": bool(call_think),
                    "fallback": False,
                    "error": None,
                    "raw": res.content[:1200],
                }
                if res.thinking:
                    self.last_call_meta["thinking"] = res.thinking[:1600]
                if self.config.history_turns > 0:
                    # Store compact summary + accepted assistant JSON to keep rolling multi-turn context bounded.
                    compact_u = (
                        f"TRIGGER:{trigger.value} room={list(snapshot.current_room)} "
                        f"enemies={snapshot.current_enemies_total} hp={snapshot.player.get('health')}/{snapshot.player.get('max_health')} "
                        f"credits={snapshot.player.get('credits')} approvals={snapshot.player.get('approvals')}"
                    )
                    self._chat_history.append((compact_u, res.content))
                if self.config.record_trace:
                    self.trace.append({
                        "step": snapshot.decision_idx,
                        "room": list(snapshot.current_room),
                        "trigger": trigger.value,
                        "attempt": attempt,
                        "latency_ms": round(res.latency_ms, 1),
                        "raw": res.content,
                        "thinking": res.thinking,
                        "intent": decision.intent.to_dict(),
                        "notes": decision.notes,
                        "error": None,
                    })
                return decision
            except CortexValidationError as exc:
                self.stats.schema_errors += 1
                last_err = str(exc)
                if attempt + 1 < attempts:
                    if res.content.strip():
                        messages.append({"role": "assistant", "content": res.content})
                        messages.append({
                            "role": "user",
                            "content": (
                                f"Invalid decision: {last_err}. "
                                "Reply ONLY with a corrected JSON object matching the schema and current valid state."
                            ),
                        })
                    else:
                        messages.append({
                            "role": "user",
                            "content": (
                                "Your previous reply was empty (thinking budget exceeded). "
                                "Reply immediately with ONLY a valid JSON action object."
                            ),
                        })
                elif self.config.raise_on_error:
                    raise

        self.stats.fallbacks += 1
        decision = _minimal_safe_fallback(snapshot, last_err or "unknown error")
        self.last_call_meta = {
            "model": self.config.model,
            "attempt": attempts,
            "latency_ms": round(last_lat_ms, 1),
            "fallback": True,
            "error": last_err or "unknown error",
        }
        if last_raw:
            self.last_call_meta["raw"] = last_raw[:1200]
        if self.config.record_trace:
            self.trace.append({
                "step": snapshot.decision_idx,
                "room": list(snapshot.current_room),
                "trigger": trigger.value,
                "attempt": attempts,
                "latency_ms": round(last_lat_ms, 1),
                "raw": last_raw,
                "intent": decision.intent.to_dict(),
                "notes": decision.notes,
                "error": last_err,
                "fallback": True,
            })
        return decision


# =============================================================================
# Declarative Cortex Model Registry & Local `.gguf` Resolver
# =============================================================================

_CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
DEFAULT_CORTEX_REGISTRY = _CONFIG_DIR / "cortex_models.yaml"

_OLLAMA_CFG_KEYS = frozenset({
    "base_url",
    "temperature",
    "num_ctx",
    "num_predict",
    "think",
    "think_on_stall",
    "max_think_stalls_per_room",
    "think_num_predict",
    "timeout_s",
    "max_retries",
    "include_room_map",
    "room_map_mode",
    "include_floor_map",
    "include_notes",
    "history_turns",
    "keep_alive",
    "system_prompt",
    "raise_on_error",
    "record_trace",
})


def gguf_model_tag(gguf_path: str | Path) -> str:
    """Deterministic Ollama tag for a local `.gguf` file based on sanitized filename + path/size digest."""
    path = Path(gguf_path).expanduser().resolve()
    slug = re.sub(r"[^a-z0-9._-]+", "-", path.stem.lower()).strip("-._")[:40] or "model"
    size = path.stat().st_size if path.is_file() else 0
    digest = hashlib.sha256(f"{path}:{size}".encode("utf-8")).hexdigest()[:8]
    return f"bota-gguf-{slug}-{digest}"


def load_cortex_registry(path: str | Path | None = None) -> dict[str, Any]:
    """Load the declarative Cortex model allow-list (`configs/cortex_models.yaml`)."""
    reg_path = Path(path) if path is not None else DEFAULT_CORTEX_REGISTRY
    if not reg_path.exists():
        return {"defaults": {}, "models": {}}
    raw = yaml.safe_load(reg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"cortex model registry must be a YAML mapping, got {type(raw).__name__}")
    return {
        "defaults": dict(raw.get("defaults") or {}),
        "models": {str(k): dict(v or {}) for k, v in (raw.get("models") or {}).items()},
        "path": str(reg_path),
    }


def _match_preset_for_gguf(filename: str, models: Mapping[str, Mapping[str, Any]]) -> tuple[str | None, Mapping[str, Any]]:
    fname = filename.lower()
    for preset_name, meta in models.items():
        patterns = meta.get("gguf_filename_patterns") or []
        if any(fnmatch.fnmatch(fname, str(pat).lower()) for pat in patterns):
            return preset_name, meta
    return None, {}


def _match_preset_for_tag(tag: str, models: Mapping[str, Mapping[str, Any]]) -> tuple[str | None, Mapping[str, Any]]:
    tl = tag.lower()
    for preset_name, meta in models.items():
        om = str(meta.get("ollama_model") or "").lower()
        if om and (tl == om or tl == f"{om}:latest"):
            return preset_name, meta
        patterns = meta.get("ollama_tag_patterns") or []
        if any(fnmatch.fnmatch(tl, str(pat).lower()) for pat in patterns):
            return preset_name, meta
    return None, {}


@dataclass(frozen=True)
class ResolvedCortexModel:
    """Result of resolving a preset name, local `.gguf` file, or Ollama tag through `cortex_models.yaml`."""

    config: OllamaConfig
    cerebellum_device: str = "cpu"
    preset: str | None = None
    source_gguf: str | None = None


def resolve_cortex_model(
    model_spec: str,
    *,
    registry_path: str | Path | None = None,
    client: OllamaClient | None = None,
    strict_allowlist: bool = False,
    overrides: Mapping[str, Any] | None = None,
    register_gguf: bool = True,
) -> ResolvedCortexModel:
    """Resolve a Cortex model spec without baking model identity into `OllamaCortex`.

    Accepts:
      1. A preset key in `configs/cortex_models.yaml` (e.g. `qwen-27b`, `gemma4-26b-a4b`)
      2. A local downloaded `.gguf` file path (auto-imported into Ollama when `register_gguf=True`)
      3. An Ollama model tag (e.g. `gemma4:26b`, `qwen3.8:27b-q4_K_M`)
    """
    spec = str(model_spec).strip()
    if not spec:
        raise ValueError("model_spec must be a non-empty preset name, .gguf path, or Ollama tag")

    reg = load_cortex_registry(registry_path)
    defaults: dict[str, Any] = dict(reg["defaults"])
    models: dict[str, dict[str, Any]] = dict(reg["models"])

    preset_name: str | None = None
    preset_meta: Mapping[str, Any] = {}
    gguf_file: Path | None = None
    ollama_tag: str | None = None

    spec_path = Path(spec).expanduser()
    looks_like_gguf = spec.lower().endswith(".gguf") or (spec_path.is_file() and spec_path.suffix.lower() == ".gguf")

    if spec in models:
        preset_name = spec
        preset_meta = models[spec]
        if preset_meta.get("gguf_path"):
            gguf_file = Path(str(preset_meta["gguf_path"])).expanduser().resolve()
        else:
            ollama_tag = str(preset_meta.get("ollama_model") or "").strip()
            if not ollama_tag:
                raise ValueError(f"preset {spec!r} defines neither `ollama_model` nor `gguf_path`")
    elif looks_like_gguf:
        gguf_file = spec_path.resolve()
        if not gguf_file.is_file():
            raise FileNotFoundError(f"GGUF model file not found: {gguf_file}")
        preset_name, preset_meta = _match_preset_for_gguf(gguf_file.name, models)
        if strict_allowlist and preset_name is None:
            allowed_pats = [
                p for m in models.values() for p in (m.get("gguf_filename_patterns") or [])
            ]
            raise ValueError(
                f"GGUF file {gguf_file.name!r} is not in the Cortex allow-list ({reg.get('path')}); "
                f"allowed filename patterns: {allowed_pats}"
            )
    else:
        ollama_tag = spec
        preset_name, preset_meta = _match_preset_for_tag(spec, models)
        if strict_allowlist and preset_name is None:
            allowed_presets = sorted(models.keys())
            raise ValueError(
                f"Ollama model {spec!r} is not in the Cortex allow-list ({reg.get('path')}); "
                f"allowed presets: {allowed_presets}"
            )

    # Merge config: defaults -> preset_meta -> explicit overrides
    merged: dict[str, Any] = {}
    for src in (defaults, preset_meta, overrides or {}):
        for k, v in src.items():
            if k in _OLLAMA_CFG_KEYS and v is not None:
                merged[k] = v
            elif k == "think" and k in src:
                # Preserve explicit `think: None` override cleanly
                merged[k] = v

    cerebellum_device = str(
        (overrides or {}).get("cerebellum_device")
        or preset_meta.get("cerebellum_device")
        or defaults.get("cerebellum_device")
        or "cpu"
    )

    if gguf_file is not None:
        if register_gguf:
            active_client = client or OllamaClient(merged.get("base_url"))
            ollama_tag = active_client.ensure_gguf_model(gguf_file)
        else:
            ollama_tag = gguf_model_tag(gguf_file)

    assert ollama_tag is not None
    cfg = OllamaConfig(
        model=ollama_tag,
        preset=preset_name,
        source_gguf=str(gguf_file) if gguf_file is not None else None,
        **merged,
    )
    return ResolvedCortexModel(
        config=cfg,
        cerebellum_device=cerebellum_device,
        preset=preset_name,
        source_gguf=str(gguf_file) if gguf_file is not None else None,
    )
