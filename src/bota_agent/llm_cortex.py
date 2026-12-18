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
from .intent import GRID_COLS, GRID_ROWS, Intent, ROOM_H, ROOM_W

# Grounded JSON schema passed to Ollama's `format` parameter for structured output decoding.
CORTEX_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {
            "type": "string",
            "enum": ["combat", "exit_door", "pickup", "goto_tile", "goto_xy"],
        },
        "dir": {
            "type": "string",
            "enum": ["up", "right", "down", "left"],
        },
        "index": {
            "type": "integer",
            "minimum": 0,
        },
        "col": {
            "type": "integer",
            "minimum": 0,
            "maximum": GRID_COLS - 1,
        },
        "row": {
            "type": "integer",
            "minimum": 0,
            "maximum": GRID_ROWS - 1,
        },
        "x": {
            "type": "number",
            "minimum": 0.0,
            "maximum": ROOM_W,
        },
        "y": {
            "type": "number",
            "minimum": 0.0,
            "maximum": ROOM_H,
        },
        "reason": {
            "type": "string",
        },
        "notes": {
            "type": "string",
            "description": (
                "Strategy-only scratchpad (<= 512 chars): build plan and tactical rules only "
                "(e.g., 'going for fire-rate build, skip shop unless damage up'). Never restate "
                "room coords, visited/cleared flags, HP, credits, items, or history facts."
            ),
        },
    },
    "required": ["action", "reason"],
}

DEFAULT_SYSTEM_PROMPT = (
    "You are Cortex, the strategic planner for an autonomous player in a top-down roguelike dungeon.\n"
    "A fast motor policy (Cerebellum) handles dodging, aiming, and walking to your chosen target.\n"
    "Your job is room-level and floor-level strategy using ONLY the provided fair state and ASCII maps.\n\n"
    "Goal: Explore Floor 1 efficiently (visit the Treasure Room for a free item when reachable), defeat the "
    "Floor Boss, and enter the Trapdoor to descend.\n\n"
    "Respond ONLY with a single JSON object matching the schema:\n"
    '- {"action": "combat", "reason": "..."} -> Fight enemies/boss in the current room.\n'
    '- {"action": "exit_door", "dir": "up|right|down|left", "reason": "..."} -> Walk through a present, passable door.\n'
    '- {"action": "pickup", "index": 0, "reason": "..."} -> Collect/enter pickup/pedestal/trapdoor at `room.pickups[index]`.\n'
    '- {"action": "goto_tile", "col": 0..14, "row": 0..8, "reason": "..."} -> Move to a specific walkable room tile (useful for routing around rocks/pits when stalled).\n'
    '- {"action": "goto_xy", "x": 0..960, "y": 0..576, "reason": "..."} -> Move to an exact room pixel coordinate.\n'
    '- Optional "notes": STRATEGY-ONLY scratchpad (<= 512 chars, persisted across calls; omit to keep unchanged). '
    'Record ONLY high-level build direction or tactical intent (e.g., "going for fire-rate build, skip shop unless '
    'damage item; kite boss at range"). NEVER write factual state (room coords, visited/cleared rooms, HP, credits, '
    'inventory, or past outcomes) here — `floor`, `room`, `player`, and `recent_history` already hold all facts '
    'authoritatively.\n\n'
    "Rules:\n"
    "1. If enemies_total > 0, choose `combat` unless you urgently need a free floor heart at critical HP.\n"
    "2. Never choose a door that is absent or closed (except locked doors when player.approvals > 0).\n"
    "3. Use item names, taglines, and descriptions on pedestals and in `player.items` to evaluate builds and "
    "avoid wasting credits on weak/joke shop items.\n"
    "4. If `trigger` is `stalled`, do NOT repeat the exact same blocked target: either route via an open "
    "`goto_tile` waypoint around obstacles on the room ASCII map, or pick a different valid target/door.\n"
    "5. Keep `reason` concise (<= 12 words)."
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
    timeout_s: float = 30.0
    max_retries: int = 1
    include_room_map: bool = True
    include_floor_map: bool = True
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
            "timeout_s": self.timeout_s,
            "max_retries": self.max_retries,
            "include_room_map": self.include_room_map,
            "include_floor_map": self.include_floor_map,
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


def build_user_prompt(
    snapshot: HippocampusSnapshot,
    trigger: WakeTrigger,
    *,
    include_room_map: bool = True,
    include_floor_map: bool = True,
) -> str:
    """Format a `HippocampusSnapshot` + `WakeTrigger` into a compact prompt with unescaped 2D ASCII maps."""
    # Keep multi-line ASCII maps outside JSON so the LLM reads true 2D grids instead of `\n`-escaped strings.
    state = snapshot.to_json_dict(include_room_map=False, include_floor_map=False)

    # Index room pickups explicitly so `{"action": "pickup", "index": i}` is unambiguous.
    indexed_pickups = []
    for idx, pk in enumerate(state["room"]["pickups"]):
        entry = {"index": idx}
        entry.update(pk)
        indexed_pickups.append(entry)
    state["room"]["pickups"] = indexed_pickups

    parts: list[str] = [f"TRIGGER: {trigger.value}"]
    if include_floor_map and snapshot.floor_ascii:
        parts.append(f"FLOOR_MAP ({FLOOR_ASCII_LEGEND}):\n{snapshot.floor_ascii}")
    if include_room_map and snapshot.room_ascii:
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

    raise CortexValidationError(
        f"unknown `action` {action!r}; must be one of ['combat', 'exit_door', 'pickup', 'goto_tile', 'goto_xy']"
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

    def summary(self) -> dict[str, Any]:
        if self.latencies_ms:
            arr = np.asarray(self.latencies_ms, dtype=np.float64)
            p50 = float(np.percentile(arr, 50))
            p95 = float(np.percentile(arr, 95))
            mean = float(arr.mean())
            total_s = float(arr.sum() / 1000.0)
        else:
            p50 = p95 = mean = total_s = 0.0
        return {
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

    def reset(self) -> None:
        # Per-episode memory lives in `Hippocampus` (passed in every snapshot), so `OllamaCortex` stays clean.
        pass

    def plan(self, snapshot: HippocampusSnapshot, trigger: WakeTrigger) -> CortexDecision:
        system_prompt = self.config.system_prompt or DEFAULT_SYSTEM_PROMPT
        user_prompt = build_user_prompt(
            snapshot,
            trigger,
            include_room_map=self.config.include_room_map,
            include_floor_map=self.config.include_floor_map,
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        options: dict[str, Any] = {
            "temperature": self.config.temperature,
            "num_ctx": self.config.num_ctx,
            "num_predict": self.config.num_predict,
        }

        last_err = ""
        last_raw = ""
        last_lat_ms = 0.0
        attempts = 1 + max(0, int(self.config.max_retries))

        for attempt in range(attempts):
            if attempt > 0:
                self.stats.retries += 1
            self.stats.calls += 1
            try:
                res = self.client.chat(
                    model=self.config.model,
                    messages=messages,
                    format_schema=CORTEX_RESPONSE_SCHEMA,
                    options=options,
                    think=self.config.think,
                    keep_alive=self.config.keep_alive,
                    timeout_s=self.config.timeout_s,
                )
            except OllamaError as exc:
                self.stats.http_errors += 1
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
                    messages.append({"role": "assistant", "content": res.content})
                    messages.append({
                        "role": "user",
                        "content": (
                            f"Invalid decision: {last_err}. "
                            "Reply ONLY with a corrected JSON object matching the schema and current valid state."
                        ),
                    })
                elif self.config.raise_on_error:
                    raise

        self.stats.fallbacks += 1
        decision = _minimal_safe_fallback(snapshot, last_err or "unknown error")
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
    "timeout_s",
    "max_retries",
    "include_room_map",
    "include_floor_map",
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
