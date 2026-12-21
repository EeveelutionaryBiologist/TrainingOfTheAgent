"""Tests for fair ASCII room/floor maps (`hippocampus.py`) and Ollama LLM backend (`llm_cortex.py`)."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Mapping, Sequence

import numpy as np
import pytest
import torch

from bota_agent import make_policy
from bota_agent.cortex import TwoLayerPolicy
from bota_agent.hippocampus import (
    Hippocampus,
    HippocampusSnapshot,
    RoomMemory,
    WakeTrigger,
    load_item_catalog,
    px_to_tile,
    render_floor_ascii,
    render_room_ascii,
    tile_to_px,
)
from bota_agent.intent import DOOR_TARGET_XY, INTENT_DIM, IntentMode
from bota_agent.llm_cortex import (
    CORTEX_RESPONSE_SCHEMA,
    DEFAULT_SYSTEM_PROMPT,
    CortexValidationError,
    OllamaChatResult,
    OllamaClient,
    OllamaConfig,
    OllamaCortex,
    OllamaError,
    build_user_prompt,
    gguf_model_tag,
    load_cortex_registry,
    parse_cortex_response,
    resolve_cortex_model,
)
from bota_agent.model import ControlNet, ModelConfig, load_obs_vocab
from bota_harness import BotaEnv, FullRun, Player, ScenarioTask, TestRoom


class _FakeTransport:
    def __init__(self, responses: Sequence[str | Exception]):
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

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
        self.calls.append({
            "model": model,
            "messages": [dict(m) for m in messages],
            "format_schema": format_schema,
            "options": options,
            "think": think,
            "keep_alive": keep_alive,
            "timeout_s": timeout_s,
        })
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return OllamaChatResult(
            content=nxt,
            prompt_tokens=320,
            completion_tokens=28,
            latency_ms=42.5,
        )


def test_ascii_room_and_floor_maps_from_live_obs():
    """Hippocampus builds fair 9x15 ASCII room maps and explored floor ASCII minimaps from obs_v5."""
    env = BotaEnv(
        ScenarioTask(FullRun(seed="ASCII-TEST-0", depth=1, player=Player(god=True), end_on=("floor_exit",))),
        frame_skip=4,
    )
    hip = Hippocampus(load_obs_vocab("v5"))
    try:
        obs, _ = env.reset()
        trig = hip.observe(obs)
        assert trig == WakeTrigger.EPISODE_START
        snap = hip.snapshot()

        # Room ASCII has 2 ruler lines + 9 tile rows = 11 lines, each tile row starts with "r: " + 15 chars
        lines = snap.room_ascii.splitlines()
        assert len(lines) == 11
        for r in range(9):
            assert lines[r + 2].startswith(f"{r}: ")
            assert len(lines[r + 2]) == 18  # "r: " (3) + 15 cols
        assert "@" in snap.room_ascii
        assert "D" in snap.room_ascii  # Starting room has open doors

        # Floor ASCII has origin header and current room `[@]`
        assert "origin=" in snap.floor_ascii
        assert "[@]" in snap.floor_ascii

        # JSON dict includes/omits maps cleanly per flags
        d_full = snap.to_json_dict(include_room_map=True, include_floor_map=True)
        assert d_full["room"]["ascii_map"] == snap.room_ascii
        assert d_full["floor"]["ascii_map"] == snap.floor_ascii
        assert "tile" in d_full["player"]

        d_min = snap.to_json_dict(include_room_map=False, include_floor_map=False)
        assert "ascii_map" not in d_min["room"]
        assert "ascii_map" not in d_min["floor"]

        # Prompt puts unescaped 2D ASCII grids outside STATE_JSON
        prompt = build_user_prompt(snap, trig, include_room_map=True, include_floor_map=True)
        assert "TRIGGER: episode_start" in prompt
        assert "FLOOR_MAP" in prompt and "ROOM_MAP" in prompt and "STATE_JSON:" in prompt
    finally:
        env.close()


def test_render_room_ascii_overlays_and_tile_conversions():
    """Verify obstacle symbols, door states, pickup/enemy/player priority, and px<->tile roundtrips."""
    tiles = np.zeros((9, 15), dtype=np.uint8)
    tiles[0, :] = 1
    tiles[8, :] = 1
    tiles[:, 0] = 1
    tiles[:, 14] = 1
    tiles[2, 5] = 2  # rock R
    tiles[3, 5] = 3  # block B
    tiles[4, 5] = 4  # pit ~
    tiles[5, 5] = 5  # spikes ^
    tiles[6, 5] = 7  # prop p
    tiles[7, 5] = 8  # cactus C

    doors = {
        "up": {"present": True, "locked": False, "closed": False},
        "right": {"present": True, "locked": True, "closed": True},
        "down": {"present": True, "locked": False, "closed": True},
        "left": {"present": False, "locked": False, "closed": False},
    }
    pickups = [
        {"type": "trapdoor", "x": 11.5 * 64, "y": 2.5 * 64},
        {"type": "pedestal", "item_kind": "passive", "x": 11.5 * 64, "y": 4.5 * 64},
        {"type": "pickup_heart", "x": 11.5 * 64, "y": 6.5 * 64},
    ]
    enemies = np.zeros((2, 20), dtype=np.float32)
    enemies[0, 1], enemies[0, 2] = 9.5 * 64, 4.5 * 64
    enemy_mask = np.array([1, 0], dtype=np.uint8)

    ascii_map = render_room_ascii(
        tiles,
        player_xy=(2.5 * 64, 4.5 * 64),
        doors=doors,
        pickups=pickups,
        enemies=enemies,
        enemy_mask=enemy_mask,
    )
    rows = [line[3:] for line in ascii_map.splitlines()[2:]]
    assert rows[0][7] == "D"
    assert rows[4][14] == "L"
    assert rows[8][7] == "X"
    assert rows[2][5] == "R" and rows[3][5] == "B" and rows[4][5] == "~"
    assert rows[5][5] == "^" and rows[6][5] == "p" and rows[7][5] == "C"
    assert rows[2][11] == "T" and rows[4][11] == "*" and rows[6][11] == "$"
    assert rows[4][9] == "E" and rows[4][2] == "@"

    # Floor ASCII check
    r0 = RoomMemory(coord=(0, 0), state="current", cleared=True, links={"up": False, "right": True, "down": True, "left": False})
    r1 = RoomMemory(coord=(1, 0), state="seen", icon="treasure", links={"up": False, "right": False, "down": False, "left": True})
    r2 = RoomMemory(coord=(0, 1), state="seen", icon="boss", links={"up": True, "right": False, "down": False, "left": False})
    f_ascii = render_floor_ascii({(0, 0): r0, (1, 0): r1, (0, 1): r2}, (0, 0))
    assert "[@]-[T]" in f_ascii and "[B]" in f_ascii and "|" in f_ascii

    # Tile <-> Pixel conversion
    for c, r in ((0, 0), (7, 4), (14, 8)):
        px, py = tile_to_px(c, r)
        assert px_to_tile(px, py) == (c, r)


def _make_sample_snapshot(*, approvals: int = 0) -> Any:
    vocab = load_obs_vocab("v5")
    sprites = vocab["sprites"]
    heart_id = sprites.index("pickup_heart") + 1
    trapdoor_id = sprites.index("trapdoor") + 1
    pedestal_id = sprites.index("pedestal") + 1

    hip = Hippocampus(vocab)
    env = BotaEnv(
        ScenarioTask(TestRoom(enemies=(), layout="pillars", end_on=())),
        frame_skip=4,
    )
    try:
        obs, _ = env.reset(seed=0)
        obs = {k: v.copy() for k, v in obs.items()}
        obs["player"][14] = float(approvals)
        # Put an open right door and a locked up door
        obs["doors"][0] = np.array([1, 3, 1, 1, 0], dtype=np.uint8)  # up: locked treasure
        obs["doors"][1] = np.array([1, 1, 0, 0, 0], dtype=np.uint8)  # right: open normal
        obs["doors"][2] = np.array([1, 1, 0, 1, 0], dtype=np.uint8)  # down: combat-closed
        obs["doors"][3] = np.array([0, 0, 0, 0, 0], dtype=np.uint8)  # left: absent
        # Put a pickup (heart), trapdoor, and passive pedestal
        obs["pickup_mask"][0] = 1
        obs["pickups"][0, :9] = np.array([heart_id, 320.0, 224.0, 0, 0, 0, 12, 1, 0], dtype=np.float32)
        obs["pickup_mask"][1] = 1
        obs["pickups"][1, :9] = np.array([trapdoor_id, 640.0, 288.0, 0, 0, 0, 20, 1, 0], dtype=np.float32)
        obs["pickup_mask"][2] = 1
        obs["pickups"][2, :11] = np.array([pedestal_id, 480.0, 288.0, 0, 0, 0, 18, 1, 0, 1, 1], dtype=np.float32)
        hip.observe(obs)
        return hip.snapshot()
    finally:
        env.close()


def test_parse_cortex_response_valid_and_invalid():
    snap = _make_sample_snapshot(approvals=0)

    # 1. combat + empty/whitespace notes treated as no-op (do not wipe existing strategy notes)
    d = parse_cortex_response('{"action":"combat","reason":"clear enemies","notes":"keep range"}', snap)
    assert d.intent.mode == IntentMode.COMBAT and d.notes == "keep range"
    d_empty = parse_cortex_response('{"action":"combat","reason":"clear","notes":"   "}', snap)
    assert d_empty.notes is None

    # 2. exit_door (open right door)
    d = parse_cortex_response('```json\n{"action":"exit_door","dir":"right","reason":"explore"}\n```', snap)
    assert d.intent.mode == IntentMode.GOTO_POINT
    assert (d.intent.target_x, d.intent.target_y) == DOOR_TARGET_XY["right"]
    assert d.intent.door_dir == "right" and d.notes is None

    # 3. <think> prefix stripping + pickup indices (heart, trapdoor, pedestal)
    d = parse_cortex_response('<think>check pickups</think>{"action":"pickup","index":1,"reason":"descend"}', snap)
    assert d.intent.target_kind == "trapdoor" and d.intent.target_x == pytest.approx(640.0)
    d_ped = parse_cortex_response('{"action":"pickup","index":2,"reason":"grab item"}', snap)
    assert d_ped.intent.target_kind == "pedestal" and d_ped.intent.label.startswith("pedestal:")

    # 4. goto_tile (ASCII waypoint around rock formations!)
    d = parse_cortex_response('{"action":"goto_tile","col":4,"row":2,"reason":"detour around rocks"}', snap)
    assert d.intent.target_kind == "point"
    assert (d.intent.target_x, d.intent.target_y) == tile_to_px(4, 2)

    # 5. goto_xy
    d = parse_cortex_response('{"action":"goto_xy","x":500,"y":250,"reason":"center"}', snap)
    assert d.intent.target_x == 500.0 and d.intent.target_y == 250.0

    # 6. Locked door fails with 0 approvals, succeeds with 1 approval
    with pytest.raises(CortexValidationError):
        parse_cortex_response('{"action":"exit_door","dir":"up","reason":"locked"}', snap)
    snap_key = _make_sample_snapshot(approvals=1)
    d_key = parse_cortex_response('{"action":"exit_door","dir":"up","reason":"unlock treasure"}', snap_key)
    assert d_key.intent.door_dir == "up"

    # 7. Absent door, combat-closed door, out-of-range pickup, bad tile, unknown action
    for bad in (
        '{"action":"exit_door","dir":"left","reason":"no door"}',
        '{"action":"exit_door","dir":"down","reason":"closed"}',
        '{"action":"pickup","index":9,"reason":"bad idx"}',
        '{"action":"goto_tile","col":20,"row":2,"reason":"oob"}',
        '{"action":"teleport","reason":"invalid"}',
        'not json at all',
    ):
        with pytest.raises(CortexValidationError):
            parse_cortex_response(bad, snap)


def test_ollama_cortex_retry_fallback_and_stats():
    snap = _make_sample_snapshot(approvals=0)

    # Retry succeeds on second attempt after invalid door feedback
    tx = _FakeTransport([
        '{"action":"exit_door","dir":"left","reason":"oops"}',
        '{"action":"exit_door","dir":"right","reason":"valid open door","notes":"went right"}',
    ])
    cortex = OllamaCortex(OllamaConfig(model="qwen3:8b", max_retries=1, record_trace=True), client=tx)
    dec = cortex.plan(snap, WakeTrigger.ROOM_CLEARED)
    assert dec.intent.door_dir == "right" and dec.notes == "went right"
    assert cortex.stats.calls == 2 and cortex.stats.retries == 1
    assert cortex.stats.schema_errors == 1 and cortex.stats.fallbacks == 0
    assert len(tx.calls) == 2
    assert tx.calls[0]["format_schema"] == CORTEX_RESPONSE_SCHEMA
    assert tx.calls[0]["think"] is False
    assert "Invalid decision:" in tx.calls[1]["messages"][-1]["content"]
    assert len(cortex.trace) == 1 and cortex.trace[0]["attempt"] == 1
    summary = cortex.stats.summary()
    assert summary["prompt_tokens"] == 640 and summary["completion_tokens"] == 56

    # HTTP error falls back cleanly without crashing
    tx_err = _FakeTransport([OllamaError("connection refused")])
    cortex_err = OllamaCortex(OllamaConfig(model="qwen3:8b", record_trace=True), client=tx_err)
    dec_fb = cortex_err.plan(snap, WakeTrigger.ROOM_CLEARED)
    assert dec_fb.intent.door_dir == "right"  # minimal safe fallback picks first passable door
    assert cortex_err.stats.http_errors == 1 and cortex_err.stats.fallbacks == 1
    assert cortex_err.trace[0]["fallback"] is True


def test_ollama_http_client_against_local_mock_server():
    """Verify real HTTP transport (`POST /api/chat` and `GET /api/tags`) over loopback without live Ollama."""
    received: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/api/tags":
                body = json.dumps({"models": [{"name": "qwen3:8b"}, {"name": "qwen3:14b"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req_json = json.loads(self.rfile.read(length).decode("utf-8"))
            received.append(req_json)
            resp = {
                "message": {
                    "role": "assistant",
                    "content": json.dumps({"action": "goto_tile", "col": 7, "row": 4, "reason": "center tile"}),
                },
                "prompt_eval_count": 512,
                "eval_count": 24,
            }
            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        client = OllamaClient(base)
        assert client.is_alive() is True
        assert client.list_models() == ["qwen3:8b", "qwen3:14b"]

        snap = _make_sample_snapshot()
        cortex = OllamaCortex(OllamaConfig(model="qwen3:8b", base_url=base, think=False))
        dec = cortex.plan(snap, WakeTrigger.STALLED)
        assert dec.intent.label == "tile:7,4"
        assert received[0]["model"] == "qwen3:8b"
        assert received[0]["stream"] is False
        assert received[0]["think"] is False
        assert received[0]["format"] == CORTEX_RESPONSE_SCHEMA
        assert "ROOM_MAP" in received[0]["messages"][1]["content"]
    finally:
        server.shutdown()
        server.server_close()


def test_two_layer_policy_with_ollama_cortex_and_cli_spec(tmp_path):
    """OllamaCortex integrates cleanly into TwoLayerPolicy and `make_policy('ollama:<ckpt>:<model>:det')`."""
    torch.manual_seed(0)
    net = ControlNet(ModelConfig.from_vocab(load_obs_vocab("v5"), goal_dim=INTENT_DIM, use_goal_grid=True))
    tx = _FakeTransport(['{"action":"combat","reason":"kill bug"}'])
    policy = TwoLayerPolicy(
        net,
        lambda: OllamaCortex(OllamaConfig(model="qwen3:8b"), client=tx),
        device="cpu",
        deterministic=True,
        cortex_meta={"backend": "ollama", "model": "qwen3:8b"},
    )
    assert policy.describe()["cortex_meta"]["model"] == "qwen3:8b"

    env = BotaEnv(ScenarioTask(TestRoom(enemies=("bug",), end_on=("room_clear",))), frame_skip=4)
    try:
        obs, _ = env.reset(seed=0)
        st = policy.initial_state(1)
        st = policy.reset(st, np.array([True]), ["seed0"])
        b_obs = {k: v[None] for k, v in obs.items()}
        act, st = policy.act(b_obs, st)
        assert act.shape == (1, 4) and st.cortex_calls == 1
        assert st.intents[0].mode == IntentMode.COMBAT
    finally:
        env.close()

    # Verify CLI spec parsing with colon-tagged Ollama model name (e.g. `qwen3:8b`)
    ckpt_path = tmp_path / "dummy.pt"
    torch.save({"model_cfg": net.cfg.to_dict(), "model_state": net.state_dict()}, ckpt_path)
    p = make_policy(f"ollama:{ckpt_path}:qwen3:8b:det", seed=3)
    assert isinstance(p, TwoLayerPolicy)
    assert p.deterministic is True
    assert p.describe()["cortex_meta"]["model"] == "qwen3:8b"
    assert p.describe()["cortex_meta"]["backend"] == "ollama"


def test_item_catalog_text_in_hippocampus_and_strategy_only_notes():
    """Hippocampus exposes fair item names/taglines/descriptions for pedestals & held items, and notes are strategy-only."""
    vocab = load_obs_vocab("v5")
    catalog = load_item_catalog()
    all_ids = list(vocab["passive_items"]) + list(vocab["active_items"])
    assert len(all_ids) == 55
    for item_id in all_ids:
        assert item_id in catalog, f"missing {item_id} in item_catalog.json"
        meta = catalog[item_id]
        assert meta["name"] and meta["tagline"] and meta["desc"]

    # Pedestal (cold_brew), held passive (few_shot), and held active (compact) all carry full UI text
    snap = _make_sample_snapshot()
    ped = snap.current_pickups[2]
    assert ped["item_id"] == "cold_brew"
    assert ped["item_name"] == "Cold Brew"
    assert ped["item_tagline"] == "Speed up"
    assert "Caffeine" in ped["item_desc"]

    # Verify held passive + active items via a live env with equipped items
    env = BotaEnv(
        ScenarioTask(
            TestRoom(
                enemies=(),
                end_on=(),
                player=Player(items=("few_shot", "compact")),
            )
        ),
        frame_skip=4,
    )
    hip = Hippocampus(vocab)
    try:
        obs, _ = env.reset(seed=0)
        trig = hip.observe(obs)
        snap2 = hip.snapshot()
        assert len(snap2.player["items"]) == 1
        held = snap2.player["items"][0]
        assert held["id"] == "few_shot"
        assert held["name"] == "Few-Shot Examples"
        assert held["tagline"] == "Triple shot"
        assert held["desc"]

        act = snap2.player["active_item"]
        assert act["id"] == "compact"
        assert act["name"] == "/compact"
        assert act["tagline"] == "Heal 2 hearts"
        assert act["max_charge"] == 6

        prompt = build_user_prompt(snap2, trig)
        assert "Few-Shot Examples" in prompt and "Triple shot" in prompt
        assert "/compact" in prompt and "Heal 2 hearts" in prompt
    finally:
        env.close()

    # Scratchpad instructions explicitly restrict `notes` to strategy only (no fact duplication)
    assert "STRATEGY-ONLY" in DEFAULT_SYSTEM_PROMPT
    assert "NEVER write factual state" in DEFAULT_SYSTEM_PROMPT
    notes_desc = CORTEX_RESPONSE_SCHEMA["oneOf"][0]["properties"]["notes"]["description"]
    assert "Strategy-only" in notes_desc and "Never restate" in notes_desc


def test_fair_legality_validators_and_rolling_history():
    """Validator rejects empty pedestals, unaffordable shop items, full-HP hearts, and impassable/self tiles; rolling history works."""
    from bota_agent.cortex_bench import build_stage_a_suite, run_stage_a_benchmark

    suite = {bc.name: bc for bc in build_stage_a_suite()}
    # 1. Empty pedestal rejected
    with pytest.raises(CortexValidationError, match="EMPTY"):
        parse_cortex_response('{"reason":"grab","action":"pickup","index":0}', suite["05_ignore_empty_pedestal"].snapshot)
    # 2. Unaffordable shop pedestal & full-HP shop heart rejected
    with pytest.raises(CortexValidationError, match="UNAFFORDABLE"):
        parse_cortex_response('{"reason":"buy","action":"pickup","index":0}', suite["10_shop_unaffordable_exit"].snapshot)
    with pytest.raises(CortexValidationError, match="UNAFFORDABLE"):
        parse_cortex_response('{"reason":"heart","action":"pickup","index":1}', suite["10_shop_unaffordable_exit"].snapshot)
    # 3. Impassable rock tile & player's own tile rejected on goto_tile
    rock_snap = suite["15_stalled_rock_detour_to_door"].snapshot
    with pytest.raises(CortexValidationError, match="impassable"):
        parse_cortex_response('{"reason":"rock","action":"goto_tile","col":6,"row":4}', rock_snap)
    with pytest.raises(CortexValidationError, match="current tile"):
        parse_cortex_response('{"reason":"here","action":"goto_tile","col":3,"row":4}', rock_snap)
    # Valid open corridor tile passes cleanly
    ok_dec = parse_cortex_response('{"reason":"go around","action":"goto_tile","col":6,"row":1}', rock_snap)
    assert ok_dec.intent.label == "tile:6,1"

    # 4. Rolling multi-turn chat window appends compact history and clears on reset()
    tx = _FakeTransport([
        '{"reason":"fight","action":"combat"}',
        '{"reason":"fight again","action":"combat"}',
        '{"reason":"fresh ep","action":"combat"}',
    ])
    c = OllamaCortex(OllamaConfig(model="m", history_turns=2), client=tx)
    s = suite["01_combat_normal"].snapshot
    c.plan(s, WakeTrigger.ROOM_ENTERED)
    c.plan(s, WakeTrigger.DAMAGE_SPIKE)
    assert len(tx.calls[0]["messages"]) == 2
    assert len(tx.calls[1]["messages"]) == 4  # system + 1 prev turn (u,a) + current user
    c.reset()
    c.plan(s, WakeTrigger.EPISODE_START)
    assert len(tx.calls[2]["messages"]) == 2

    # 5. Stage-A offline benchmark runs cleanly on AlgorithmicCortex
    rep = run_stage_a_benchmark(lambda: __import__("bota_agent.cortex", fromlist=["AlgorithmicCortex"]).AlgorithmicCortex())
    assert rep["total"] == 16 and rep["passed"] == 14


def test_cortex_model_registry_gguf_import_and_strict_allowlist(tmp_path):
    """Registry resolves presets, local .gguf files (with allow-list check & idempotent import), and direct tags."""
    import subprocess

    reg = load_cortex_registry()
    assert "qwen-27b" in reg["models"] and "gemma4-26b-a4b" in reg["models"]
    assert reg["defaults"]["cerebellum_device"] == "cpu"

    # 1. Preset resolution
    res_q = resolve_cortex_model("qwen-27b")
    assert res_q.preset == "qwen-27b"
    assert res_q.cerebellum_device == "cpu"
    assert "27b" in res_q.config.model.lower()
    assert res_q.config.timeout_s == 120.0

    res_g = resolve_cortex_model("gemma4-26b-a4b")
    assert res_g.preset == "gemma4-26b-a4b"
    assert res_g.cerebellum_device == "cpu"

    # 2. Local downloaded .gguf matching allow-list + idempotent Ollama registration
    gguf_ok = tmp_path / "gemma-4-26b-a4b-Q4_K_M.gguf"
    gguf_ok.write_bytes(b"GGUF-stub-content")

    created_cmds: list[list[str]] = []
    pulled: list[str] = []

    class _StubClient(OllamaClient):
        def list_models(self, timeout_s: float = 5.0) -> list[str]:
            return list(pulled)

    client = _StubClient("http://127.0.0.1:11434")

    def fake_run(cmd, **_kw):
        created_cmds.append(list(cmd))
        pulled.append(cmd[2])
        return subprocess.CompletedProcess(cmd, 0, stdout="success", stderr="")

    tag1 = client.ensure_gguf_model(gguf_ok, runner=fake_run)
    assert tag1 == gguf_model_tag(gguf_ok) and len(created_cmds) == 1
    # Second call sees tag in list_models() and skips `ollama create`
    tag2 = client.ensure_gguf_model(gguf_ok, runner=fake_run)
    assert tag2 == tag1 and len(created_cmds) == 1

    res_gguf = resolve_cortex_model(str(gguf_ok), client=client, strict_allowlist=True)
    assert res_gguf.preset == "gemma4-26b-a4b"
    assert res_gguf.source_gguf == str(gguf_ok.resolve())
    assert res_gguf.config.model == tag1

    # 3. Strict allow-list rejects unlisted GGUF file or unlisted Ollama tag
    gguf_bad = tmp_path / "random-unlisted-1b.gguf"
    gguf_bad.write_bytes(b"GGUF-other")
    with pytest.raises(ValueError, match="not in the Cortex allow-list"):
        resolve_cortex_model(str(gguf_bad), strict_allowlist=True, register_gguf=False)
    with pytest.raises(ValueError, match="not in the Cortex allow-list"):
        resolve_cortex_model("totally-unknown:1b", strict_allowlist=True)

    # Non-strict mode still allows ad-hoc tags/GGUFs cleanly
    res_adhoc = resolve_cortex_model(str(gguf_bad), strict_allowlist=False, register_gguf=False)
    assert res_adhoc.preset is None and res_adhoc.source_gguf == str(gguf_bad.resolve())

    # 4. make_policy defaults Cerebellum to CPU for ollama policies (keeping GPU VRAM free for 26B-27B LLM)
    net = ControlNet(ModelConfig.from_vocab(load_obs_vocab("v5"), goal_dim=INTENT_DIM, use_goal_grid=True))
    ckpt_path = tmp_path / "dummy.pt"
    torch.save({"model_cfg": net.cfg.to_dict(), "model_state": net.state_dict()}, ckpt_path)
    p = make_policy(f"ollama:{ckpt_path}:gemma4-26b-a4b:det")
    assert isinstance(p, TwoLayerPolicy)
    assert str(p.device) == "cpu"
    assert p.describe()["cortex_meta"]["preset"] == "gemma4-26b-a4b"
    assert p.describe()["cortex_meta"]["cerebellum_device"] == "cpu"


def test_ollama_client_graceful_think_fallback():
    """If an Ollama model rejects the `think` field with HTTP 400, OllamaClient retries cleanly without it."""
    seen_payloads: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req_json = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_payloads.append(req_json)
            if "think" in req_json:
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": "model does not support think"}).encode())
                return
            resp = {"message": {"role": "assistant", "content": '{"action":"combat","reason":"ok"}'}}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp).encode())

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = OllamaClient(f"http://127.0.0.1:{port}")
        r1 = client.chat(model="legacy-gguf", messages=[{"role": "user", "content": "hi"}], think=False)
        assert "combat" in r1.content
        assert len(seen_payloads) == 2 and "think" in seen_payloads[0] and "think" not in seen_payloads[1]
        # Cached on subsequent calls: sends without `think` directly (1 request, no 400)
        r2 = client.chat(model="legacy-gguf", messages=[{"role": "user", "content": "hi2"}], think=False)
        assert "combat" in r2.content and len(seen_payloads) == 3 and "think" not in seen_payloads[2]
    finally:
        server.shutdown()
        server.server_close()


def test_evaluate_writes_cortex_decisions_jsonl(tmp_path):
    """TwoLayerPolicy + evaluate() + write_run() persists per-decision Cortex logs to `cortex_decisions.jsonl`."""
    from bota_agent import evaluate, load_suite, write_run

    torch.manual_seed(0)
    net = ControlNet(ModelConfig.from_vocab(load_obs_vocab("v5"), goal_dim=INTENT_DIM, use_goal_grid=True))
    tx = _FakeTransport(['{"reason":"fight bug","action":"combat","notes":"stay at range"}'] * 16)
    policy = TwoLayerPolicy(
        net,
        lambda: OllamaCortex(OllamaConfig(model="stub-model"), client=tx),
        device="cpu",
        deterministic=True,
    )
    suite = load_suite("single_bug", episodes=1)
    run = evaluate(policy, suite, num_envs=1, workers=1)
    assert run.decision_log and len(run.decision_log) >= 1
    first = run.decision_log[0]
    assert first["seed"] == suite.seeds[0]
    assert first["trigger"] == "episode_start"
    assert first["intent"]["mode"] == "COMBAT"
    assert first["notes"] == "stay at range"
    assert first["llm"]["model"] == "stub-model" and first["llm"]["fallback"] is False

    out_dir = write_run(run, tmp_path / "eval_out")
    dec_path = out_dir / "cortex_decisions.jsonl"
    assert dec_path.is_file()
    rows = [json.loads(line) for line in dec_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == len(run.decision_log)
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["cortex_decisions"] == str(dec_path)
    assert summary["metrics"]["cortex_calls"] == len(rows)


def test_llm_cortex_bomb_wall_and_bomb_tile_validation():
    """Verify `bomb_wall` and `bomb_tile` JSON parsing, prompt crack summary, and fair legality checks."""
    snap = _make_sample_snapshot(approvals=0)
    # Add a visible cracked secret wall on `left` and a rock tile at (5, 3)
    snap.rooms[(0, 0)].doors["left"] = {"present": False, "kind": "", "locked": False, "closed": False, "crack": True}
    tiles = [[0] * 15 for _ in range(9)]
    for c in range(15):
        tiles[0][c] = 1; tiles[8][c] = 1
    for r in range(9):
        tiles[r][0] = 1; tiles[r][14] = 1
    tiles[3][5] = 2  # rock
    tiles[3][6] = 3  # indestructible block
    snap_bomb = HippocampusSnapshot(
        depth=snap.depth,
        clock_s=snap.clock_s,
        decision_idx=snap.decision_idx,
        current_room=snap.current_room,
        rooms=snap.rooms,
        current_enemies_total=0,
        boss_bar=None,
        current_pickups=snap.current_pickups,
        player={**snap.player, "pushes": 2, "hearts_visible": True},
        active_intent=snap.active_intent,
        recent_history=snap.recent_history,
        notes=snap.notes,
        room_ascii=snap.room_ascii,
        floor_ascii=snap.floor_ascii,
        room_tiles=tuple(tuple(r) for r in tiles),
    )

    prompt = build_user_prompt(snap_bomb, WakeTrigger.ROOM_CLEARED)
    assert "CRACKED_WALLS_HERE: ['left']" in prompt

    d_wall = parse_cortex_response('{"reason":"open secret room","action":"bomb_wall","dir":"left"}', snap_bomb)
    assert d_wall.intent.mode == IntentMode.BOMB_POINT and d_wall.intent.door_dir == "left"
    assert d_wall.intent.target_kind == "secret_wall"

    d_rock = parse_cortex_response('{"reason":"break rock","action":"bomb_tile","col":5,"row":3}', snap_bomb)
    assert d_rock.intent.mode == IntentMode.BOMB_POINT and d_rock.intent.target_kind == "rock"

    # Rejects uncracked wall, indestructible block, and 0 pushes
    with pytest.raises(CortexValidationError):
        parse_cortex_response('{"reason":"no crack","action":"bomb_wall","dir":"right"}', snap_bomb)
    with pytest.raises(CortexValidationError):
        parse_cortex_response('{"reason":"indestructible","action":"bomb_tile","col":6,"row":3}', snap_bomb)

    snap_no_bombs = HippocampusSnapshot(
        **{**snap_bomb.__dict__, "player": {**snap_bomb.player, "pushes": 0}}
    )
    with pytest.raises(CortexValidationError):
        parse_cortex_response('{"reason":"no bombs","action":"bomb_wall","dir":"left"}', snap_no_bombs)



