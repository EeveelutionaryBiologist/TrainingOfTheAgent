"""Control-Layer RL neural network architecture v1 for Binding of the Agent (`obs_v5`).

Implements the locked room-combat Actor-Critic specified in `docs/LAB_NOTEBOOK.md` (Entry 2):
  1. Inputs: `obs_v2` fair allowlist (excluding `minimap`, which belongs to the future Progression Layer).
  2. Modality encoders:
     - SelfEncoder: player stats/kinematics/HUD/doors (+ optional passive items bag & future macro-goal hook).
     - GridEncoder: 9x15 tile/prop/damaged grid + isotropic CoordConv (/15) -> 3x Conv2d(3x3)
                    -> bilinear sample at player (px, py) (`local_grid`) + global max/mean pool (`global_grid`).
     - EntityEncoder: isotropic ego-centric geometry (/960, raw-pixel unit direction, cardinal alignment)
                    + shared sprite embedding -> per-category MLPs -> fair type split of `shots` into
                    `hostile_shots+bombs` vs `player_shots` -> 4x (Masked Cross-Attn + Masked Max-Pool).
  3. Fusion trunk + Core:
     - Concat(768) -> LN -> Linear(768->256) -> SiLU -> LN (`fused`, 256).
     - Default core: GRU-256 (`b_hz = +1.0` on PyTorch [H:2H] update gate, block-wise orthogonal `weight_hh`,
       output `LayerNorm`) with a reactive skip connection: `concat(LN(fused), LN(h_t))` (512-d).
     - Ablation flag `core="mlp"` for stateless feedforward comparison.
  4. Actor-Critic heads:
     - Factored MultiDiscrete([9, 5, 2, 2]) (`move`, `shoot`, `push`, `active`) with fair action masking
       on `push` and `active` derived strictly from visible `obs_v2` HUD columns (unmasks when glitched).
     - Fair Critic `V(s)` reading only `obs_v2` (strict REQUIREMENTS §3.3 compliance).

Also provides `TorchPolicy`, adapting `ControlNet` to the `bota_agent.Policy` interface for fixed-seed evaluation.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from bota_harness import ACTION_NVEC

from .policy import Policy, episode_rng

# Room pixel dimensions and tile size from BindingOfTheAgent `namespace.js` (`B.C`).
ROOM_W = 960.0
ROOM_H = 576.0
TILE_PX = 64.0
GRID_ROWS = 9
GRID_COLS = 15
ISO_PX_SCALE = ROOM_W     # single isotropic scale for relative (dx, dy, dist)
ISO_TILE_SCALE = 15.0     # single isotropic scale for Grid CoordConv tile offsets
VEL_SCALE = 400.0         # isotropic velocity scale (px/s)
PLAYER_RADIUS = 16.0      # nominal player hitbox radius for cardinal alignment lane width

# obs_v2 column indices (verified against schema/obs_v2.json).
# player (29):
P_X, P_Y, P_VX, P_VY, P_FRESH, P_FACING, P_INVULN, P_FLOAT = 0, 1, 2, 3, 4, 5, 6, 7
P_HEARTS_VIS, P_HP, P_MAX_HP, P_GUARD = 8, 9, 10, 11
P_CREDITS, P_PUSHES, P_APPROVALS = 12, 13, 14
P_STATS_VIS, P_DMG, P_FIRE_RATE, P_SPEED, P_RANGE, P_SHOT_SPD, P_LUCK = 15, 16, 17, 18, 19, 20, 21
P_ACTIVE_VIS, P_ACTIVE_ITEM, P_ACTIVE_CHG, P_ACTIVE_MAX = 22, 23, 24, 25
P_LOCK_ACTIVE, P_LOCK_PUSHES, P_LOCK_FIRE = 26, 27, 28

# hud (11):
H_DEPTH, H_CLOCK, H_MINIMAP_VIS, H_BOSS_BAR, H_BOSS_TYPE, H_BOSS_RATIO, H_BOSS_SQ = 0, 1, 2, 3, 4, 5, 6
H_ENEMIES_TOT, H_SHOTS_TOT, H_PICKUPS_TOT, H_ITEMS_TOT = 7, 8, 9, 10

_SCHEMA_DIR = Path(__file__).resolve().parents[2] / "schema"


def load_obs_vocab(obs_id: str = "v8") -> dict[str, list[str]]:
    """Load the frozen observation vocabulary from `schema/obs_<id>.json`."""
    path = _SCHEMA_DIR / f"obs_{obs_id}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["vocab"]


def configure_device(device: str | torch.device | None = None, vram_headroom_gb: float = 4.0) -> torch.device:
    """Select torch device and enforce VRAM headroom on CUDA (default: keep ~4 GB free of 24 GB)."""
    if device is None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
    if dev.type == "cuda":
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        total_gb = torch.cuda.get_device_properties(idx).total_memory / (1024 ** 3)
        if vram_headroom_gb > 0 and total_gb > vram_headroom_gb:
            frac = max(0.1, min(0.95, (total_gb - vram_headroom_gb) / total_gb))
            torch.cuda.set_per_process_memory_fraction(frac, device=idx)
    return dev


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameters and vocabulary sizes for `ControlNet`."""

    # Core & optional modules
    core: str = "gru"                 # "gru" (default, with reactive skip) or "mlp" (ablation)
    use_self_attn: bool = False       # optional 1x masked self-attention across all entity tokens
    use_items: bool = False           # include passive `items[64]` bag in SelfEncoder
    fair_action_mask: bool = True     # mask impossible `push`/`active` taps from visible HUD fields
    goal_dim: int = 0                 # Progression-Layer Intent vector dim (0 in Goal 0; 9 = INTENT_DIM in Goal 1)
    use_goal_grid: bool = False       # append 1-channel 9x15 Intent target-tile map to GridEncoder
    goal_grid_mode: str = "onehot"    # "onehot" (legacy) or "geodesic" (fair exp(-d/8) shortest-path field)
    room_clock: bool = False          # feed seconds since entering current room instead of raw run hud.clock
    reset_hidden_on_room: bool = False  # zero GRU hidden state h on room transitions (train & eval aligned)

    # Dimensions
    d_self: int = 128
    d_grid: int = 64
    d_ent: int = 64
    ent_heads: int = 4
    d_sprite_emb: int = 16
    d_trunk: int = 256
    gru_update_bias: float = 1.0      # PyTorch GRU z-gate bias (+1.0 -> z0 ~= 0.73)

    # Vocabulary sizes (defaults match schema/obs_v8.json; override from `env.obs_vocab` for future versions)
    num_sprites: int = 75             # excluding index 0 ("none")
    num_tile_classes: int = 9
    num_tile_hazards: int = 0         # 0 for obs_v2..v7 (legacy); 2 for obs_v8 (mem_warn, mem_spike)
    num_prop_kinds: int = 5           # excluding 0 ("none")
    num_door_kinds: int = 6           # excluding 0 ("none")
    num_active_items: int = 5         # excluding 0 ("none")
    num_passive_items: int = 50       # excluding 0 ("none")
    num_bosses: int = 14              # excluding 0 ("none")
    num_facings: int = 4
    num_telegraph_kinds: int = 3      # excluding 0 ("none"): windup, ring, target
    player_shot_type_id: int = 5      # 1-based index of "shot_player" in vocab.sprites

    @classmethod
    def from_vocab(cls, vocab: Mapping[str, Sequence[str]], **overrides: Any) -> ModelConfig:
        """Build a config sized to a live `env.obs_vocab` dict (auto-adapts across obs versions)."""
        sprites = list(vocab["sprites"])
        kw: dict[str, Any] = {
            "num_sprites": len(sprites),
            "num_tile_classes": len(vocab["tile_classes"]),
            "num_tile_hazards": len(vocab.get("tile_hazards", ())),
            "num_prop_kinds": len(vocab["prop_kinds"]),
            "num_door_kinds": len(vocab["door_kinds"]),
            "num_active_items": len(vocab["active_items"]),
            "num_passive_items": len(vocab["passive_items"]),
            "num_bosses": len(vocab["bosses"]),
            "num_facings": len(vocab["facings"]),
            "num_telegraph_kinds": len(vocab.get("telegraph_kinds", ("windup", "ring", "target"))),
            "player_shot_type_id": sprites.index("shot_player") + 1,
        }
        kw.update(overrides)
        return cls(**kw)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# =============================================================================
# Initialization & Building Blocks
# =============================================================================

def _ortho_linear(in_features: int, out_features: int, gain: float = math.sqrt(2.0), bias: float = 0.0) -> nn.Linear:
    layer = nn.Linear(in_features, out_features)
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, bias)
    return layer


def _init_gru(gru: nn.GRU, update_bias: float = 1.0) -> None:
    """Initialize a 1-layer PyTorch GRU with block-wise orthogonal `weight_hh` and positive update-gate bias.

    PyTorch gate layout in weight/bias tensors is `(reset r, update z, new n)`:
      - [0 : H]     = r
      - [H : 2H]    = z  (where h_t = (1 - z_t) * n_t + z_t * h_{t-1}, so z -> 1 keeps state)
      - [2H : 3H]   = n
    """
    h = gru.hidden_size
    for name, param in gru.named_parameters():
        if name.startswith("weight_ih"):
            nn.init.orthogonal_(param, gain=1.0)
        elif name.startswith("weight_hh"):
            # Orthogonalize each H x H recurrent gate matrix independently so each is isometric.
            for k in range(3):
                nn.init.orthogonal_(param.data[k * h : (k + 1) * h], gain=1.0)
        elif name.startswith("bias_ih"):
            nn.init.zeros_(param)
        elif name.startswith("bias_hh"):
            nn.init.zeros_(param)
            param.data[h : 2 * h].fill_(float(update_bias))


class CrossAttnMaxPool(nn.Module):
    """Per-category Masked Multi-Head Cross-Attention (d) concatenated with Masked Max-Pool (d) -> (2d).

    Safe on empty masks: when no entity is present in a batch row, both branches output exact zeros (no NaN).
    """

    def __init__(self, d_model: int, num_heads: int = 4):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.d_head)

        self.q_proj = _ortho_linear(d_model, d_model, gain=1.0)
        self.k_proj = _ortho_linear(d_model, d_model, gain=1.0)
        self.v_proj = _ortho_linear(d_model, d_model, gain=1.0)
        self.out_proj = _ortho_linear(d_model, d_model, gain=1.0)
        self.ln = nn.LayerNorm(d_model)

    def forward(self, query: torch.Tensor, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            query:  (B, d_model)
            tokens: (B, N, d_model)
            mask:   (B, N) bool — True for active slots
        Returns:
            (B, 2 * d_model) = concat(cross_attn, masked_max_pool)
        """
        b, n, d = tokens.shape
        has_any = mask.any(dim=1, keepdim=True)            # (B, 1) bool
        has_any_f = has_any.to(tokens.dtype)

        # 1. Masked Multi-Head Cross-Attention
        q = self.q_proj(query).view(b, self.num_heads, 1, self.d_head)
        k = self.k_proj(tokens).view(b, n, self.num_heads, self.d_head).transpose(1, 2)   # (B, H, N, Dh)
        v = self.v_proj(tokens).view(b, n, self.num_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale                        # (B, H, 1, N)
        scores = scores.masked_fill(~mask[:, None, None, :], -1e9)
        weights = F.softmax(scores, dim=-1)
        # Zero weights for all-masked rows so padded tokens never leak through uniform softmax.
        weights = weights * mask[:, None, None, :].to(weights.dtype)

        attn = torch.matmul(weights, v).transpose(1, 2).reshape(b, d)
        attn = self.ln(self.out_proj(attn)) * has_any_f

        # 2. Masked Max-Pool (unattenuated step-0 gradient for extreme/urgent threats)
        neg_inf = torch.finfo(tokens.dtype).min if tokens.dtype.is_floating_point else -1e9
        max_pool = tokens.masked_fill(~mask.unsqueeze(-1), neg_inf).max(dim=1).values * has_any_f

        return torch.cat([attn, max_pool], dim=-1)


class EntitySelfAttentionBlock(nn.Module):
    """Optional pre-LN 1-layer masked self-attention across all entity tokens (off by default in Goal 0)."""

    def __init__(self, d_model: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.d_head)

        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = _ortho_linear(d_model, 3 * d_model, gain=1.0)
        self.proj = _ortho_linear(d_model, d_model, gain=1.0)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            _ortho_linear(d_model, 2 * d_model),
            nn.SiLU(),
            _ortho_linear(2 * d_model, d_model, gain=1.0),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(b, n, 3, self.num_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        scores = scores.masked_fill(~mask[:, None, None, :], -1e9)
        w = F.softmax(scores, dim=-1) * mask[:, None, None, :].to(scores.dtype)
        out = torch.matmul(w, v).transpose(1, 2).reshape(b, n, d)
        x = x + self.proj(out) * mask.unsqueeze(-1).to(x.dtype)
        x = x + self.ffn(self.ln2(x)) * mask.unsqueeze(-1).to(x.dtype)
        return x


# =============================================================================
# Branch 1: Self / HUD / Doors Encoder
# =============================================================================

class SelfEncoder(nn.Module):
    """Encodes player state, HUD bar, 4 room doors, optional passive items bag, and future macro goal."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.facing_emb = nn.Embedding(cfg.num_facings, 8)
        self.active_emb = nn.Embedding(cfg.num_active_items + 1, 8)
        self.boss_emb = nn.Embedding(cfg.num_bosses + 1, 8)

        self.door_kind_classes = cfg.num_door_kinds + 1
        in_dim = 27 + 8 + 8 + 10 + 8 + 4 * (4 + self.door_kind_classes)

        if cfg.use_items:
            self.item_emb = nn.Embedding(cfg.num_passive_items + 1, 16)
            self.item_proj = _ortho_linear(16, 32)
            in_dim += 32
        else:
            self.item_emb = None
            self.item_proj = None

        in_dim += cfg.goal_dim
        self.in_dim = in_dim

        self.net = nn.Sequential(
            _ortho_linear(in_dim, cfg.d_self),
            nn.LayerNorm(cfg.d_self),
            nn.SiLU(),
            _ortho_linear(cfg.d_self, cfg.d_self),
            nn.LayerNorm(cfg.d_self),
            nn.SiLU(),
        )

    def forward(
        self,
        player: torch.Tensor,
        hud: torch.Tensor,
        doors: torch.Tensor,
        items: torch.Tensor | None = None,
        item_mask: torch.Tensor | None = None,
        macro_goal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Per-axis normalization ONLY for absolute position (wall proximity); isotropic velocity scale.
        active_max = player[:, P_ACTIVE_MAX].clamp(min=1.0)
        p_cont = torch.stack([
            player[:, P_X] / ROOM_W,
            player[:, P_Y] / ROOM_H,
            player[:, P_VX] / VEL_SCALE,
            player[:, P_VY] / VEL_SCALE,
            player[:, P_FRESH],
            player[:, P_INVULN],
            player[:, P_FLOAT],
            player[:, P_HEARTS_VIS],
            player[:, P_HP] / 12.0,
            player[:, P_MAX_HP] / 12.0,
            player[:, P_GUARD] / 12.0,
            player[:, P_CREDITS] / 50.0,
            player[:, P_PUSHES] / 10.0,
            player[:, P_APPROVALS] / 10.0,
            player[:, P_STATS_VIS],
            player[:, P_DMG] / 10.0,
            player[:, P_FIRE_RATE] / 10.0,
            player[:, P_SPEED] / 4.0,
            player[:, P_RANGE] / 500.0,
            player[:, P_SHOT_SPD] / 500.0,
            player[:, P_LUCK] / 10.0,
            player[:, P_ACTIVE_VIS],
            player[:, P_ACTIVE_CHG] / active_max,
            player[:, P_ACTIVE_MAX] / 10.0,
            player[:, P_LOCK_ACTIVE],
            player[:, P_LOCK_PUSHES],
            player[:, P_LOCK_FIRE],
        ], dim=-1)

        facing_id = player[:, P_FACING].long().clamp(0, self.cfg.num_facings - 1)
        active_id = player[:, P_ACTIVE_ITEM].long().clamp(0, self.cfg.num_active_items)
        boss_id = hud[:, H_BOSS_TYPE].long().clamp(0, self.cfg.num_bosses)

        h_cont = torch.stack([
            hud[:, H_DEPTH] / 11.0,
            hud[:, H_CLOCK] / 300.0,
            hud[:, H_MINIMAP_VIS],
            hud[:, H_BOSS_BAR],
            hud[:, H_BOSS_RATIO],
            hud[:, H_BOSS_SQ],
            hud[:, H_ENEMIES_TOT] / 32.0,
            hud[:, H_SHOTS_TOT] / 96.0,
            hud[:, H_PICKUPS_TOT] / 16.0,
            hud[:, H_ITEMS_TOT] / 64.0,
        ], dim=-1)

        # doors: (B, 4, 5) -> [present, kind, locked, closed, crack]
        door_flags = torch.stack([
            doors[:, :, 0], doors[:, :, 2], doors[:, :, 3], doors[:, :, 4],
        ], dim=-1).to(player.dtype)
        door_kind = F.one_hot(
            doors[:, :, 1].long().clamp(0, self.door_kind_classes - 1),
            num_classes=self.door_kind_classes,
        ).to(player.dtype)
        door_feat = torch.cat([door_flags, door_kind], dim=-1).reshape(player.shape[0], -1)

        parts = [
            p_cont,
            self.facing_emb(facing_id),
            self.active_emb(active_id),
            h_cont,
            self.boss_emb(boss_id),
            door_feat,
        ]

        if self.cfg.use_items:
            assert self.item_emb is not None and self.item_proj is not None
            if items is not None and item_mask is not None:
                im = item_mask.to(player.dtype).unsqueeze(-1)
                emb = self.item_emb(items.long().clamp(0, self.cfg.num_passive_items)) * im
                denom = im.sum(dim=1).clamp(min=1.0)
                parts.append(F.silu(self.item_proj(emb.sum(dim=1) / denom)))
            else:
                parts.append(player.new_zeros((player.shape[0], 32)))

        if self.cfg.goal_dim > 0:
            if macro_goal is not None:
                parts.append(macro_goal)
            else:
                parts.append(player.new_zeros((player.shape[0], self.cfg.goal_dim)))

        return self.net(torch.cat(parts, dim=-1))


# =============================================================================
# Branch 2: Spatial Room Grid CNN (9x15) + Isotropic CoordConv + Bilinear Sample
# =============================================================================

class GridEncoder(nn.Module):
    """3-layer 3x3 CNN over the 9x15 tile grid with isotropic player-relative CoordConv and dual readout."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.prop_classes = cfg.num_prop_kinds + 1
        in_ch = cfg.num_tile_classes + self.prop_classes + 1 + 3 + (1 if cfg.use_goal_grid else 0) + cfg.num_tile_hazards

        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, cfg.d_grid, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(cfg.d_grid, cfg.d_grid, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        for m in self.conv:
            if isinstance(m, nn.Conv2d):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)

        self.global_proj = nn.Sequential(
            _ortho_linear(2 * cfg.d_grid, cfg.d_grid),
            nn.SiLU(),
        )

        # Precomputed tile-center coordinates in tile units: (1, 1, 9, 15).
        gy, gx = torch.meshgrid(
            torch.arange(GRID_ROWS, dtype=torch.float32) + 0.5,
            torch.arange(GRID_COLS, dtype=torch.float32) + 0.5,
            indexing="ij",
        )
        self.register_buffer("_gx", gx[None, None], persistent=False)
        self.register_buffer("_gy", gy[None, None], persistent=False)

    def forward(
        self,
        tiles: torch.Tensor,
        tile_prop: torch.Tensor,
        tile_damaged: torch.Tensor,
        player_xy: torch.Tensor,
        goal_grid: torch.Tensor | None = None,
        tile_hazard: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns `(local_grid, global_grid)`, each `(B, d_grid)`."""
        b = tiles.shape[0]
        dtype = player_xy.dtype

        t_oh = F.one_hot(tiles.long().clamp(0, self.cfg.num_tile_classes - 1), self.cfg.num_tile_classes)
        t_oh = t_oh.permute(0, 3, 1, 2).to(dtype)
        p_oh = F.one_hot(tile_prop.long().clamp(0, self.prop_classes - 1), self.prop_classes)
        p_oh = p_oh.permute(0, 3, 1, 2).to(dtype)
        dmg = tile_damaged.unsqueeze(1).to(dtype)

        # Isotropic player-relative tile coordinates (single scale /15.0 on both X and Y).
        px_tile = (player_xy[:, 0] / TILE_PX).view(b, 1, 1, 1)
        py_tile = (player_xy[:, 1] / TILE_PX).view(b, 1, 1, 1)
        dx = (self._gx.to(dtype) - px_tile) / ISO_TILE_SCALE
        dy = (self._gy.to(dtype) - py_tile) / ISO_TILE_SCALE
        r = torch.sqrt(dx * dx + dy * dy + 1e-6)

        parts = [t_oh, p_oh, dmg, dx, dy, r]
        if self.cfg.use_goal_grid:
            if goal_grid is not None:
                gg = goal_grid.unsqueeze(1).to(dtype) if goal_grid.ndim == 3 else goal_grid.to(dtype)
            else:
                gg = player_xy.new_zeros((b, 1, GRID_ROWS, GRID_COLS), dtype=dtype)
            parts.append(gg)
        if self.cfg.num_tile_hazards > 0:
            if tile_hazard is not None:
                hz_oh = F.one_hot(
                    tile_hazard.long().clamp(0, self.cfg.num_tile_hazards),
                    self.cfg.num_tile_hazards + 1,
                )
                hz = hz_oh[..., 1:].permute(0, 3, 1, 2).to(dtype)
            else:
                hz = player_xy.new_zeros((b, self.cfg.num_tile_hazards, GRID_ROWS, GRID_COLS), dtype=dtype)
            parts.append(hz)

        grid_in = torch.cat(parts, dim=1)                               # (B, 19..22, 9, 15)
        feat = self.conv(grid_in)                                       # (B, d_grid, 9, 15)

        # Bilinear sample at player's exact continuous room position (px, py).
        # With align_corners=False, -1..+1 spans pixel edges 0..ROOM_W / 0..ROOM_H.
        gx_norm = (2.0 * (player_xy[:, 0] / ROOM_W) - 1.0).clamp(-1.0, 1.0)
        gy_norm = (2.0 * (player_xy[:, 1] / ROOM_H) - 1.0).clamp(-1.0, 1.0)
        sample_grid = torch.stack([gx_norm, gy_norm], dim=-1).view(b, 1, 1, 2)
        local_grid = F.grid_sample(
            feat, sample_grid, mode="bilinear", padding_mode="border", align_corners=False
        ).view(b, self.cfg.d_grid)

        # Global spatial max + mean pool
        g_max = feat.amax(dim=(2, 3))
        g_mean = feat.mean(dim=(2, 3))
        global_grid = self.global_proj(torch.cat([g_max, g_mean], dim=-1))

        return local_grid, global_grid


# =============================================================================
# Branch 3: Isotropic Ego-Centric Entity Sets (4 Pools: Cross-Attn + Max-Pool)
# =============================================================================

def _ego_geometry(
    ex: torch.Tensor,
    ey: torch.Tensor,
    evx: torch.Tensor,
    evy: torch.Tensor,
    radius: torch.Tensor,
    player_kin: torch.Tensor,
) -> torch.Tensor:
    """Compute 11 isotropic ego-centric geometric features purely from `obs_v2` coordinates.

    Layout: [dx/960, dy/960, dist/960, ux, uy, dvx/400, dvy/400, align_x, align_y, ex/960, ey/576].
    """
    px = player_kin[:, 0:1]
    py = player_kin[:, 1:2]
    pvx = player_kin[:, 2:3]
    pvy = player_kin[:, 3:4]

    dx_px = ex - px
    dy_px = ey - py
    dist_px = torch.sqrt(dx_px * dx_px + dy_px * dy_px + 1e-6)
    ux = dx_px / dist_px
    uy = dy_px / dist_px

    dx = dx_px / ISO_PX_SCALE
    dy = dy_px / ISO_PX_SCALE
    dist = dist_px / ISO_PX_SCALE
    dvx = (evx - pvx) / VEL_SCALE
    dvy = (evy - pvy) / VEL_SCALE

    # Cardinal firing-lane alignment: 1.0 when aligned horizontally (shoot L/R) or vertically (shoot U/D).
    r_eff = radius.clamp(min=0.0) + PLAYER_RADIUS
    align_x = torch.exp(-((dy_px / r_eff) ** 2))
    align_y = torch.exp(-((dx_px / r_eff) ** 2))

    # Per-axis normalization ONLY for absolute wall-proximity coordinates.
    abs_x = ex / ROOM_W
    abs_y = ey / ROOM_H

    return torch.stack([dx, dy, dist, ux, uy, dvx, dvy, align_x, align_y, abs_x, abs_y], dim=-1)


class EntityEncoder(nn.Module):
    """Encodes enemies, hostile shots+bombs, player shots, and pickups into 4x (CrossAttn + MaxPool)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.sprite_emb = nn.Embedding(cfg.num_sprites + 1, cfg.d_sprite_emb)

        def _ent_mlp(in_dim: int) -> nn.Sequential:
            return nn.Sequential(
                _ortho_linear(in_dim, cfg.d_ent),
                nn.LayerNorm(cfg.d_ent),
                nn.SiLU(),
                _ortho_linear(cfg.d_ent, cfg.d_ent),
            )

        base = 11 + cfg.d_sprite_emb
        self.tel_classes = cfg.num_telegraph_kinds + 1
        # Enemy attrs: 10 body cols + z + telegraph + one-hot(telegraph_kind) + ego target (tdx, tdy, tdist)
        self.enemy_mlp = _ent_mlp(base + 10 + 2 + self.tel_classes + 3)  # 46 -> 64 -> 64 for v3
        self.shot_mlp = _ent_mlp(base + 3)                               # 30 -> 64 -> 64 (shared before fair type split)
        self.pickup_mlp = _ent_mlp(base + 4)                             # 31 -> 64 -> 64

        self.self_attn = EntitySelfAttentionBlock(cfg.d_ent, cfg.ent_heads) if cfg.use_self_attn else None

        # Shared query projection from [player_ctx, local_grid] -> d_ent
        self.query_proj = nn.Sequential(
            _ortho_linear(cfg.d_self + cfg.d_grid, cfg.d_ent),
            nn.LayerNorm(cfg.d_ent),
            nn.SiLU(),
        )
        self.pool_enemies = CrossAttnMaxPool(cfg.d_ent, cfg.ent_heads)
        self.pool_hostile_shots = CrossAttnMaxPool(cfg.d_ent, cfg.ent_heads)
        self.pool_player_shots = CrossAttnMaxPool(cfg.d_ent, cfg.ent_heads)
        self.pool_pickups = CrossAttnMaxPool(cfg.d_ent, cfg.ent_heads)

    def forward(
        self,
        player_kin: torch.Tensor,
        player_ctx: torch.Tensor,
        local_grid: torch.Tensor,
        enemies: torch.Tensor,
        enemy_mask: torch.Tensor,
        shots: torch.Tensor,
        shot_mask: torch.Tensor,
        pickups: torch.Tensor,
        pickup_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Returns concatenated 4-pool embedding of shape `(B, 8 * d_ent)` = `(B, 512)`."""
        e_mask = enemy_mask.bool()
        s_mask = shot_mask.bool()
        k_mask = pickup_mask.bool()

        # Helper: look up sprite embeddings safely. Any sprite ID outside `[0, cfg.num_sprites]`
        # (e.g. evaluating a frozen `obs_v3` checkpoint zero-shot on newer `obs_v4` entities) gets a
        # neutral zero embedding rather than silently clamping onto the last known sprite (`boss_monolith_cracked`).
        def _embed_sprite(raw_ids: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
            in_vocab = (raw_ids >= 0) & (raw_ids <= self.cfg.num_sprites)
            safe_ids = raw_ids.clamp(0, self.cfg.num_sprites)
            return self.sprite_emb(safe_ids) * in_vocab.unsqueeze(-1).to(dtype)

        # 1. Enemies & reviewed bosses (B, 32, 20 in obs_v3+; 15 cols padded gracefully if legacy)
        e_raw = enemies[:, :, 0].long()
        e_geo = _ego_geometry(
            enemies[:, :, 1], enemies[:, :, 2], enemies[:, :, 3], enemies[:, :, 4], enemies[:, :, 6], player_kin
        )
        if enemies.shape[-1] >= 20:
            e_z = enemies[:, :, 15] / 140.0
            e_tel_kind = enemies[:, :, 16].long().clamp(0, self.tel_classes - 1)
            e_tel = enemies[:, :, 17]
            is_target = (e_tel_kind == 3).to(enemies.dtype)
            tdx_px = enemies[:, :, 18] - player_kin[:, 0:1]
            tdy_px = enemies[:, :, 19] - player_kin[:, 1:2]
            tdist_px = torch.sqrt(tdx_px * tdx_px + tdy_px * tdy_px + 1e-6)
            tdx = (tdx_px / ISO_PX_SCALE) * is_target
            tdy = (tdy_px / ISO_PX_SCALE) * is_target
            tdist = (tdist_px / ISO_PX_SCALE) * is_target
        else:
            z0 = enemies.new_zeros(enemies.shape[:2])
            e_z = e_tel = tdx = tdy = tdist = z0
            e_tel_kind = enemies.new_zeros(enemies.shape[:2], dtype=torch.long)

        e_tel_oh = F.one_hot(e_tel_kind, num_classes=self.tel_classes).to(enemies.dtype)
        e_attr = torch.stack([
            enemies[:, :, 5],             # fresh
            enemies[:, :, 6] / 64.0,      # r
            enemies[:, :, 7] / 2.0,       # scale
            enemies[:, :, 8],             # alpha
            enemies[:, :, 9],             # flip
            enemies[:, :, 10],            # flash
            enemies[:, :, 11],            # frozen
            enemies[:, :, 12],            # flying
            enemies[:, :, 13],            # hp_shown
            enemies[:, :, 14],            # hp_ratio
            e_z,                          # visual height above ground / shadow
            e_tel,                        # visual telegraph progress [0, 1]
            tdx, tdy, tdist,              # isotropic ego-centric target ring offset (0 unless target)
        ], dim=-1)
        e_tok = self.enemy_mlp(torch.cat([e_geo, _embed_sprite(e_raw, enemies.dtype), e_attr, e_tel_oh], dim=-1))

        # 2. Shots & Bombs (B, 96, 8)
        s_raw = shots[:, :, 0].long()
        s_geo = _ego_geometry(
            shots[:, :, 1], shots[:, :, 2], shots[:, :, 3], shots[:, :, 4], shots[:, :, 6], player_kin
        )
        s_attr = torch.stack([
            shots[:, :, 5],               # fresh
            shots[:, :, 6] / 32.0,        # r
            shots[:, :, 7],               # urgent (fast-blinking bomb)
        ], dim=-1)
        s_tok = self.shot_mlp(torch.cat([s_geo, _embed_sprite(s_raw, shots.dtype), s_attr], dim=-1))

        # 3. Pickups (B, 16, 9)
        k_raw = pickups[:, :, 0].long()
        k_geo = _ego_geometry(
            pickups[:, :, 1], pickups[:, :, 2], pickups[:, :, 3], pickups[:, :, 4], pickups[:, :, 6], player_kin
        )
        k_attr = torch.stack([
            pickups[:, :, 5],             # fresh
            pickups[:, :, 6] / 32.0,      # r
            pickups[:, :, 7],             # alpha
            pickups[:, :, 8] / 30.0,      # price
        ], dim=-1)
        k_tok = self.pickup_mlp(torch.cat([k_geo, _embed_sprite(k_raw, pickups.dtype), k_attr], dim=-1))

        # Optional 1-layer masked self-attention across all entity tokens
        if self.self_attn is not None:
            ne, ns, nk = e_tok.shape[1], s_tok.shape[1], k_tok.shape[1]
            all_tok = torch.cat([e_tok, s_tok, k_tok], dim=1)
            all_mask = torch.cat([e_mask, s_mask, k_mask], dim=1)
            all_tok = self.self_attn(all_tok, all_mask)
            e_tok, s_tok, k_tok = all_tok.split([ne, ns, nk], dim=1)

        # Fair shot mask split using obs_v2+ drawn sprite type: player shots vs hostile shots + bombs.
        is_player_shot = s_raw == self.cfg.player_shot_type_id
        player_shot_mask = s_mask & is_player_shot
        hostile_shot_mask = s_mask & ~is_player_shot

        q = self.query_proj(torch.cat([player_ctx, local_grid], dim=-1))
        out_e = self.pool_enemies(q, e_tok, e_mask)
        out_hs = self.pool_hostile_shots(q, s_tok, hostile_shot_mask)
        out_ps = self.pool_player_shots(q, s_tok, player_shot_mask)
        out_k = self.pool_pickups(q, k_tok, k_mask)

        return torch.cat([out_e, out_hs, out_ps, out_k], dim=-1)


# =============================================================================
# Stage 4 & 5: ControlNet (Fusion + GRU-256 w/ Reactive Skip + Actor-Critic)
# =============================================================================

class ControlNet(nn.Module):
    """Control-Layer Actor-Critic network (Architecture v1) for `obs_v2`."""

    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        if self.cfg.core not in ("gru", "mlp"):
            raise ValueError(f"core must be 'gru' or 'mlp', got {self.cfg.core!r}")

        self.self_enc = SelfEncoder(self.cfg)
        self.grid_enc = GridEncoder(self.cfg)
        self.entity_enc = EntityEncoder(self.cfg)

        fuse_in = self.cfg.d_self + 2 * self.cfg.d_grid + 8 * self.cfg.d_ent   # 128 + 128 + 512 = 768
        self.fusion = nn.Sequential(
            nn.LayerNorm(fuse_in),
            _ortho_linear(fuse_in, self.cfg.d_trunk),
            nn.SiLU(),
            nn.LayerNorm(self.cfg.d_trunk),
        )

        if self.cfg.core == "gru":
            self.gru = nn.GRU(self.cfg.d_trunk, self.cfg.d_trunk, batch_first=False)
            _init_gru(self.gru, update_bias=self.cfg.gru_update_bias)
            self.gru_ln = nn.LayerNorm(self.cfg.d_trunk)
            self.mlp_core = None
            head_in = 2 * self.cfg.d_trunk    # Reactive skip concat: [LN(fused), LN(h_t)] = 512
        else:
            self.gru = None
            self.gru_ln = None
            self.mlp_core = nn.Sequential(
                _ortho_linear(self.cfg.d_trunk, self.cfg.d_trunk),
                nn.LayerNorm(self.cfg.d_trunk),
                nn.SiLU(),
            )
            head_in = self.cfg.d_trunk

        # Factored MultiDiscrete([9, 5, 2, 2]) actor heads (small orthogonal init gain=0.01)
        self.head_move = _ortho_linear(head_in, int(ACTION_NVEC[0]), gain=0.01)
        self.head_shoot = _ortho_linear(head_in, int(ACTION_NVEC[1]), gain=0.01)
        self.head_push = _ortho_linear(head_in, int(ACTION_NVEC[2]), gain=0.01)
        self.head_active = _ortho_linear(head_in, int(ACTION_NVEC[3]), gain=0.01)

        # Fair Critic head V(s) (orthogonal init gain=1.0)
        self.head_value = _ortho_linear(head_in, 1, gain=1.0)

    def initial_hidden(self, batch_size: int, device: torch.device | None = None) -> torch.Tensor | None:
        if self.cfg.core != "gru":
            return None
        dev = device or next(self.parameters()).device
        return torch.zeros((1, batch_size, self.cfg.d_trunk), dtype=torch.float32, device=dev)

    def encode(
        self,
        obs: Mapping[str, torch.Tensor],
        macro_goal: torch.Tensor | None = None,
        goal_grid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode a batch of observations `(B, ...)` into `fused` of shape `(B, d_trunk)`."""
        player = obs["player"]
        player_ctx = self.self_enc(
            player=player,
            hud=obs["hud"],
            doors=obs["doors"],
            items=obs.get("items"),
            item_mask=obs.get("item_mask"),
            macro_goal=macro_goal,
        )
        local_grid, global_grid = self.grid_enc(
            tiles=obs["tiles"],
            tile_prop=obs["tile_prop"],
            tile_damaged=obs["tile_damaged"],
            player_xy=player[:, :2],
            goal_grid=goal_grid,
            tile_hazard=obs.get("tile_hazard"),
        )
        ent_feat = self.entity_enc(
            player_kin=player[:, :4],
            player_ctx=player_ctx,
            local_grid=local_grid,
            enemies=obs["enemies"],
            enemy_mask=obs["enemy_mask"],
            shots=obs["shots"],
            shot_mask=obs["shot_mask"],
            pickups=obs["pickups"],
            pickup_mask=obs["pickup_mask"],
        )
        return self.fusion(torch.cat([player_ctx, local_grid, global_grid, ent_feat], dim=-1))

    def compute_action_masks(self, player: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute fair boolean masks `(allow_push, allow_active)` strictly from visible `obs_v2` HUD columns.

        When the HUD area is under Graphics Glitch (`*_visible == 0`), the mask stays open (`True`) so no
        hidden state is ever leaked.
        """
        hearts_vis = player[..., P_HEARTS_VIS] > 0.5
        cannot_push = hearts_vis & ((player[..., P_PUSHES] < 0.5) | (player[..., P_LOCK_PUSHES] > 0.5))
        allow_push = ~cannot_push

        active_vis = player[..., P_ACTIVE_VIS] > 0.5
        no_item = player[..., P_ACTIVE_ITEM] < 0.5
        not_charged = (player[..., P_ACTIVE_MAX] < 0.5) | (player[..., P_ACTIVE_CHG] < player[..., P_ACTIVE_MAX] - 1e-4)
        cannot_active = active_vis & (no_item | not_charged | (player[..., P_LOCK_ACTIVE] > 0.5))
        allow_active = ~cannot_active

        return allow_push, allow_active

    def _heads(
        self, feat: torch.Tensor, player: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
        move_l = self.head_move(feat)
        shoot_l = self.head_shoot(feat)
        push_l = self.head_push(feat)
        active_l = self.head_active(feat)

        if self.cfg.fair_action_mask:
            allow_push, allow_active = self.compute_action_masks(player)
            push_l = push_l.clone()
            active_l = active_l.clone()
            push_l[..., 1] = push_l[..., 1].masked_fill(~allow_push, -1e9)
            active_l[..., 1] = active_l[..., 1].masked_fill(~allow_active, -1e9)

        value = self.head_value(feat).squeeze(-1)
        return (move_l, shoot_l, push_l, active_l), value

    def forward_step(
        self,
        obs: Mapping[str, torch.Tensor],
        hidden: torch.Tensor | None = None,
        macro_goal: torch.Tensor | None = None,
        goal_grid: torch.Tensor | None = None,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor | None]:
        """Single-step forward pass for rollouts and evaluation: `(B, ...)` -> `(logits, value, next_h)`."""
        fused = self.encode(obs, macro_goal=macro_goal, goal_grid=goal_grid)        # (B, 256)
        if self.cfg.core == "gru":
            assert self.gru is not None and self.gru_ln is not None
            if hidden is None:
                hidden = self.initial_hidden(fused.shape[0], device=fused.device)
            gru_out, next_h = self.gru(fused.unsqueeze(0), hidden)
            h_norm = self.gru_ln(gru_out.squeeze(0))
            feat = torch.cat([fused, h_norm], dim=-1)          # Reactive skip concat (B, 512)
        else:
            assert self.mlp_core is not None
            feat = self.mlp_core(fused)
            next_h = None

        logits, value = self._heads(feat, obs["player"])
        return logits, value, next_h

    def forward_seq(
        self,
        obs_seq: Mapping[str, torch.Tensor],
        hidden0: torch.Tensor | None = None,
        resets_seq: torch.Tensor | None = None,
        macro_goal_seq: torch.Tensor | None = None,
        goal_grid_seq: torch.Tensor | None = None,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor | None]:
        """Sequence-chunk forward pass for recurrent PPO updates: `(T, B, ...)` -> `(logits, values, h_last)`.

        `resets_seq` has shape `(T, B)` bool: `resets_seq[t, b] == True` means step `t` is the first step of a
        new episode, so the GRU hidden state for env `b` is zeroed *before* consuming `obs_seq[t, b]`.
        """
        t_steps, batch = obs_seq["player"].shape[:2]
        flat_obs = {k: v.reshape(t_steps * batch, *v.shape[2:]) for k, v in obs_seq.items()}
        flat_goal = macro_goal_seq.reshape(t_steps * batch, -1) if macro_goal_seq is not None else None
        flat_ggrid = goal_grid_seq.reshape(t_steps * batch, GRID_ROWS, GRID_COLS) if goal_grid_seq is not None else None
        fused = self.encode(flat_obs, macro_goal=flat_goal, goal_grid=flat_ggrid).view(t_steps, batch, self.cfg.d_trunk)

        if self.cfg.core == "gru":
            assert self.gru is not None and self.gru_ln is not None
            h = hidden0 if hidden0 is not None else self.initial_hidden(batch, device=fused.device)
            if resets_seq is None or not bool(resets_seq.any()):
                gru_out, next_h = self.gru(fused, h)
            else:
                # Split only at timesteps where at least one env resets; keeps cuDNN fused over spans.
                outs = []
                reset_ts = torch.nonzero(resets_seq.any(dim=1), as_tuple=False).flatten().tolist()
                prev = 0
                for rt in reset_ts:
                    if rt > prev:
                        span, h = self.gru(fused[prev:rt], h)
                        outs.append(span)
                    keep = (~resets_seq[rt]).to(h.dtype).view(1, batch, 1)
                    h = h * keep
                    prev = rt
                if prev < t_steps:
                    span, h = self.gru(fused[prev:t_steps], h)
                    outs.append(span)
                gru_out = torch.cat(outs, dim=0)
                next_h = h
            feat = torch.cat([fused, self.gru_ln(gru_out)], dim=-1)    # (T, B, 512)
        else:
            assert self.mlp_core is not None
            feat = self.mlp_core(fused)
            next_h = None

        logits, values = self._heads(feat, obs_seq["player"])
        return logits, values, next_h

    @torch.no_grad()
    def act_step(
        self,
        obs: Mapping[str, torch.Tensor],
        hidden: torch.Tensor | None = None,
        deterministic: bool = False,
        macro_goal: torch.Tensor | None = None,
        goal_grid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Vectorized GPU rollout step -> `(actions [B,4], log_prob [B], entropy [B], value [B], next_h)`."""
        logits, value, next_h = self.forward_step(obs, hidden, macro_goal=macro_goal, goal_grid=goal_grid)
        dists = [Categorical(logits=l) for l in logits]
        if deterministic:
            acts = [l.argmax(dim=-1) for l in logits]
        else:
            acts = [d.sample() for d in dists]
        actions = torch.stack(acts, dim=-1)
        log_prob = sum(d.log_prob(a) for d, a in zip(dists, acts))
        entropy = sum(d.entropy() for d in dists)
        return actions, log_prob, entropy, value, next_h

    def evaluate_actions(
        self,
        obs_seq: Mapping[str, torch.Tensor],
        actions_seq: torch.Tensor,
        hidden0: torch.Tensor | None = None,
        resets_seq: torch.Tensor | None = None,
        macro_goal_seq: torch.Tensor | None = None,
        goal_grid_seq: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate log_prob, entropy, and values for PPO updates over `(T, B, ...)` chunks."""
        logits, values, _ = self.forward_seq(
            obs_seq,
            hidden0=hidden0,
            resets_seq=resets_seq,
            macro_goal_seq=macro_goal_seq,
            goal_grid_seq=goal_grid_seq,
        )
        dists = [Categorical(logits=l) for l in logits]
        log_prob = sum(d.log_prob(actions_seq[..., i]) for i, d in enumerate(dists))
        entropy = sum(d.entropy() for d in dists)
        return log_prob, entropy, values

    def parameter_breakdown(self) -> dict[str, int]:
        """Exact trainable parameter counts per architectural component."""
        cnt = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad) if m is not None else 0
        core_params = cnt(self.gru) + cnt(self.gru_ln) + cnt(self.mlp_core)
        head_params = sum(cnt(m) for m in (self.head_move, self.head_shoot, self.head_push, self.head_active, self.head_value))
        parts = {
            "self_enc": cnt(self.self_enc),
            "grid_enc": cnt(self.grid_enc),
            "entity_enc": cnt(self.entity_enc),
            "fusion": cnt(self.fusion),
            "core": core_params,
            "heads": head_params,
        }
        parts["total"] = sum(parts.values())
        return parts


# =============================================================================
# NumPy -> Torch Conversion & `bota_agent.Policy` Adapter
# =============================================================================

OBS_KEYS_REQUIRED = (
    "player", "hud", "enemies", "enemy_mask", "shots", "shot_mask",
    "pickups", "pickup_mask", "tiles", "tile_prop", "tile_damaged", "doors",
)


def obs_to_torch(obs: Mapping[str, np.ndarray], device: torch.device, include_items: bool = False) -> dict[str, torch.Tensor]:
    """Convert a NumPy `obs_v2` dict into GPU/CPU torch tensors (dropping `minimap`)."""
    out: dict[str, torch.Tensor] = {}
    for k in OBS_KEYS_REQUIRED:
        arr = np.ascontiguousarray(obs[k])
        t = torch.from_numpy(arr)
        if k.endswith("_mask"):
            t = t.to(device=device, dtype=torch.bool, non_blocking=True)
        elif arr.dtype == np.uint8:
            t = t.to(device=device, dtype=torch.uint8, non_blocking=True)
        else:
            t = t.to(device=device, dtype=torch.float32, non_blocking=True)
        out[k] = t
    if "tile_hazard" in obs:
        out["tile_hazard"] = torch.from_numpy(np.ascontiguousarray(obs["tile_hazard"])).to(device=device, dtype=torch.uint8, non_blocking=True)
    if include_items and "items" in obs and "item_mask" in obs:
        out["items"] = torch.from_numpy(np.ascontiguousarray(obs["items"])).to(device=device, dtype=torch.uint8, non_blocking=True)
        out["item_mask"] = torch.from_numpy(np.ascontiguousarray(obs["item_mask"])).to(device=device, dtype=torch.bool, non_blocking=True)
    return out


@dataclass
class _TorchPolicyState:
    hidden: torch.Tensor | None
    rngs: list[np.random.Generator | None] = field(default_factory=list)


class TorchPolicy(Policy):
    """Wraps a `ControlNet` as a `bota_agent.Policy` compatible with `bota_agent.evaluate()`.

    When `deterministic=False`, actions are sampled from the model's probabilities using per-episode
    `episode_rng(seed, episode_key)` so evaluation results are independent of batch size and worker layout.
    """

    def __init__(
        self,
        net: ControlNet,
        *,
        device: str | torch.device | None = None,
        deterministic: bool = False,
        seed: int = 0,
        name: str = "control_net",
        checkpoint: str | None = None,
    ):
        self.device = configure_device(device)
        self.net = net.to(self.device)
        self.net.eval()
        self.deterministic = bool(deterministic)
        self.seed = int(seed)
        self.name = name
        self.checkpoint = checkpoint

    def initial_state(self, n_envs: int) -> _TorchPolicyState:
        return _TorchPolicyState(
            hidden=self.net.initial_hidden(n_envs, device=self.device),
            rngs=[None] * n_envs,
        )

    def reset(self, state: _TorchPolicyState, mask: np.ndarray, episode_keys: Sequence[Any]) -> _TorchPolicyState:
        idxs = np.flatnonzero(mask)
        if len(idxs) == 0:
            return state
        if state.hidden is not None:
            state.hidden = state.hidden.clone()
            state.hidden[:, idxs, :] = 0.0
        for i in idxs:
            state.rngs[i] = episode_rng(self.seed, episode_keys[i])
        return state

    @torch.no_grad()
    def act(self, obs: Mapping[str, np.ndarray], state: _TorchPolicyState) -> tuple[np.ndarray, _TorchPolicyState]:
        t_obs = obs_to_torch(obs, self.device, include_items=self.net.cfg.use_items)
        n = t_obs["player"].shape[0]
        macro_goal: torch.Tensor | None = None
        if self.net.cfg.goal_dim > 0:
            # Default standalone room-combat evaluation feeds `Intent.combat()` ([1, 0, 0, ...]).
            macro_goal = torch.zeros((n, self.net.cfg.goal_dim), dtype=torch.float32, device=self.device)
            macro_goal[:, 0] = 1.0
        logits, _, next_h = self.net.forward_step(t_obs, state.hidden, macro_goal=macro_goal)
        if self.deterministic:
            actions = torch.stack([l.argmax(dim=-1) for l in logits], dim=-1).cpu().numpy().astype(np.int64)
        else:
            if any(r is None for r in state.rngs):
                raise RuntimeError("act() before reset(): start the episodes of all environments first")
            probs = [F.softmax(l, dim=-1).cpu().numpy() for l in logits]
            actions = np.empty((n, 4), dtype=np.int64)
            for i, rng in enumerate(state.rngs):
                for h_idx, p in enumerate(probs):
                    # Inverse-CDF draw with per-episode NumPy RNG for layout-invariant stochastic evaluation.
                    u = rng.random()
                    cdf = np.cumsum(p[i])
                    actions[i, h_idx] = int(np.searchsorted(cdf, u, side="right").clip(0, len(cdf) - 1))
        state.hidden = next_h
        return actions, state

    def describe(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "name": self.name,
            "core": self.net.cfg.core,
            "deterministic": self.deterministic,
            "seed": self.seed,
            "params": self.net.parameter_breakdown()["total"],
        }
        if self.checkpoint:
            info["checkpoint"] = self.checkpoint
        return info


_EXPANDABLE_INPUT_PARAMS = frozenset({
    "entity_enc.sprite_emb.weight",  # vocab growth (e.g. obs_v3 27 -> obs_v5 38) along dim 0
    "self_enc.net.0.weight",         # Intent goal_dim growth (e.g. 105 -> 114) along dim 1
    "grid_enc.conv.0.weight",        # Intent goal_grid channel (19 -> 20) along dim 1
})


def load_state_dict_compat(net: ControlNet, state_dict: Mapping[str, torch.Tensor]) -> list[str]:
    """Load checkpoint weights into `net`, zero-initializing only strictly expanded input/vocab slices.

    Guarantees exact step-0 behavioral invariance on `obs_v3` `COMBAT` inputs when warm-starting a Goal-1
    `obs_v5` + `goal_dim > 0` + `use_goal_grid=True` `ControlNet` from an earlier Goal-0 checkpoint.
    Returns a list of parameter names that were shape-expanded.
    """
    dst = net.state_dict()
    if set(dst.keys()) != set(state_dict.keys()):
        missing = sorted(set(dst.keys()) - set(state_dict.keys()))
        extra = sorted(set(state_dict.keys()) - set(dst.keys()))
        raise ValueError(f"State dict key mismatch (missing={missing}, extra={extra})")

    adapted: dict[str, torch.Tensor] = {}
    expanded: list[str] = []
    for k, target in dst.items():
        src = state_dict[k].to(device=target.device, dtype=target.dtype)
        if src.shape == target.shape:
            adapted[k] = src
            continue
        if k not in _EXPANDABLE_INPUT_PARAMS or src.ndim != target.ndim:
            raise ValueError(f"Incompatible shape for '{k}': checkpoint {tuple(src.shape)} vs model {tuple(target.shape)}")
        if any(s > t for s, t in zip(src.shape, target.shape)):
            raise ValueError(f"Cannot shrink '{k}': checkpoint {tuple(src.shape)} vs model {tuple(target.shape)}")
        # Zero-init the new rows/columns so step-0 outputs match the source checkpoint identically.
        buf = torch.zeros_like(target)
        slices = tuple(slice(0, s) for s in src.shape)
        buf[slices] = src
        adapted[k] = buf
        expanded.append(f"{k}: {tuple(src.shape)} -> {tuple(target.shape)}")

    net.load_state_dict(adapted)
    return expanded
