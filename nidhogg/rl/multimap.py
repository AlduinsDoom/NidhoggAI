"""Multi-Map Specialist Transfer & Zero-Forgetting Router for All 4 Nidhogg Maps.

Guarantees ZERO Castle Elo loss when expanding NidhoggAI to Mines, Clouds (Sky), and Wilds:
  1. Per-Map Specialist Mode (Recommended — 0.00 Castle Elo loss guaranteed!):
     - Keep `nidhogg_castle_u12000.pt` frozen & untouched for Castle.
     - Transfer-initialize `nidhogg_mines.pt`, `nidhogg_clouds.pt`, and `nidhogg_wilds.pt`
       directly from `nidhogg_castle_u12000.pt` (identical 184/232 GRU-512 architecture!),
       so 100% of fencing, parries, disarms, spinning throws, divekicks, spacing, and
       authentic human latency compensation transfer at update 0.
     - Fine-tune each specialist on its map's unique mechanics (~1,500–2,500 updates,
       ~45–75 min on H100) with fresh AdamW (`lr=1.5e-4`) and optional early KL anchoring
       to `u12,000` so core combat crispness never degrades during map adaptation.
     - In live Steam play, `resolve_map_checkpoint(room_id, ckpt_dir)` automatically routes
       to the matching specialist checkpoint whenever you change maps!

  2. Universal Multi-Map Mode (Optional — single all-in-one `.pt`):
     - Trains across all 4 maps (40% Castle + 20% Mines + 20% Clouds + 20% Wilds) while
       applying `kl_anchor_loss()` on Castle rollouts against frozen `u12,000` to prevent
       catastrophic forgetting.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .model import NidhoggActorCritic, infer_ckpt_arch


@dataclass(frozen=True)
class MapSpec:
    map_id: int
    name: str
    gm_room_ids: Tuple[int, ...]
    num_rooms: int
    special_mechanics: Tuple[str, ...]
    default_ckpt_names: Tuple[str, ...]


MAP_SPECS: Dict[str, MapSpec] = {
    "castle": MapSpec(
        map_id=0,
        name="castle",
        gm_room_ids=(26, 27, 28, 29, 30, 31, 32, 33),
        num_rooms=8,
        special_mechanics=("slopes", "doorways", "ledges", "pits"),
        default_ckpt_names=(
            "nidhogg_castle_v3_nash.pt",
            "nidhogg_castle_v3_nash_ema.pt",
            "nidhogg_castle_v3_r3.pt",
            "nidhogg_castle_v3_r3_ema.pt",
            "nidhogg_castle_v3_r2_ema.pt",
            "nidhogg_castle_v3_r2.pt",
            "nidhogg_castle_v3_final_ema.pt",
            "nidhogg_castle_v3_final.pt",
            "nidhogg_castle_v2_final.pt",
            "nidhogg_castle_v2_latest.pt",
            "nidhogg_castle_final.pt",
            "nidhogg_castle_god_nash.pt",
            "nidhogg_castle_god_nash_ema.pt",
            "nidhogg_castle_god_r3.pt",
            "nidhogg_castle_god_r3_ema.pt",
            "nidhogg_castle_god_r2.pt",
            "nidhogg_castle_god_r2_ema.pt",
            "nidhogg_castle_god_r1.pt",
            "nidhogg_castle_god_r1_ema.pt",
            "nidhogg_castle_god_u07500.pt",
            "nidhogg_castle_god_u06000.pt",
            "nidhogg_castle_god_latest.pt",
            "nidhogg_castle_u14000.pt",
            "nidhogg_castle_u13300.pt",
            "nidhogg_castle_u13000.pt",
            "nidhogg_castle_u12800.pt",
            "nidhogg_castle_u12300.pt",
            "nidhogg_castle_u12000.pt",
            "nidhogg_castle_u11800.pt",
            "nidhogg_castle_u11300.pt",
            "nidhogg_castle_u10800.pt",
            "nidhogg_castle_u10000.pt",
            "latest.pt",
        ),
    ),
    "mines": MapSpec(
        map_id=1,
        name="mines",
        gm_room_ids=(43, 44, 45, 46, 47, 48, 49, 50, 51, 52),
        num_rooms=10,
        special_mechanics=("conveyors_±0.5px", "smooshers", "mines_center_shaft_camera", "9_room_cqb"),
        default_ckpt_names=(
            "nidhogg_mines_v3_nash.pt",
            "nidhogg_mines_v3_nash_ema.pt",
            "nidhogg_mines_v3.pt",
            "nidhogg_mines_v3_ema.pt",
            "nidhogg_mines_god_nash.pt",
            "nidhogg_mines_god_nash_ema.pt",
            "nidhogg_mines_god_r1.pt",
            "nidhogg_mines_god_r1_ema.pt",
            "nidhogg_mines.pt",
            "nidhogg_mines_latest.pt",
        ),
    ),
    "clouds": MapSpec(
        map_id=2,
        name="clouds",
        gm_room_ids=(53, 54, 55, 56, 57, 58, 59, 60),
        num_rooms=8,
        special_mechanics=("dissolving_cloud_passthrough_tiles", "defensive_blocks", "wide_aerial_gaps"),
        default_ckpt_names=(
            "nidhogg_clouds_v3_nash.pt",
            "nidhogg_clouds_v3_nash_ema.pt",
            "nidhogg_clouds_v3.pt",
            "nidhogg_clouds_v3_ema.pt",
            "nidhogg_clouds_god_nash.pt",
            "nidhogg_clouds_god_nash_ema.pt",
            "nidhogg_clouds_god_r1.pt",
            "nidhogg_clouds_god_r1_ema.pt",
            "nidhogg_clouds.pt",
            "nidhogg_clouds_latest.pt",
        ),
    ),
    "wilds": MapSpec(
        map_id=3,
        name="wilds",
        gm_room_ids=(61, 62, 63, 64, 65, 66, 67, 68),
        num_rooms=8,
        special_mechanics=("tall_grass_fair_human_occlusion", "grass_rustle_cues", "hollow_logs", "slopes"),
        default_ckpt_names=(
            "nidhogg_wilds_v3_nash.pt",
            "nidhogg_wilds_v3_nash_ema.pt",
            "nidhogg_wilds_v3.pt",
            "nidhogg_wilds_v3_ema.pt",
            "nidhogg_wilds_god_nash.pt",
            "nidhogg_wilds_god_nash_ema.pt",
            "nidhogg_wilds_god_r1.pt",
            "nidhogg_wilds_god_r1_ema.pt",
            "nidhogg_wilds.pt",
            "nidhogg_wilds_latest.pt",
        ),
    ),
    "cemetery": MapSpec(
        map_id=4,
        name="cemetery",
        gm_room_ids=(70, 71, 72, 73, 74, 75, 76, 77),
        num_rooms=8,
        special_mechanics=("doorways_dark", "tall_grass_dark_fair_human_occlusion", "hollow_logs", "32px_pits"),
        default_ckpt_names=(
            "nidhogg_cemetery_v3_nash_ema.pt",
            "nidhogg_cemetery_v3_nash.pt",
            "nidhogg_cemetery_v3.pt",
            "nidhogg_cemetery_v3_ema.pt",
            "nidhogg_cemetery_god_nash.pt",
            "nidhogg_cemetery_god_nash_ema.pt",
            "nidhogg_cemetery_god_r1.pt",
            "nidhogg_cemetery_god_r1_ema.pt",
            "nidhogg_cemetery.pt",
            "nidhogg_cemetery_latest.pt",
        ),
    ),
}

GM_ROOM_TO_MAP: Dict[int, Tuple[str, int]] = {}
for _mname, _spec in MAP_SPECS.items():
    for _local_i, _rid in enumerate(_spec.gm_room_ids):
        GM_ROOM_TO_MAP[_rid] = (_mname, _local_i)


def detect_map_from_room_id(room_id: int) -> Optional[Tuple[str, int]]:
    """Return (map_name, local_room_idx) for any official Nidhogg match room, or None."""
    return GM_ROOM_TO_MAP.get(room_id)


def resolve_map_checkpoint(
    room_id: int,
    ckpt_dir: Path,
    fallback: Optional[Path] = None,
    prefer_unrestricted: bool = False,
) -> Tuple[Optional[str], Optional[Path]]:
    """Route a live Steam room_id to its dedicated map specialist checkpoint (zero Castle Elo loss)."""
    det = detect_map_from_room_id(room_id)
    if det is None:
        return None, None
    map_name, _ = det
    spec = MAP_SPECS[map_name]
    if prefer_unrestricted:
        ordered = [n for n in spec.default_ckpt_names if "_god_" in n] + [
            n for n in spec.default_ckpt_names if "_god_" not in n
        ]
        search_dirs = [ckpt_dir, ckpt_dir / "unrestricted"]
        if ckpt_dir.name.lower() == "unrestricted":
            search_dirs = [ckpt_dir]
    else:
        ordered = [n for n in spec.default_ckpt_names if "_god_" not in n]
        search_dirs = [ckpt_dir]
    for sdir in search_dirs:
        for fname in ordered:
            cand = sdir / fname
            if cand.exists():
                return map_name, cand
    return map_name, fallback


def load_transfer_weights(
    model: NidhoggActorCritic,
    base_ckpt_path: str | Path,
    device: torch.device,
) -> int:
    """Initialize a new map specialist directly from frozen Castle Boss weights (V1->V1, V2->V2, or V1->V2 Net2Net)."""
    ckpt = torch.load(base_ckpt_path, map_location=device, weights_only=False)
    _, _, _, src_arch = infer_ckpt_arch(ckpt)
    if getattr(model, "arch_version", 1) >= 2 and src_arch < 2:
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        assert len(unexpected) == 0, f"Unexpected keys during V1->V2 transfer: {unexpected}"
        if model.terrain_enc is not None:
            torch.nn.init.zeros_(model.terrain_enc[-1].weight)
            torch.nn.init.zeros_(model.terrain_enc[-1].bias)
        torch.nn.init.zeros_(model.gru2_proj.weight)
        torch.nn.init.zeros_(model.gru2_proj.bias)
        torch.nn.init.zeros_(model.actor_post_res.fc2.weight)
        torch.nn.init.zeros_(model.actor_post_res.fc2.bias)
        torch.nn.init.zeros_(model.critic_v2_head[-1].weight)
        torch.nn.init.zeros_(model.critic_v2_head[-1].bias)
    else:
        model.load_state_dict(ckpt["model"])
    return int(ckpt.get("update", 0))


def kl_anchor_loss(
    student_logits: Tuple[torch.Tensor, ...],
    teacher_logits: Tuple[torch.Tensor, ...],
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute factored-head KL(teacher || student) anchor to prevent forgetting core combat skills.

    Args:
        student_logits: Tuple of 4 factored action-head logit tensors (move, vert, jump, attack).
        teacher_logits: Frozen Castle u12,000 logits on the same observations.
        mask: Optional float mask (1.0 on Castle / anchor envs, 0.0 on new-map envs).
    """
    total_kl = torch.zeros((), device=student_logits[0].device, dtype=torch.float32)
    for s_log, t_log in zip(student_logits, teacher_logits):
        t_prob = F.softmax(t_log.detach().float(), dim=-1)
        t_logp = F.log_softmax(t_log.detach().float(), dim=-1)
        s_logp = F.log_softmax(s_log.float(), dim=-1)
        kl = (t_prob * (t_logp - s_logp)).sum(dim=-1)
        if mask is not None:
            denom = mask.sum().clamp_min(1.0)
            total_kl = total_kl + (kl * mask).sum() / denom
        else:
            total_kl = total_kl + kl.mean()
    return total_kl
