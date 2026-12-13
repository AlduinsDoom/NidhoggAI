"""Render a visual animated GIF of a Castle Nidhogg match from FastNidhoggSim.

Usage:
    python scripts/render_replay.py --out replay.gif --frames 360 --checkpoint checkpoints/latest.pt
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from PIL import Image, ImageDraw

from nidhogg.sim.fast_sim import FastNidhoggSim, HumanLimitsConfig
from nidhogg.rl.env import factored_to_raw_masks
from nidhogg.rl.model import NidhoggActorCritic, load_model_from_ckpt
from nidhogg.rl.league import scripted_bot_actions

SIM_DIR = Path(__file__).resolve().parents[1] / "nidhogg" / "sim"


def _parse_room_blocks() -> List[Tuple[int, int, List[Tuple[float, float, float, float]], Tuple[float, float, float, float] | None]]:
    """Parse exact Castle room block rects directly from castle_assets.cuh for accurate rendering."""
    txt = (SIM_DIR / "castle_assets.cuh").read_text(encoding="utf-8")
    m = txt.find("H_CASTLE_ROOMS[NUM_CASTLE_ROOMS]")
    chunk = txt[m:]
    rooms = []
    for rm_blk in chunk.split("    { // rCastle")[1:]:
        lines = rm_blk.splitlines()
        nums = [int(x.strip()) for x in lines[1].split(",") if x.strip()]
        rw, rh = nums[1], nums[2]
        n_blocks = int(lines[2].split(",")[0].strip())
        rects = [
            tuple(float(v.replace("f", "")) for v in g)
            for g in re.findall(r"\{(-?[0-9.]+f?),(-?[0-9.]+f?),(-?[0-9.]+f?),(-?[0-9.]+f?)\}", lines[3])
        ][:n_blocks]
        nz_m = re.search(r"\{(-?[0-9.]+f?),(-?[0-9.]+f?),(-?[0-9.]+f?),(-?[0-9.]+f?)\}", lines[9])
        nz = tuple(float(v.replace("f", "")) for v in nz_m.groups()) if nz_m else None
        if nz and nz[2] <= nz[0]:
            nz = None
        rooms.append((rw, rh, rects, nz))
    return rooms


ROOM_NAMES = [
    "Castle LeftEnd", "Castle LeftB", "Castle LeftA", "Castle Center",
    "Castle RightA", "Castle RightB", "Castle RightEnd", "Sudden Death",
]
BOT_NAMES = ["FencerBot", "ThrowerBot", "DivekickBot", "DisarmBot"]


def render_match_gif(
    out_path: str = "castle_replay.gif",
    num_frames: int = 480,
    checkpoint: str | None = None,
    start_mode: int = 1,
    scale: int = 2,
    seed: int = 42,
    p1_bot: int | None = None,
    frame_skip: int = 2,
    deterministic: bool = False,
) -> Path:
    rooms = _parse_room_blocks()
    sim = FastNidhoggSim(num_envs=1, device="cpu", start_mode=start_mode, max_steps=num_frames + 100, limits=HumanLimitsConfig())
    actor_obs, _ = sim.reset(seed=seed)

    model = None
    hx0 = hx1 = None
    upd_num = 0
    if checkpoint and Path(checkpoint).exists():
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        upd_num = int(ckpt.get("update", 0))
        model = load_model_from_ckpt(ckpt, device=torch.device("cpu"), use_bf16=False, eval_mode=True)
        hx0 = model.init_hidden(1, torch.device("cpu"))
        hx1 = model.init_hidden(1, torch.device("cpu"))

    frames: List[Image.Image] = []
    W, H = 320 * scale, 200 * scale
    kills_y = 0
    kills_o = 0
    prev_alive = [True, True]
    a0 = a1 = None

    for f in range(num_frames):
        with torch.no_grad():
            if f % max(1, frame_skip) == 0 or a0 is None:
                if model is not None:
                    a0, _, _, _, hx0 = model.forward_step(
                        actor_obs[:, 0], None, hx0, deterministic=deterministic, need_logp=False, need_entropy=False
                    )
                else:
                    a0 = scripted_bot_actions(actor_obs[:, 0], f // max(1, frame_skip), archetype=0)

                if p1_bot is not None:
                    arch = (f // 120) % 4 if p1_bot < 0 else (p1_bot % 4)
                    a1 = scripted_bot_actions(actor_obs[:, 1], f // max(1, frame_skip), archetype=arch)
                elif model is not None:
                    a1, _, _, _, hx1 = model.forward_step(
                        actor_obs[:, 1], None, hx1, deterministic=deterministic, need_logp=False, need_entropy=False
                    )
                else:
                    a1 = scripted_bot_actions(actor_obs[:, 1], f // max(1, frame_skip), archetype=3)
            raw = factored_to_raw_masks(torch.stack([a0, a1], dim=1))
        actor_obs, _, _, dones, winners = sim.step(raw, frame_skip=1, auto_reset=False)

        dbg = sim.get_debug_state(0)
        cur_alive = [dbg["p0"]["alive"], dbg["p1"]["alive"]]
        if prev_alive[1] and not cur_alive[1]:
            kills_y += 1
        if prev_alive[0] and not cur_alive[0]:
            kills_o += 1
        prev_alive = cur_alive

        if f % 2 == 0:  # 30 fps GIF
            wp = sim.get_weapons_state(0)
            ridx = dbg["room_idx"]
            _, _, blocks, nz = rooms[ridx]
            cx, cy = dbg["cam_x"], dbg["cam_y"]

            img = Image.new("RGB", (W, H), (22, 18, 28))
            dr = ImageDraw.Draw(img)

            def sx(x: float) -> float:
                return (x - cx) * scale

            def sy(y: float) -> float:
                return (y - cy) * scale

            # Blocks
            for bx0, by0, bx1, by1 in blocks:
                dr.rectangle([sx(bx0), sy(by0), sx(bx1), sy(by1)], fill=(65, 58, 78), outline=(95, 86, 112))

            # NidhoggZone
            if nz:
                dr.rectangle([sx(nz[0]), sy(nz[1]), sx(nz[2]), sy(nz[3])], outline=(220, 60, 120), width=2)

            # Pickups & dropped swords
            for px, py in wp["pickups"]:
                dr.line([sx(px), sy(py - 2), sx(px + 18), sy(py - 2)], fill=(200, 220, 255), width=2)
            for dx, dy in wp["dropped"]:
                dr.ellipse([sx(dx - 3), sy(dy - 3), sx(dx + 3), sy(dy + 3)], fill=(180, 200, 255))
            for fx, fy, fang in wp["flying"]:
                rad = math.radians(fang)
                dx_s = 9.0 * math.cos(rad)
                dy_s = -9.0 * math.sin(rad)
                dr.line([sx(fx - dx_s), sy(fy - dy_s), sx(fx + dx_s), sy(fy + dy_s)], fill=(255, 255, 255), width=3)

            # Players
            for pi, col in ((0, (255, 220, 50)), (1, (255, 110, 40))):
                p = dbg["p0"] if pi == 0 else dbg["p1"]
                if not p["alive"]:
                    continue
                px, py = p["x"], p["y"]
                h = 12 if p["state"] in (9, 58, 10, 11, 47, 70) else 26
                dr.rectangle([sx(px - 3), sy(py - h), sx(px + 3), sy(py)], fill=col)
                if p["weap_type"] == 2 and p["weap_visible"]:
                    hy = py - (25 if p["stance"] == 1 else (12 if p["stance"] == 2 else 19))
                    if h == 12:
                        hy = py - 6
                    dr.line([sx(px + 6 * p["facing"]), sy(hy), sx(px + 26 * p["facing"]), sy(hy)], fill=(230, 240, 255), width=2)

            row_txt = "GO ->" if dbg["right_of_way"] == 1 else ("<- GO" if dbg["right_of_way"] == 2 else "DUEL")
            p0_lbl = f"AI(u{upd_num})" if model is not None else "Bot0"
            if p1_bot is not None:
                p1_lbl = "MixBot" if p1_bot < 0 else BOT_NAMES[p1_bot % 4]
            else:
                p1_lbl = f"AI(u{upd_num})" if model is not None else "Bot3"
            rname = ROOM_NAMES[ridx] if 0 <= ridx < len(ROOM_NAMES) else f"Room {ridx}"
            dr.text(
                (8, 6),
                f"{p0_lbl} [Y:{kills_y}] vs {p1_lbl} [O:{kills_o}] | {rname} | {row_txt} | f={dbg['frame']}",
                fill=(235, 235, 245),
            )
            frames.append(img)

        if dones[0].item():
            break

    sim.close()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if frames:
        frames[0].save(out, save_all=True, append_images=frames[1:], duration=33, loop=0)
    print(f"Saved {len(frames)}-frame replay ({p0_lbl} [{kills_y}] vs {p1_lbl} [{kills_o}], end_room={ROOM_NAMES[dbg['room_idx']]}) to {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="castle_replay.gif")
    ap.add_argument("--frames", type=int, default=480)
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--start-mode", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--p1-bot", type=int, default=None, help="0=Fencer, 1=Thrower, 2=Divekick, 3=Disarm, -1=Cycle all 4")
    ap.add_argument("--frame-skip", type=int, default=2)
    ap.add_argument("--deterministic", action="store_true")
    args = ap.parse_args()
    render_match_gif(
        args.out, args.frames, args.checkpoint, args.start_mode,
        seed=args.seed, p1_bot=args.p1_bot, frame_skip=args.frame_skip, deterministic=args.deterministic,
    )
