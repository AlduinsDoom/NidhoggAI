"""Fast GPU Castle Elo & Bot-Winrate Evaluator for FastNidhoggSim checkpoints.

Runs 256 parallel Castle matches per opponent (~2 seconds on RTX 4070 SUPER) and computes:
  - Full match winrate (reaching NidhoggZone) + timeout room-progress wins
  - Kill ratio & Combat Elo delta vs untrained u0, previous milestone checkpoint, and all 4 bots!
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from nidhogg.rl.env import NidhoggVecEnv
from nidhogg.rl.league import scripted_bot_actions
from nidhogg.rl.model import NidhoggActorCritic, load_model_from_ckpt
from nidhogg.sim.fast_sim import select_device


def _elo_from_wr(wr: float) -> float:
    p = max(1e-3, min(0.999, wr))
    return 400.0 * math.log10(p / (1.0 - p))


def load_policy(ckpt_path: Path, dev: torch.device) -> tuple[NidhoggActorCritic, int, int]:
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    m = load_model_from_ckpt(ckpt, device=dev, use_bf16=False, eval_mode=True)
    return m, int(ckpt.get("update", 0)), int(ckpt.get("global_sim_frames", 0))


@torch.no_grad()
def eval_vs(
    m_cur: NidhoggActorCritic,
    opp,
    dev: torch.device,
    num_envs: int = 256,
    max_ticks: int = 900,
    start_mode: int = 1,
    map_id: str = "castle",
    deterministic: bool = False,
    temperature: float = 1.0,
) -> dict:
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    obs_dt = torch.bfloat16 if use_bf16 else torch.float32
    env = NidhoggVecEnv(
        num_envs=num_envs, device=str(dev), start_mode=start_mode,
        max_steps=max_ticks * 2, frame_skip=2, obs_dtype=obs_dt, map_id=map_id,
    )
    ao, _ = env.reset(seed=999)
    hx0 = m_cur.init_hidden(num_envs, dev, obs_dt)
    hx1 = opp.init_hidden(num_envs, dev, obs_dt) if isinstance(opp, NidhoggActorCritic) else None

    ko_wins0 = ko_wins1 = 0
    tot_rew0 = torch.zeros(num_envs, device=dev)
    kills0 = kills1 = 0
    done_seen = torch.zeros(num_envs, dtype=torch.bool, device=dev)
    final_prog = torch.zeros((num_envs,), dtype=torch.float32, device=dev)
    final_x0 = torch.full((num_envs,), 0.5, dtype=torch.float32, device=dev)

    with torch.amp.autocast(device_type=dev.type, dtype=obs_dt, enabled=use_bf16, cache_enabled=True):
        for t in range(max_ticks):
            a0, _, _, _, hx0 = m_cur.forward_step(
                ao[:, 0].contiguous(), None, hx0,
                deterministic=deterministic, temperature=temperature,
                need_logp=False, need_entropy=False,
            )
            if isinstance(opp, NidhoggActorCritic):
                a1, _, _, _, hx1 = opp.forward_step(
                    ao[:, 1].contiguous(), None, hx1,
                    deterministic=deterministic, temperature=temperature,
                    need_logp=False, need_entropy=False,
                )
            else:
                a1 = scripted_bot_actions(ao[:, 1], t, archetype=int(opp))

            act = torch.stack([a0, a1], dim=1)
            ao, _, rew, done, win = env.step(act, auto_reset=False)
            active = ~done_seen
            tot_rew0 += torch.where(active, rew[:, 0], torch.zeros_like(rew[:, 0]))
            kills0 += int(((rew[:, 0] > 0.45) & active).sum().item())
            kills1 += int(((rew[:, 1] > 0.45) & active).sum().item())
            just_done = (done > 0) & active
            ko_wins0 += int(((win == 1) & just_done).sum().item())
            ko_wins1 += int(((win == 2) & just_done).sum().item())
            # Track continuous room progress [-1, +1] (slot 13) & camera X (slot 11) across any map!
            prog_now = ao[:, 0, 13].float()
            cx_now = ao[:, 0, 11].float()
            final_prog = torch.where(active, prog_now, final_prog)
            final_x0 = torch.where(active, cx_now, final_x0)
            done_seen |= just_done
            if done_seen.all():
                break

    env.close()
    # In full matches (start_mode=0), score purely by NidhoggZone KO + territorial advance (room progress & cam_x)
    if start_mode == 0:
        pos_score = final_prog * 3.0 + (final_x0 - 0.5)
        w0_mask = (tot_rew0 > 8.0) | ((~done_seen) & (pos_score > 0.08))
        w1_mask = (tot_rew0 < -8.0) | ((~done_seen) & (pos_score < -0.08))
        match_w0 = int(w0_mask.sum().item())
        match_w1 = int(w1_mask.sum().item())
    else:
        match_w0 = int((tot_rew0 > 0.05).sum().item())
        match_w1 = int((tot_rew0 < -0.05).sum().item())
    draws = max(0, num_envs - match_w0 - match_w1)
    score_wr = (match_w0 + 0.5 * draws) / num_envs
    kill_wr = kills0 / max(1, kills0 + kills1)
    return {
        "ko0": ko_wins0,
        "ko1": ko_wins1,
        "w0": match_w0,
        "w1": match_w1,
        "draws": draws,
        "score_wr": score_wr,
        "score_elo": _elo_from_wr(score_wr),
        "kills0": kills0,
        "kills1": kills1,
        "kill_wr": kill_wr,
        "kill_elo": _elo_from_wr(kill_wr),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default="checkpoints/latest.pt")
    ap.add_argument("--ref", type=str, default=None, help="Optional earlier checkpoint to measure head-to-head Elo gain")
    ap.add_argument("--map", type=str, default="castle", choices=["castle", "mines", "clouds", "sky", "wilds"])
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--start-mode", type=int, default=1)
    ap.add_argument("--max-ticks", type=int, default=0, help="Decision ticks (0=auto: 1800 for mode 0, 900 otherwise)")
    ap.add_argument("--deterministic", action="store_true", help="Evaluate policies with deterministic argmax")
    ap.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature (ignored if --deterministic)")
    ap.add_argument("--device", type=str, default="auto", help="auto (CUDA/ROCm/MPS/CPU), cuda, mps, or cpu")
    args = ap.parse_args()
    max_ticks = args.max_ticks if args.max_ticks > 0 else (1800 if args.start_mode == 0 else 900)

    dev = select_device(args.device)
    m_cur, upd, frames = load_policy(Path(args.checkpoint), dev)
    m_u0 = NidhoggActorCritic(
        m_cur.obs_actor_dim, m_cur.obs_critic_dim, m_cur.hidden_dim, arch_version=m_cur.arch_version
    ).to(dev).eval()

    mode_str = "DET" if args.deterministic else f"T={args.temperature:.2f}"
    print(
        f"=== FastNidhoggSim GPU Elo Eval [{args.map.upper()}] | V{m_cur.arch_version}({m_cur.obs_actor_dim}d/{m_cur.num_hx_layers}L) "
        f"AI upd={upd} ({frames/1e9:.2f}B frames) | {mode_str} | {args.num_envs} matches/opp ==="
    )
    matchups = [("Untrained u0", m_u0)]
    if args.ref and Path(args.ref).exists():
        m_ref, ref_u, _ = load_policy(Path(args.ref), dev)
        matchups.append((f"Ref V{m_ref.arch_version}u{ref_u}", m_ref))
    matchups += [("FencerBot", 0), ("ThrowerBot", 1), ("DivekickBot", 2), ("DisarmBot", 3)]

    for name, opp in matchups:
        r = eval_vs(
            m_cur, opp, dev, num_envs=args.num_envs, max_ticks=max_ticks,
            start_mode=args.start_mode, map_id=args.map,
            deterministic=args.deterministic, temperature=args.temperature,
        )
        ko_tot = r["ko0"] + r["ko1"]
        ko_str = f"{r['ko0']:3d}-{r['ko1']:3d} ({(r['ko0']/ko_tot*100):5.1f}%)" if ko_tot > 0 else "  0-  0 (  n/a)"
        print(
            f"vs {name:12s} | Score W-L-D: {r['w0']:3d}-{r['w1']:3d}-{r['draws']:2d} ({r['score_wr']*100:5.1f}%, Elo {r['score_elo']:+5.0f}) "
            f"| Nidhogg KOs: {ko_str} | Kills: {r['kills0']:5d}-{r['kills1']:5d} ({r['kill_wr']*100:5.1f}%, Kill-Elo {r['kill_elo']:+5.0f})"
        )


if __name__ == "__main__":
    main()
