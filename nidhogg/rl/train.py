"""Main Google Colab RTX PRO 6000 / Local GPU Self-Play Training Entrypoint.

Features:
  - 100% GPU-resident FastNidhoggSim + Asymmetric Recurrent Actor-Critic PPO + PFSP League
  - Authentic 8-year elite human neuro-motor limits (11-14f visual delay + 0-delay efference copy
    + 320x200 viewport + finger hold/repress/reversal biomechanics + motor jitter)
  - 3-stage Castle curriculum:
      Phase 0 (0 - 15%): Grounded Center Duels (rapid combat/spacing/disarm/throw mastery)
      Phase 1 (15 - 35%): Random Castle Rooms LeftB..RightB (pits, ledges, wall-jumps, room advance)
      Phase 2 (35 - 100%): Full 7-Screen Castle Matches (rCastleCenter faceoff -> NidhoggZone victory!)
  - Automatic checkpointing & resume (Google Drive compatible).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from nidhogg.sim.fast_sim import HumanLimitsConfig, select_device
from nidhogg.rl.env import NidhoggVecEnv
from nidhogg.rl.model import NidhoggActorCritic, RolloutStepRunner
from nidhogg.rl.ppo import PPOConfig, RecurrentRolloutBuffer, ppo_update
from nidhogg.rl.league import PFSPLeague, scripted_bot_actions


def train(
    num_envs: int = 8192,
    total_updates: int = 5000,
    schedule_total_updates: int = 0,
    frame_skip: int = 2,
    hidden_dim: int = 512,
    arch_version: int = 1,
    map_id: str = "castle",
    ckpt_prefix: str = "",
    lr: float = 3e-4,
    rollout_steps: int = 128,
    minibatches: int = 8,
    epochs: int = 4,
    target_kl: float | None = None,
    save_dir: str = "checkpoints",
    resume_path: str | None = None,
    device_str: str = "cuda",
    human_limits: bool = True,
    use_compile: bool = False,
    seed: int = 42,
) -> None:
    sched_total = schedule_total_updates if schedule_total_updates > 0 else total_updates
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = select_device(device_str)
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    limits = HumanLimitsConfig() if human_limits else HumanLimitsConfig.god_live_parity()
    ppo_cfg = PPOConfig(
        rollout_steps=rollout_steps, minibatches=minibatches, epochs=epochs, lr=lr, target_kl=target_kl,
    )
    use_amp = ppo_cfg.use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_amp else torch.float32

    # Split environments (100% 50/50 Yellow/Orange side-balanced & CONTIGUOUSLY GROUPED!):
    #   [0 .. n_sp)                  : Symmetric Self-Play (both P0 & P1 learn)
    #   [n_sp .. i_py1)              : PFSP-Y (P0 learns, P1 = PFSP)
    #   [i_py1 .. i_by1)             : Bot-Y  (P0 learns, P1 = Bot)
    #   --> Contiguous Yellow-learner block: [0 .. n_y_learn) where n_y_learn = i_by1
    #   [i_by1 .. i_po1)             : PFSP-O (P1 learns, P0 = PFSP)
    #   [i_po1 .. num_envs)          : Bot-O  (P1 learns, P0 = Bot)
    #   --> Contiguous Orange-learner block: [n_y_learn .. num_envs) + SP-P1 [0 .. n_sp)
    n_sp = (num_envs // 2)
    n_pfsp = int(num_envs * 0.35)
    n_bot = num_envs - n_sp - n_pfsp
    n_pfsp_y = n_pfsp // 2
    n_pfsp_o = n_pfsp - n_pfsp_y
    n_bot_y = n_bot // 2
    n_bot_o = n_bot - n_bot_y
    i_py0, i_py1 = n_sp, n_sp + n_pfsp_y
    i_by0, i_by1 = i_py1, i_py1 + n_bot_y
    n_y_learn = i_by1
    i_po0, i_po1 = n_y_learn, n_y_learn + n_pfsp_o
    i_bo0, i_bo1 = i_po1, num_envs
    learner_B = 2 * n_sp + n_pfsp + n_bot

    prefix = ckpt_prefix.strip() if ckpt_prefix.strip() else f"nidhogg_{map_id}"
    obs_actor_dim = 216 if arch_version >= 2 else 184

    def make_env(start_mode: int, max_steps: int) -> NidhoggVecEnv:
        return NidhoggVecEnv(
            num_envs=num_envs,
            device=str(device),
            start_mode=start_mode,
            max_steps=max_steps,
            frame_skip=frame_skip,
            limits=limits,
            obs_dtype=amp_dtype,
            map_id=map_id,
        )

    cur_phase = 0
    env = make_env(start_mode=1, max_steps=1800)  # Phase 0: fast grounded duels (30s)
    actor_obs, critic_obs = env.reset(seed=seed)

    model = NidhoggActorCritic(
        obs_actor_dim, env.obs_critic_dim, hidden_dim=hidden_dim, arch_version=arch_version
    ).to(device)
    num_hx_layers = model.num_hx_layers
    try:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, eps=1e-5, weight_decay=1e-4, fused=(device.type == "cuda")
        )
    except Exception:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, eps=1e-5, weight_decay=1e-4)
    league = PFSPLeague(max_pool_size=32)

    start_update = 0
    global_sim_frames = 0
    if resume_path and Path(resume_path).exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_update = int(ckpt.get("update", 0))
        global_sim_frames = int(ckpt.get("global_sim_frames", 0))
        print(f"[Train] Resumed from {resume_path} at update {start_update} ({global_sim_frames/1e6:.1f}M frames)")
        # Pre-seed PFSP historical league from saved milestone checkpoints in save_dir!
        hist_files = sorted(save_path.glob(f"{prefix}_u*.pt"))
        if hist_files:
            stride = max(1, len(hist_files) // 16)
            seeded = 0
            tmp_m = NidhoggActorCritic(
                obs_actor_dim, env.obs_critic_dim, hidden_dim=hidden_dim, arch_version=arch_version
            ).to(device)
            for hf in hist_files[::stride]:
                try:
                    hc = torch.load(hf, map_location=device, weights_only=False)
                    hu = int(hc.get("update", 0))
                    if 0 < hu < start_update:
                        tmp_m.load_state_dict(hc["model"])
                        league.add_snapshot(tmp_m, step_num=hu, use_bf16=use_amp)
                        seeded += 1
                except Exception:
                    pass
            del tmp_m
            if seeded > 0:
                print(f"[PFSP] Pre-seeded league with {seeded} historical checkpoints from {save_path}")

    compiled_ok = model.enable_compile(mode="default") if use_compile else False
    model.flatten_parameters()
    league.add_snapshot(model, step_num=start_update, use_bf16=use_amp)

    # Pure-bf16 native CUDAGraph rollout engines (3.3x-7.0x faster rollout on Windows & H100!)
    learner_runner = RolloutStepRunner(
        model, learner_B, device, dtype=amp_dtype, need_critic=True, need_logp=True, need_entropy=False, use_graph=True
    )
    pfsp_runner = RolloutStepRunner(
        model, n_pfsp, device, dtype=amp_dtype, need_critic=False, need_logp=False, need_entropy=False, use_graph=True
    )
    last_pfsp_opp = None

    buf = RecurrentRolloutBuffer(
        T=rollout_steps, B=learner_B,
        obs_actor_dim=obs_actor_dim, obs_critic_dim=env.obs_critic_dim,
        hidden_dim=hidden_dim, device=device, obs_dtype=amp_dtype,
        num_hx_layers=num_hx_layers,
    )

    hx_learner = model.init_hidden(learner_B, device, dtype=amp_dtype)
    hx_pfsp = pfsp_runner.init_hidden(n_pfsp)
    prev_done = torch.zeros(num_envs, dtype=torch.float32, device=device)

    # Pre-allocated persistent scratch tensors for zero-allocation rollout steps
    factored_actions = torch.empty((num_envs, 2, 4), dtype=torch.long, device=device)
    done_learner = torch.empty((learner_B,), dtype=torch.float32, device=device)
    done_pfsp = torch.empty((n_pfsp,), dtype=torch.float32, device=device)
    keep_learner = torch.empty((1, learner_B, 1), dtype=amp_dtype, device=device)
    keep_pfsp = torch.empty((1, n_pfsp, 1), dtype=amp_dtype, device=device)
    boot_ao = torch.empty((learner_B, obs_actor_dim), dtype=amp_dtype, device=device)
    boot_co = torch.empty((learner_B, env.obs_critic_dim), dtype=amp_dtype, device=device)
    pfsp_ao_buf = torch.empty((n_pfsp, obs_actor_dim), dtype=amp_dtype, device=device)
    bot_ao_buf = torch.empty((n_bot, env.obs_actor_dim), dtype=amp_dtype, device=device)
    ep_dones_all = torch.empty((rollout_steps, num_envs), dtype=torch.uint8, device=device)
    ep_wins_all = torch.empty((rollout_steps, num_envs), dtype=torch.uint8, device=device)

    print(
        f"[FastNidhoggSim:{map_id}] Training V{arch_version} on {device} | envs={num_envs} "
        f"(SP={n_sp}, PFSP={n_pfsp}[50/50], 6-Bots={n_bot}[50/50]) | obs={obs_actor_dim}/{num_hx_layers}L "
        f"| human_limits={human_limits} | frame_skip={frame_skip} | mb={minibatches} ep={epochs} tkl={target_kl} "
        f"| bf16={use_amp} | compile={compiled_ok} | graph={learner_runner.graphed}"
    )

    t_start = time.perf_counter()

    for upd in range(start_update, total_updates):
        # 3-Stage Curriculum Transition
        frac = upd / max(1, sched_total)
        target_phase = 0 if frac < 0.15 else (1 if frac < 0.35 else 2)
        if target_phase != cur_phase:
            cur_phase = target_phase
            env.close()
            if cur_phase == 1:
                print(f"[Curriculum] Switching to Phase 1 (Random {map_id} rooms LeftB..RightB, 60s)")
                env = make_env(start_mode=2, max_steps=3600)
            else:
                print(f"[Curriculum] Switching to Phase 2 (Full {map_id} Match start_mode=4, 120s)")
                env = make_env(start_mode=4, max_steps=7200)
            actor_obs, critic_obs = env.reset(seed=seed + upd * 31)
            hx_learner.zero_()
            hx_pfsp.zero_()
            prev_done.zero_()

        # Anneal LR, entropy, and Phase 2 sparse-reward shaping (pure +/-10 win optimization in endgame!)
        lr_now = lr * max(0.15, 1.0 - 0.85 * frac)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        if frac < 0.35:
            ent_now = ppo_cfg.ent_coef * (1.0 - 0.45 * (frac / 0.35))  # 0.015 -> 0.00825 across Phase 0-1
            gamma_now = ppo_cfg.gamma
            combat_scale = 1.0
            room_scale = 1.0
        elif frac < 0.50:
            p2a = (frac - 0.35) / 0.15  # 0.0 at u3500 -> 1.0 at u5000
            ent_now = 0.00825 * (1.0 - p2a) + 0.0030 * p2a
            gamma_now = ppo_cfg.gamma + (0.996 - ppo_cfg.gamma) * p2a
            combat_scale = max(0.0, 1.0 - p2a)
            room_scale = 1.0 - 0.75 * p2a
        else:
            # Endgame (u5000..u10000): combat shaping = 0.0, sharp entropy decay (0.0030 -> 0.0005)
            # prevents sparse-reward entropy blowup and locks in razor-sharp superhuman winning lines!
            p2b = min(1.0, (frac - 0.50) / 0.45)  # 0.0 at u5000 -> 1.0 at u9500
            ent_now = 0.0030 * (1.0 - p2b) + 0.0005 * p2b
            gamma_now = 0.996 + (0.997 - 0.996) * min(1.0, (frac - 0.50) / 0.25)
            combat_scale = 0.0
            if frac < 0.75:
                room_scale = 0.25 - 0.20 * ((frac - 0.50) / 0.25)  # 0.25 -> 0.05 over u5000..u7500
            else:
                room_scale = max(0.0, 0.05 * (1.0 - (frac - 0.75) / 0.10))  # 0.05 -> 0.00 by u8500 (pure sparse u8500..u10000!)
        # Preserve exact real-time credit-assignment & per-second entropy budget when running true 60 Hz (frame_skip=1)!
        if frame_skip != 2:
            gamma_now = gamma_now ** (frame_skip / 2.0)
            ent_now = ent_now * (frame_skip / 2.0)
        env.set_reward_scales(combat_scale, room_scale)

        pfsp_opp = league.sample_member() or league.members[0]
        if pfsp_opp is not last_pfsp_opp:
            pfsp_runner.sync_from(pfsp_opp.model)
            hx_pfsp.zero_()
            last_pfsp_opp = pfsp_opp

        # Snapshot initial hidden states for chunked BPTT & sync graphed bf16 runner!
        buf.init_hx.copy_(hx_learner)
        learner_runner.sync_from(model)

        t_roll = time.perf_counter()
        model.eval()
        with torch.no_grad():
            full_obs = (obs_actor_dim == env.obs_actor_dim)
            for t in range(rollout_steps):
                # Reset hidden states (zero temp allocations!)
                done_learner[:num_envs].copy_(prev_done)
                done_learner[num_envs:].copy_(prev_done[:n_sp])
                buf.dones[t].copy_(done_learner)
                done_pfsp[:n_pfsp_y].copy_(prev_done[i_py0:i_py1])
                done_pfsp[n_pfsp_y:].copy_(prev_done[i_po0:i_po1])

                torch.sub(1.0, done_learner, out=done_learner)
                keep_learner.view(-1).copy_(done_learner)
                hx_learner.mul_(keep_learner)
                torch.sub(1.0, done_pfsp, out=done_pfsp)
                keep_pfsp.view(-1).copy_(done_pfsp)
                hx_pfsp.mul_(keep_pfsp)

                # Contiguous 3-copy 50/50 Yellow/Orange learner observation gather!
                ao_t = buf.actor_obs[t]
                co_t = buf.critic_obs[t]
                if full_obs:
                    ao_t[:n_y_learn].copy_(actor_obs[:n_y_learn, 0])
                    ao_t[n_y_learn:num_envs].copy_(actor_obs[n_y_learn:, 1])
                    ao_t[num_envs:].copy_(actor_obs[:n_sp, 1])
                    pfsp_ao_buf[:n_pfsp_y].copy_(actor_obs[i_py0:i_py1, 1])
                    pfsp_ao_buf[n_pfsp_y:].copy_(actor_obs[i_po0:i_po1, 0])
                else:
                    ao_t[:n_y_learn].copy_(actor_obs[:n_y_learn, 0, :obs_actor_dim])
                    ao_t[n_y_learn:num_envs].copy_(actor_obs[n_y_learn:, 1, :obs_actor_dim])
                    ao_t[num_envs:].copy_(actor_obs[:n_sp, 1, :obs_actor_dim])
                    pfsp_ao_buf[:n_pfsp_y].copy_(actor_obs[i_py0:i_py1, 1, :obs_actor_dim])
                    pfsp_ao_buf[n_pfsp_y:].copy_(actor_obs[i_po0:i_po1, 0, :obs_actor_dim])

                co_t[:n_y_learn].copy_(critic_obs[:n_y_learn, 0])
                co_t[n_y_learn:num_envs].copy_(critic_obs[n_y_learn:, 1])
                co_t[num_envs:].copy_(critic_obs[:n_sp, 1])

                # Pure-bf16 CUDAGraph forward passes!
                a_all, lp_all, _, v_all, _ = learner_runner.step(ao_t, co_t, hx_learner, out_hx=hx_learner)
                a_pfsp, _, _, _, _ = pfsp_runner.step(pfsp_ao_buf, None, hx_pfsp, out_hx=hx_pfsp)
                # All 6 scripted bot archetypes (half Orange, half Yellow!)
                bot_ao_buf[:n_bot_y].copy_(actor_obs[i_by0:i_by1, 1])
                bot_ao_buf[n_bot_y:].copy_(actor_obs[i_bo0:i_bo1, 0])
                arch_id = (upd + t // 32) % 6
                a_bot = scripted_bot_actions(bot_ao_buf, upd * rollout_steps + t, archetype=arch_id)

                # Contiguous scatter into [N, 2, 4] factored action tensor!
                factored_actions[:n_y_learn, 0].copy_(a_all[:n_y_learn])
                factored_actions[:n_sp, 1].copy_(a_all[num_envs:])
                factored_actions[i_py0:i_py1, 1].copy_(a_pfsp[:n_pfsp_y])
                factored_actions[i_by0:i_by1, 1].copy_(a_bot[:n_bot_y])
                factored_actions[i_po0:i_po1, 0].copy_(a_pfsp[n_pfsp_y:])
                factored_actions[i_bo0:i_bo1, 0].copy_(a_bot[n_bot_y:])
                factored_actions[n_y_learn:num_envs, 1].copy_(a_all[n_y_learn:num_envs])

                buf.actions[t].copy_(a_all)
                buf.logprobs[t].copy_(lp_all)
                buf.values[t].copy_(v_all)

                actor_obs, critic_obs, rewards, dones_u8, winners = env.step(factored_actions, auto_reset=True)
                global_sim_frames += num_envs * frame_skip

                buf.rewards[t, :n_y_learn].copy_(rewards[:n_y_learn, 0])
                buf.rewards[t, n_y_learn:num_envs].copy_(rewards[n_y_learn:, 1])
                buf.rewards[t, num_envs:].copy_(rewards[:n_sp, 1])
                prev_done.copy_(dones_u8)
                ep_dones_all[t].copy_(dones_u8)
                ep_wins_all[t].copy_(winners)

            # Bootstrap final value for GAE (contiguous 3-copy gather!)
            done_learner[:num_envs].copy_(prev_done)
            done_learner[num_envs:].copy_(prev_done[:n_sp])
            if full_obs:
                boot_ao[:n_y_learn].copy_(actor_obs[:n_y_learn, 0])
                boot_ao[n_y_learn:num_envs].copy_(actor_obs[n_y_learn:, 1])
                boot_ao[num_envs:].copy_(actor_obs[:n_sp, 1])
            else:
                boot_ao[:n_y_learn].copy_(actor_obs[:n_y_learn, 0, :obs_actor_dim])
                boot_ao[n_y_learn:num_envs].copy_(actor_obs[n_y_learn:, 1, :obs_actor_dim])
                boot_ao[num_envs:].copy_(actor_obs[:n_sp, 1, :obs_actor_dim])
            boot_co[:n_y_learn].copy_(critic_obs[:n_y_learn, 0])
            boot_co[n_y_learn:num_envs].copy_(critic_obs[n_y_learn:, 1])
            boot_co[num_envs:].copy_(critic_obs[:n_sp, 1])
            keep_learner.view(-1).copy_(1.0 - done_learner)
            _, _, _, next_v, _ = learner_runner.step(boot_ao, boot_co, hx_learner * keep_learner)
            # Exact fp32 GAE
            buf.compute_gae(next_v, done_learner, gamma_now, ppo_cfg.gae_lambda)

            # Vectorized end-of-rollout winrate tally (6 ops total instead of 1,280 per-step reductions!)
            d_pf_y = ep_dones_all[:, i_py0:i_py1] > 0
            d_pf_o = ep_dones_all[:, i_po0:i_po1] > 0
            pfsp_games_t = d_pf_y.sum() + d_pf_o.sum()
            pfsp_wins_t = ((ep_wins_all[:, i_py0:i_py1] == 1) & d_pf_y).sum() + ((ep_wins_all[:, i_po0:i_po1] == 2) & d_pf_o).sum()
            d_bt_y = ep_dones_all[:, i_by0:i_by1] > 0
            d_bt_o = ep_dones_all[:, i_bo0:i_bo1] > 0
            bot_games_t = d_bt_y.sum() + d_bt_o.sum()
            bot_wins_t = ((ep_wins_all[:, i_by0:i_by1] == 1) & d_bt_y).sum() + ((ep_wins_all[:, i_bo0:i_bo1] == 2) & d_bt_o).sum()
            ep_wins_y_t = (ep_wins_all == 1).sum()
            ep_wins_o_t = (ep_wins_all == 2).sum()

        # Single batched 6-scalar GPU->CPU readback per update
        pfsp_games, pfsp_wins, bot_games, bot_wins, ep_wins_y, ep_wins_o = torch.stack(
            [pfsp_games_t, pfsp_wins_t, bot_games_t, bot_wins_t, ep_wins_y_t, ep_wins_o_t]
        ).tolist()
        pfsp_games, pfsp_wins = float(pfsp_games), float(pfsp_wins)
        bot_games, bot_wins = float(bot_games), float(bot_wins)
        ep_wins_y, ep_wins_o = int(ep_wins_y), int(ep_wins_o)

        league.record_outcome(pfsp_opp, pfsp_wins, pfsp_games)
        t_ppo = time.perf_counter()
        stats = ppo_update(model, optimizer, buf, ppo_cfg, ent_coef=ent_now)
        t_end = time.perf_counter()

        if (upd + 1) % 25 == 0:
            league.add_snapshot(model, step_num=upd + 1, use_bf16=use_amp)

        if (upd + 1) % 10 == 0 or upd == start_update:
            sim_fps = (num_envs * rollout_steps * frame_skip) / max(1e-6, t_ppo - t_roll)
            tot_fps = (num_envs * rollout_steps * frame_skip) / max(1e-6, t_end - t_roll)
            bot_wr = (bot_wins / bot_games) if bot_games > 0 else float("nan")
            pfsp_wr = (pfsp_wins / pfsp_games) if pfsp_games > 0 else float("nan")
            elapsed = t_end - t_start
            print(
                f"upd={upd+1:5d}/{total_updates} | phase={cur_phase} | frames={global_sim_frames/1e6:7.1f}M "
                f"| simFPS={sim_fps/1e6:5.2f}M totFPS={tot_fps/1e6:5.2f}M "
                f"| pg={stats['pg_loss']:+.3f} vf={stats['vf_loss']:.3f} ent={stats['entropy']:.2f} kl={stats['approx_kl']:.4f} "
                f"| sh=({combat_scale:.2f},{room_scale:.2f}) wr_bot={bot_wr:.2f} wr_pfsp={pfsp_wr:.2f} (Y:{ep_wins_y}/O:{ep_wins_o}) | {elapsed:.0f}s"
            )

        if (upd + 1) % 100 == 0 or (upd + 1) == total_updates:
            ckpt_file = save_path / f"{prefix}_u{upd+1:05d}.pt"
            payload = {
                "update": upd + 1,
                "global_sim_frames": global_sim_frames,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "limits": limits.__dict__,
                "human_limits": human_limits,
                "frame_skip": frame_skip,
                "hidden_dim": hidden_dim,
                "arch_version": arch_version,
                "obs_actor_dim": obs_actor_dim,
                "obs_critic_dim": env.obs_critic_dim,
                "map": map_id,
            }
            torch.save(payload, ckpt_file)
            torch.save(payload, save_path / f"{prefix}_latest.pt")
            if prefix == "nidhogg_castle" and human_limits:
                torch.save(payload, save_path / "latest.pt")

    env.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, default=8192)
    ap.add_argument("--updates", type=int, default=5000)
    ap.add_argument("--schedule-total-updates", type=int, default=0)
    ap.add_argument("--frame-skip", type=int, default=2)
    ap.add_argument("--hidden-dim", type=int, default=512)
    ap.add_argument("--arch-version", type=int, default=1, help="1=V1(184/1L), 2=V2(216/2L)")
    ap.add_argument("--map", type=str, default="castle", choices=["castle", "mines", "clouds", "wilds", "cemetery"])
    ap.add_argument("--ckpt-prefix", type=str, default="")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--rollout-steps", type=int, default=128)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--target-kl", type=float, default=0.020)
    ap.add_argument("--save-dir", type=str, default="checkpoints")
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--device", type=str, default="auto", help="auto (CUDA/ROCm/MPS/CPU), cuda, mps, or cpu")
    ap.add_argument("--no-human-limits", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    tkl = args.target_kl if args.target_kl > 0.0 else None
    train(
        num_envs=args.num_envs,
        total_updates=args.updates,
        schedule_total_updates=args.schedule_total_updates,
        frame_skip=args.frame_skip,
        hidden_dim=args.hidden_dim,
        arch_version=args.arch_version,
        map_id=args.map,
        ckpt_prefix=args.ckpt_prefix,
        lr=args.lr,
        rollout_steps=args.rollout_steps,
        minibatches=args.minibatches,
        epochs=args.epochs,
        target_kl=tkl,
        save_dir=args.save_dir,
        resume_path=args.resume,
        device_str=args.device,
        human_limits=not args.no_human_limits,
        use_compile=args.compile,
        seed=args.seed,
    )
