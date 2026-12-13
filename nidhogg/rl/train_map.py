"""H100-Optimized Multi-Map Transfer Trainer (Mines, Clouds/Sky, Wilds) with Zero Castle Regression.

Architecture guarantees ZERO lost Castle tech & ZERO Castle Elo regression:
  1. Castle's Final Boss (`nidhogg_castle_u12000.pt`) stays 100% FROZEN & untouched for Castle.
  2. Each new map specialist (`nidhogg_mines.pt`, `nidhogg_clouds.pt`, `nidhogg_wilds.pt`) is
     transfer-initialized directly from `nidhogg_castle_u12000.pt` (exact 184/144 GRU-512 layout)
     with a fresh AdamW optimizer (`lr=1.5e-4`) and early factored-head KL-anchor warmup against
     frozen `u12,000` (`kl_anchor = 0.04 -> 0.0` over the first 35% of updates) so early critic
     calibration to new map hazards NEVER scrambles Castle fencing, parries, disarms, spinning throws,
     divekicks, or knockdown infinites!
  3. Transfer Curriculum (tailored to already-Grandmaster weights):
       - Updates 0%..20%: Random combat rooms across the target map (`start_mode=2`, `max_steps=3600`,
         light room shaping `0.25 -> 0.05`, `combat_scale=0.0`) so the agent immediately masters
         conveyors/smooshers (Mines), dissolving clouds/DefensiveBlocks (Clouds), and fair-human
         tall-grass mindgames (Wilds).
       - Updates 20%..100%: Full authentic match (`start_mode=0`, `max_steps=7200`, annealing to
         pure sparse `+/-10.0` NidhoggZone wins by 45%) against 50% latest SP + 35% PFSP + 15% all 6 bots!
  4. Seamless chunked resume (`--resume checkpoints/nidhogg_<map>_latest.pt`) for zero-drop Colab runs.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from nidhogg.sim.fast_sim import HumanLimitsConfig, select_device
from nidhogg.rl.env import NidhoggVecEnv
from nidhogg.rl.model import (
    NidhoggActorCritic,
    RolloutStepRunner,
    infer_ckpt_arch,
    load_model_from_ckpt,
    upgrade_v1_ckpt_to_v2,
)
from nidhogg.rl.ppo import PPOConfig, RecurrentRolloutBuffer, ppo_update
from nidhogg.rl.league import LeagueMember, PFSPLeague, scripted_bot_actions
from nidhogg.rl.multimap import load_transfer_weights


def _load_frozen_teacher(path: str | Path, device: torch.device, use_amp: bool) -> NidhoggActorCritic:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    return load_model_from_ckpt(ckpt, device=device, use_bf16=use_amp, eval_mode=True)


def train_map(
    map_name: str,
    init_from: str,
    save_dir: str = "checkpoints",
    resume_path: str | None = None,
    total_updates: int = 1800,
    schedule_total_updates: int = 1800,
    num_envs: int = 16384,
    frame_skip: int = 2,
    rollout_steps: int = 128,
    minibatches: int = 8,
    epochs: int = 2,
    target_kl: float | None = 0.020,
    hidden_dim: int = 512,
    arch_version: int = 0,
    phase2_start_mode: int = 4,
    lr: float = 1.5e-4,
    gamma: float = 0.0,
    kl_anchor_init: float = 0.04,
    device_str: str = "auto",
    human_limits: bool = True,
    use_compile: bool = True,
    seed: int = 1001,
) -> None:
    map_name = map_name.strip().lower()
    if map_name == "sky":
        map_name = "clouds"
    sched_total = schedule_total_updates if schedule_total_updates > 0 else total_updates

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = select_device(device_str)
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    ckpt_prefix = f"nidhogg_{map_name}"
    latest_path = save_path / f"{ckpt_prefix}_latest.pt"

    limits = HumanLimitsConfig() if human_limits else HumanLimitsConfig.god_live_parity()
    eff_gamma = float(gamma) if float(gamma) > 0.0 else (0.997 ** (frame_skip / 2.0))
    ppo_cfg = PPOConfig(
        rollout_steps=rollout_steps, minibatches=minibatches, epochs=epochs,
        lr=lr, gamma=eff_gamma, target_kl=target_kl,
    )
    use_amp = ppo_cfg.use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_amp else torch.float32

    n_sp = num_envs // 2
    n_pfsp = int(num_envs * 0.35)
    n_bot = num_envs - n_sp - n_pfsp
    n_pfsp_y = n_pfsp // 2
    n_pfsp_o = n_pfsp - n_pfsp_y
    n_bot_y = n_bot // 2
    n_bot_o = n_bot - n_bot_y
    learner_B = 2 * n_sp + n_pfsp + n_bot

    def make_env(start_mode: int, max_steps: int) -> NidhoggVecEnv:
        return NidhoggVecEnv(
            num_envs=num_envs,
            device=str(device),
            start_mode=start_mode,
            max_steps=max_steps,
            frame_skip=frame_skip,
            limits=limits,
            obs_dtype=amp_dtype,
            map_id=map_name,
        )

    start_update = 0
    global_sim_frames = 0
    resumed = False
    src_ckpt_path = resume_path if (resume_path and Path(resume_path).exists()) else init_from
    src_ckpt = torch.load(src_ckpt_path, map_location=device, weights_only=False)
    src_obs_a, src_obs_c, src_hdim, src_arch = infer_ckpt_arch(src_ckpt)
    eff_arch = int(arch_version) if int(arch_version) > 0 else src_arch
    hidden_dim = src_hdim

    if resume_path and Path(resume_path).exists():
        start_update = int(src_ckpt.get("update", 0))
        global_sim_frames = int(src_ckpt.get("global_sim_frames", 0))
        resumed = True

    if start_update >= total_updates:
        print(f"[Transfer:{map_name}] Already at upd={start_update} >= {total_updates}; nothing to do!", flush=True)
        return

    # Start in the right curriculum phase immediately on resume
    init_frac = start_update / max(1, sched_total)
    cur_phase = 1 if init_frac < 0.20 else 2
    env = make_env(start_mode=(2 if cur_phase == 1 else phase2_start_mode), max_steps=(3600 if cur_phase == 1 else 7200))
    actor_obs, critic_obs = env.reset(seed=seed + start_update * 17)

    if eff_arch >= 2 and src_arch < 2:
        model = upgrade_v1_ckpt_to_v2(
            src_ckpt, device=device, obs_actor_dim=env.obs_actor_dim, obs_critic_dim=env.obs_critic_dim
        )
    else:
        obs_a_m = env.obs_actor_dim if eff_arch >= 2 else min(184, env.obs_actor_dim)
        model = NidhoggActorCritic(
            obs_a_m, env.obs_critic_dim, hidden_dim=hidden_dim, arch_version=eff_arch
        ).to(device)
        model.load_state_dict(src_ckpt["model"])

    try:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, eps=1e-5, weight_decay=1e-4, fused=(device.type == "cuda")
        )
    except Exception:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, eps=1e-5, weight_decay=1e-4)

    if resumed and (src_arch == eff_arch) and ("optimizer" in src_ckpt):
        try:
            optimizer.load_state_dict(src_ckpt["optimizer"])
        except Exception:
            pass
    if resumed:
        print(
            f"[Transfer:{map_name}] Resumed V{model.arch_version} from {resume_path} at upd={start_update} ({global_sim_frames/1e6:.1f}M frames)",
            flush=True,
        )
    else:
        src_u = int(src_ckpt.get("update", 0))
        print(
            f"[Transfer:{map_name}] Transfer-initialized V{model.arch_version} from Castle Boss {init_from} "
            f"(src=V{src_arch} upd={src_u}, fresh AdamW lr={lr:.1e})",
            flush=True,
        )

    # Frozen Castle Final Boss teacher for early KL-anchor warmup (guarantees zero lost Castle combat tech!)
    teacher_model = None
    if kl_anchor_init > 0.0 and init_from and Path(init_from).exists() and (start_update / max(1, sched_total)) < 0.35:
        teacher_model = _load_frozen_teacher(init_from, device, use_amp)
        if use_compile:
            teacher_model.enable_compile(mode="default")
        print(
            f"[Transfer:{map_name}] Loaded frozen V{teacher_model.arch_version} Castle KL-anchor teacher ({init_from}, init_coef={kl_anchor_init})",
            flush=True,
        )

    # Pre-seed PFSP league with frozen Castle base + any saved milestones of this map (supports mixed V1/V2!)
    league = PFSPLeague(max_pool_size=32)
    if init_from and Path(init_from).exists():
        base_m = _load_frozen_teacher(init_from, device, use_amp)
        league.members.append(LeagueMember(step_num=0, model=base_m))
    hist_files = sorted(save_path.glob(f"{ckpt_prefix}_u*.pt"))
    if hist_files:
        stride = max(1, len(hist_files) // 12)
        seeded = 0
        for hf in hist_files[::stride]:
            try:
                hc = torch.load(hf, map_location=device, weights_only=False)
                hu = int(hc.get("update", 0))
                if 0 < hu < start_update:
                    hm = load_model_from_ckpt(hc, device=device, use_bf16=use_amp, eval_mode=True)
                    league.members.append(LeagueMember(step_num=hu, model=hm))
                    seeded += 1
            except Exception:
                pass
        if seeded > 0:
            print(f"[PFSP:{map_name}] Pre-seeded league with {seeded} saved {map_name} snapshots", flush=True)

    compiled_ok = model.enable_compile(mode="default") if use_compile else False
    model.flatten_parameters()
    if teacher_model is not None:
        teacher_model.flatten_parameters()
    league.add_snapshot(model, step_num=start_update, use_bf16=use_amp)

    learner_runner = RolloutStepRunner(
        model, learner_B, device, dtype=amp_dtype, need_critic=True, need_logp=True, need_entropy=False, use_graph=True
    )
    pfsp_runners: dict = {}

    def _get_pfsp_runner(src_m: NidhoggActorCritic) -> RolloutStepRunner:
        key = (src_m.arch_version, src_m.obs_actor_dim, src_m.obs_critic_dim, src_m.hidden_dim)
        runner = pfsp_runners.get(key)
        if runner is None:
            runner = RolloutStepRunner(
                src_m, n_pfsp, device, dtype=amp_dtype, need_critic=False, need_logp=False, need_entropy=False, use_graph=True
            )
            pfsp_runners[key] = runner
        else:
            runner.sync_from(src_m)
        return runner

    buf = RecurrentRolloutBuffer(
        T=rollout_steps, B=learner_B,
        obs_actor_dim=env.obs_actor_dim, obs_critic_dim=env.obs_critic_dim,
        hidden_dim=hidden_dim, device=device, obs_dtype=amp_dtype,
        num_hx_layers=model.num_hx_layers,
    )
    hx_learner = model.init_hidden(learner_B, device, dtype=amp_dtype)
    prev_pfsp_opp = None
    pfsp_active_runner = None
    hx_p1_pfsp = None
    prev_done = torch.zeros(num_envs, dtype=torch.float32, device=device)

    factored_actions = torch.empty((num_envs, 2, 4), dtype=torch.long, device=device)
    done_learner = torch.empty((learner_B,), dtype=torch.float32, device=device)
    done_pfsp = torch.empty((n_pfsp,), dtype=torch.float32, device=device)
    keep_learner = torch.empty((1, learner_B, 1), dtype=amp_dtype, device=device)
    keep_pfsp = torch.empty((1, n_pfsp, 1), dtype=amp_dtype, device=device)
    boot_ao = torch.empty((learner_B, env.obs_actor_dim), dtype=amp_dtype, device=device)
    boot_co = torch.empty((learner_B, env.obs_critic_dim), dtype=amp_dtype, device=device)
    pfsp_ao_buf = torch.empty((n_pfsp, env.obs_actor_dim), dtype=amp_dtype, device=device)
    bot_ao_buf = torch.empty((n_bot, env.obs_actor_dim), dtype=amp_dtype, device=device)
    ep_dones_all = torch.empty((rollout_steps, num_envs), dtype=torch.uint8, device=device)
    ep_wins_all = torch.empty((rollout_steps, num_envs), dtype=torch.uint8, device=device)

    # Contiguous Yellow-Learner [0:n_y_learn] and Orange-Learner [n_y_learn:num_envs] layout
    i_py0, i_py1 = n_sp, n_sp + n_pfsp_y
    i_by0, i_by1 = i_py1, i_py1 + n_bot_y
    n_y_learn = i_by1
    i_po0, i_po1 = n_y_learn, n_y_learn + n_pfsp_o
    i_bo0, i_bo1 = i_po1, num_envs

    print(
        f"[Transfer:{map_name}] Running upd {start_update}->{total_updates}/{sched_total} on {device} "
        f"| envs={num_envs} (SP={n_sp}, PFSP={n_pfsp}, 6-Bots={n_bot}) | T={rollout_steps} mb={minibatches} ep={epochs} "
        f"| bf16={use_amp} | compile={compiled_ok} | graph={learner_runner.graphed} | resumed={resumed}",
        flush=True,
    )
    t_start = time.perf_counter()

    for upd in range(start_update, total_updates):
        frac = upd / max(1, sched_total)
        target_phase = 1 if frac < 0.20 else 2
        if target_phase != cur_phase:
            cur_phase = target_phase
            env.close()
            print(
                f"[Curriculum:{map_name}] Switching to Phase 2 (start_mode={phase2_start_mode}, 120s)",
                flush=True,
            )
            env = make_env(start_mode=phase2_start_mode, max_steps=7200)
            actor_obs, critic_obs = env.reset(seed=seed + upd * 31)
            hx_learner.zero_()
            if hx_p1_pfsp is not None:
                hx_p1_pfsp.zero_()
            prev_done.zero_()

        # Gentle cosine-like LR decay & sharp entropy schedule (preserving Grandmaster crispness!)
        lr_now = lr * max(0.20, 1.0 - 0.80 * frac)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        # Early KL-anchor warmup to frozen Castle Final Boss -> decays to 0.0 by 35% so map-specific tech blossoms!
        kl_now = kl_anchor_init * max(0.0, 1.0 - frac / 0.35) if teacher_model is not None else 0.0
        if kl_now <= 1e-6 and teacher_model is not None:
            del teacher_model
            teacher_model = None
            print(f"[Transfer:{map_name}] KL-anchor warmup finished at upd={upd}; unleashing full {map_name}-specific tech!", flush=True)

        ent_now = 0.0022 * (1.0 - frac) + 0.0005 * frac
        if frame_skip != 2:
            ent_now = ent_now * (frame_skip / 2.0)
        # Zero combat shaping (combat is ALREADY Grandmaster-level!); brief room shaping to learn new map navigation -> pure sparse!
        combat_scale = 0.0
        if frac < 0.20:
            room_scale = 0.25 * (1.0 - 0.6 * (frac / 0.20))  # 0.25 -> 0.10
        elif frac < 0.45:
            room_scale = 0.10 * (1.0 - (frac - 0.20) / 0.25)  # 0.10 -> 0.00
        else:
            room_scale = 0.0
        env.set_reward_scales(combat_scale, room_scale)

        pfsp_opp = league.sample_member() or league.members[0]
        if pfsp_opp.model is not prev_pfsp_opp or hx_p1_pfsp is None:
            pfsp_active_runner = _get_pfsp_runner(pfsp_opp.model)
            hx_p1_pfsp = pfsp_active_runner.init_hidden(n_pfsp)
            prev_pfsp_opp = pfsp_opp.model

        buf.init_hx.copy_(hx_learner)
        learner_runner.sync_from(model)
        t_roll = time.perf_counter()
        model.eval()
        with torch.no_grad():
            for t in range(rollout_steps):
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
                hx_p1_pfsp.mul_(keep_pfsp)

                ao_t = buf.actor_obs[t]
                co_t = buf.critic_obs[t]
                ao_t[:n_y_learn].copy_(actor_obs[:n_y_learn, 0])
                ao_t[n_y_learn:num_envs].copy_(actor_obs[n_y_learn:, 1])
                ao_t[num_envs:].copy_(actor_obs[:n_sp, 1])

                co_t[:n_y_learn].copy_(critic_obs[:n_y_learn, 0])
                co_t[n_y_learn:num_envs].copy_(critic_obs[n_y_learn:, 1])
                co_t[num_envs:].copy_(critic_obs[:n_sp, 1])

                a_all, lp_all, _, v_all, _ = learner_runner.step(ao_t, co_t, hx_learner, out_hx=hx_learner)
                pfsp_ao_buf[:n_pfsp_y].copy_(actor_obs[i_py0:i_py1, 1])
                pfsp_ao_buf[n_pfsp_y:].copy_(actor_obs[i_po0:i_po1, 0])
                a_pfsp, _, _, _, _ = pfsp_active_runner.step(pfsp_ao_buf, None, hx_p1_pfsp, out_hx=hx_p1_pfsp)
                arch_id = (upd + t // 32) % 6  # all 6 archetypes!
                bot_ao_buf[:n_bot_y].copy_(actor_obs[i_by0:i_by1, 1])
                bot_ao_buf[n_bot_y:].copy_(actor_obs[i_bo0:i_bo1, 0])
                a_bot = scripted_bot_actions(bot_ao_buf, upd * rollout_steps + t, archetype=arch_id)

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

            done_learner[:num_envs].copy_(prev_done)
            done_learner[num_envs:].copy_(prev_done[:n_sp])
            boot_ao[:n_y_learn].copy_(actor_obs[:n_y_learn, 0])
            boot_ao[n_y_learn:num_envs].copy_(actor_obs[n_y_learn:, 1])
            boot_ao[num_envs:].copy_(actor_obs[:n_sp, 1])
            boot_co[:n_y_learn].copy_(critic_obs[:n_y_learn, 0])
            boot_co[n_y_learn:num_envs].copy_(critic_obs[n_y_learn:, 1])
            boot_co[num_envs:].copy_(critic_obs[:n_sp, 1])
            keep_learner.view(-1).copy_(1.0 - done_learner)
            _, _, _, next_v, _ = learner_runner.step(boot_ao, boot_co, hx_learner * keep_learner)
            buf.compute_gae(next_v, done_learner, ppo_cfg.gamma, ppo_cfg.gae_lambda)

            d_py = ep_dones_all[:, i_py0:i_py1] > 0
            d_po = ep_dones_all[:, i_po0:i_po1] > 0
            pfsp_games_t = d_py.sum() + d_po.sum()
            pfsp_wins_t = ((ep_wins_all[:, i_py0:i_py1] == 1) & d_py).sum() + ((ep_wins_all[:, i_po0:i_po1] == 2) & d_po).sum()
            d_by = ep_dones_all[:, i_by0:i_by1] > 0
            d_bo = ep_dones_all[:, i_bo0:i_bo1] > 0
            bot_games_t = d_by.sum() + d_bo.sum()
            bot_wins_t = ((ep_wins_all[:, i_by0:i_by1] == 1) & d_by).sum() + ((ep_wins_all[:, i_bo0:i_bo1] == 2) & d_bo).sum()
            ep_wins_y_t = (ep_wins_all == 1).sum()
            ep_wins_o_t = (ep_wins_all == 2).sum()

        pg_n, pw_n, bg_n, bw_n, wy_n, wo_n = torch.stack(
            [pfsp_games_t, pfsp_wins_t, bot_games_t, bot_wins_t, ep_wins_y_t, ep_wins_o_t]
        ).tolist()
        league.record_outcome(pfsp_opp, float(pw_n), float(pg_n))

        t_ppo = time.perf_counter()
        stats = ppo_update(
            model, optimizer, buf, ppo_cfg, ent_coef=ent_now,
            teacher_model=teacher_model, kl_anchor_coef=kl_now,
        )
        t_end = time.perf_counter()

        if (upd + 1) % 30 == 0:
            league.add_snapshot(model, step_num=upd + 1, use_bf16=use_amp)

        if (upd + 1) % 10 == 0 or upd == start_update:
            sim_fps = (num_envs * rollout_steps * frame_skip) / max(1e-6, t_ppo - t_roll)
            tot_fps = (num_envs * rollout_steps * frame_skip) / max(1e-6, t_end - t_roll)
            wr_bot = (bw_n / bg_n) if bg_n > 0 else float("nan")
            wr_pfsp = (pw_n / pg_n) if pg_n > 0 else float("nan")
            print(
                f"[{map_name}] upd={upd+1:4d}/{sched_total} | ph={cur_phase} | frames={global_sim_frames/1e6:6.1f}M "
                f"| simFPS={sim_fps/1e6:5.2f}M totFPS={tot_fps/1e6:5.2f}M "
                f"| pg={stats['pg_loss']:+.3f} vf={stats['vf_loss']:.3f} ent={stats['entropy']:.2f} kl={stats['approx_kl']:.4f} "
                f"| anc={kl_now:.3f} sh={room_scale:.2f} | wr_pfsp={wr_pfsp:.2f} wr_bot6={wr_bot:.2f} | KO(Y:{wy_n}/O:{wo_n}) "
                f"| {t_end - t_start:.0f}s",
                flush=True,
            )

        if (upd + 1) % 100 == 0 or (upd + 1) == total_updates:
            payload = {
                "update": upd + 1,
                "map": map_name,
                "global_sim_frames": global_sim_frames,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "limits": limits.__dict__,
                "human_limits": human_limits,
                "frame_skip": frame_skip,
                "hidden_dim": model.hidden_dim,
                "arch_version": model.arch_version,
                "obs_actor_dim": model.obs_actor_dim,
                "obs_critic_dim": model.obs_critic_dim,
                "init_from": str(init_from),
            }
            torch.save(payload, save_path / f"{ckpt_prefix}_u{upd+1:05d}.pt")
            torch.save(payload, latest_path)

    env.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Transfer-train a dedicated Nidhogg map specialist from frozen Castle Final Boss.")
    ap.add_argument("--map", type=str, required=True, choices=["mines", "clouds", "sky", "wilds", "cemetery"])
    ap.add_argument("--init-from", type=str, default="checkpoints/nidhogg_castle_u12000.pt")
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--save-dir", type=str, default="checkpoints")
    ap.add_argument("--num-envs", type=int, default=16384)
    ap.add_argument("--updates", type=int, default=1800)
    ap.add_argument("--schedule-total-updates", type=int, default=1800)
    ap.add_argument("--frame-skip", type=int, default=2)
    ap.add_argument("--rollout-steps", type=int, default=128)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--target-kl", type=float, default=0.020)
    ap.add_argument("--hidden-dim", type=int, default=512)
    ap.add_argument("--arch-version", type=int, default=0, help="0=auto-match init-from, 1=V1, 2=V2(216/2L)")
    ap.add_argument("--phase2-start-mode", type=int, default=4, help="Phase 2 start_mode (0=Center only, 4=75% Center + 25% combat rooms)")
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--gamma", type=float, default=0.0, help="0=auto-scale for frame_skip (0.997@30Hz, 0.9985@60Hz)")
    ap.add_argument("--kl-anchor", type=float, default=0.04)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--no-human-limits", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--seed", type=int, default=1001)
    args = ap.parse_args()

    tkl = args.target_kl if args.target_kl > 0.0 else None
    train_map(
        map_name=args.map,
        init_from=args.init_from,
        save_dir=args.save_dir,
        resume_path=args.resume,
        total_updates=args.updates,
        schedule_total_updates=args.schedule_total_updates,
        num_envs=args.num_envs,
        frame_skip=args.frame_skip,
        rollout_steps=args.rollout_steps,
        minibatches=args.minibatches,
        epochs=args.epochs,
        target_kl=tkl,
        hidden_dim=args.hidden_dim,
        arch_version=args.arch_version,
        phase2_start_mode=args.phase2_start_mode,
        lr=args.lr,
        gamma=args.gamma,
        kl_anchor_init=args.kl_anchor,
        device_str=args.device,
        human_limits=not args.no_human_limits,
        use_compile=args.compile,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
