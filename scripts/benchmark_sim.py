"""Throughput benchmark for FastNidhoggSim (CPU & CUDA) and full GPU RL rollout speed."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from nidhogg.sim.fast_sim import FastNidhoggSim, HumanLimitsConfig
from nidhogg.rl.env import NidhoggVecEnv
from nidhogg.rl.model import NidhoggActorCritic
from nidhogg.rl.ppo import PPOConfig, RecurrentRolloutBuffer, ppo_update


def bench_raw_sim(
    device: str,
    num_envs: int,
    steps: int = 200,
    frame_skip: int = 1,
    human_limits: bool = True,
    obs_dtype: torch.dtype = torch.float32,
) -> float:
    limits = HumanLimitsConfig() if human_limits else HumanLimitsConfig.raw_parity()
    sim = FastNidhoggSim(
        num_envs=num_envs, device=device, start_mode=1, max_steps=3600, limits=limits, obs_dtype=obs_dtype
    )
    sim.reset(seed=123)
    # Random legal button masks
    acts = torch.randint(0, 64, (steps, num_envs, 2), dtype=torch.uint8, device=device)

    # Warmup
    for i in range(10):
        sim.step(acts[i % steps], frame_skip=frame_skip, auto_reset=True)
    sim.sync()

    t0 = time.perf_counter()
    for i in range(steps):
        sim.step(acts[i], frame_skip=frame_skip, auto_reset=True)
    sim.sync()
    dt = time.perf_counter() - t0
    sim.close()

    total_frames = num_envs * steps * frame_skip
    return total_frames / dt


def bench_full_rl_rollout(num_envs: int = 4096, rollout_steps: int = 64, frame_skip: int = 2) -> float:
    dev = torch.device("cuda")
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
    env = NidhoggVecEnv(
        num_envs=num_envs, device="cuda", start_mode=1, max_steps=3600, frame_skip=frame_skip, obs_dtype=amp_dtype
    )
    actor_obs, critic_obs = env.reset(seed=7)
    model = NidhoggActorCritic(env.obs_actor_dim, env.obs_critic_dim, hidden_dim=512).to(dev).eval()
    hx = model.init_hidden(num_envs * 2, dev, dtype=amp_dtype)

    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_bf16, cache_enabled=True):
            for _ in range(5):
                a_all, _, _, _, hx = model.forward_step(
                    actor_obs.reshape(num_envs * 2, -1), critic_obs.reshape(num_envs * 2, -1), hx,
                    need_logp=True, need_entropy=False,
                )
                actor_obs, critic_obs, _, _, _ = env.step(a_all.view(num_envs, 2, 4))
            torch.cuda.synchronize()

            t0 = time.perf_counter()
            for _ in range(rollout_steps):
                a_all, _, _, _, hx = model.forward_step(
                    actor_obs.reshape(num_envs * 2, -1), critic_obs.reshape(num_envs * 2, -1), hx,
                    need_logp=True, need_entropy=False,
                )
                actor_obs, critic_obs, _, _, _ = env.step(a_all.view(num_envs, 2, 4))
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0

    env.close()
    return (num_envs * rollout_steps * frame_skip) / dt


def bench_full_train_update(num_envs: int = 4096, rollout_steps: int = 128, frame_skip: int = 2) -> tuple[float, float, float]:
    dev = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
    env = NidhoggVecEnv(
        num_envs=num_envs, device="cuda", start_mode=1, max_steps=1800, frame_skip=frame_skip, obs_dtype=amp_dtype
    )
    actor_obs, critic_obs = env.reset(seed=7)
    model = NidhoggActorCritic(env.obs_actor_dim, env.obs_critic_dim, hidden_dim=512).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, eps=1e-5, fused=True)
    cfg = PPOConfig(rollout_steps=rollout_steps, minibatches=8, epochs=4, use_bf16=use_bf16)
    buf = RecurrentRolloutBuffer(
        T=rollout_steps, B=num_envs, obs_actor_dim=env.obs_actor_dim, obs_critic_dim=env.obs_critic_dim,
        hidden_dim=512, device=dev, obs_dtype=amp_dtype,
    )
    hx = model.init_hidden(num_envs, dev, dtype=amp_dtype)
    fact = torch.zeros((num_envs, 2, 4), dtype=torch.long, device=dev)
    prev_done = torch.zeros(num_envs, dtype=torch.float32, device=dev)

    def one_update():
        nonlocal actor_obs, critic_obs, hx
        buf.init_hx.copy_(hx)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.eval()
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_bf16, cache_enabled=True):
                for t in range(rollout_steps):
                    buf.dones[t].copy_(prev_done)
                    hx.mul_((1.0 - prev_done).to(hx.dtype).view(1, num_envs, 1))
                    buf.actor_obs[t].copy_(actor_obs[:, 0])
                    buf.critic_obs[t].copy_(critic_obs[:, 0])
                    a0, lp0, _, v0, hx = model.forward_step(
                        buf.actor_obs[t], buf.critic_obs[t], hx, need_logp=True, need_entropy=False
                    )
                    fact[:, 0].copy_(a0)
                    fact[:, 1].copy_(a0)
                    buf.actions[t].copy_(a0)
                    buf.logprobs[t].copy_(lp0)
                    buf.values[t].copy_(v0)
                    actor_obs, critic_obs, rew, dones_u8, _ = env.step(fact, auto_reset=True)
                    buf.rewards[t].copy_(rew[:, 0])
                    prev_done.copy_(dones_u8)
                _, _, _, nv, _ = model.forward_step(
                    actor_obs[:, 0].contiguous(), critic_obs[:, 0].contiguous(),
                    hx * (1.0 - prev_done).to(hx.dtype).view(1, num_envs, 1),
                    need_logp=False, need_entropy=False,
                )
            buf.compute_gae(nv, prev_done, cfg.gamma, cfg.gae_lambda)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        ppo_update(model, opt, buf, cfg, ent_coef=cfg.ent_coef)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        return t1 - t0, t2 - t1

    one_update()  # warmup
    r_dt, p_dt = one_update()
    env.close()
    frames = num_envs * rollout_steps * frame_skip
    return frames / r_dt, frames / (r_dt + p_dt), p_dt * 1e3


def main() -> None:
    print("=== FastNidhoggSim Benchmark ===")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} | VRAM: {props.total_memory / 1e9:.1f} GB | SMs: {props.multi_processor_count} | CC: {props.major}.{props.minor}")

    for cn in (32, 256):
        cpu_fps = bench_raw_sim("cpu", num_envs=cn, steps=100, frame_skip=1)
        print(f"CPU (OpenMP, {cn:3d} envs, skip=1, human limits): {cpu_fps:,.0f} 60Hz-frames/sec ({cpu_fps / 60:,.0f}x realtime)")

    if torch.cuda.is_available():
        bf16_ok = torch.cuda.is_bf16_supported()
        for n in (1024, 4096, 8192, 16384, 32768):
            fps1 = bench_raw_sim("cuda", num_envs=n, steps=150, frame_skip=1, obs_dtype=torch.float32)
            fps2 = bench_raw_sim("cuda", num_envs=n, steps=150, frame_skip=2, obs_dtype=torch.float32)
            fps4 = bench_raw_sim("cuda", num_envs=n, steps=150, frame_skip=4, obs_dtype=torch.float32)
            bf_str = ""
            if bf16_ok:
                fps1_bf = bench_raw_sim("cuda", num_envs=n, steps=150, frame_skip=1, obs_dtype=torch.bfloat16)
                bf_str = f" | bf16 skip=1: {fps1_bf/1e6:6.2f}M fps"
            print(
                f"CUDA (envs={n:5d}, human) | skip=1: {fps1/1e6:6.2f}M fps ({fps1/60/1e6:.2f}M x RT) "
                f"| skip=2: {fps2/1e6:6.2f}M fps | skip=4: {fps4/1e6:6.2f}M fps{bf_str}"
            )
        rl_fps = bench_full_rl_rollout(num_envs=4096, rollout_steps=64, frame_skip=2)
        print(f"Full GPU RL Rollout (4096 envs + direct bf16 obs + 2x GRU-512 policy): {rl_fps/1e6:.2f}M 60Hz-frames/sec ({rl_fps/3600:.1f} match-hours/sec!)")
        roll_fps, tot_fps, ppo_ms = bench_full_train_update(num_envs=4096, rollout_steps=128, frame_skip=2)
        print(f"Full End-to-End Training (4096 envs, T=128, 4 PPO epochs, segmented cuDNN GRU + fused AdamW): rollFPS={roll_fps/1e6:.2f}M | totTrainFPS={tot_fps/1e6:.2f}M (PPO={ppo_ms:.0f} ms)")


if __name__ == "__main__":
    main()
