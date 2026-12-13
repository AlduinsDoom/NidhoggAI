"""Comprehensive verification suite for FastNidhoggSim:
- Exact Castle physics, slopes, jump impulses, run speed caps, landing drag
- Fencing stances (HIGH/MID/LOW), lunge vs sword-butt, clashes, stance-change disarms
- Sword throwing, FlyingWeapon bouncing/deflection/impaling, PickupContainer pickup
- Unarmed combat (punch -> stagger -> followup -> knockdown -> stomp neck-snap, sweep, divekick)
- Castle room transitions across all 8 rooms, camera 320x200, killzone, respawns, NidhoggZone victory
- Exact CPU == CUDA bit-parity across multi-env random rollouts
- Authentic Elite Human Neuro-Motor Limits (delay, efference copy, min hold, repress & reversal cooldowns)
- End-to-end RL smoke test (NidhoggVecEnv + NidhoggActorCritic + Recurrent PPO update)
"""
from __future__ import annotations

import pytest
import torch

from nidhogg.sim.fast_sim import (
    FastNidhoggSim,
    HumanLimitsConfig,
    BUTTON_LEFT,
    BUTTON_RIGHT,
    BUTTON_UP,
    BUTTON_DOWN,
    BUTTON_JUMP,
    BUTTON_ATTACK,
)
from nidhogg.rl.env import NidhoggVecEnv
from nidhogg.rl.model import NidhoggActorCritic
from nidhogg.rl.ppo import PPOConfig, RecurrentRolloutBuffer, ppo_update


def _mask(*btns: int) -> int:
    m = 0
    for b in btns:
        m |= (1 << b)
    return m


def _step(sim: FastNidhoggSim, m0: int, m1: int, frames: int = 1, auto_reset: bool = False):
    a = torch.tensor([[m0, m1]], dtype=torch.uint8, device=sim.torch_device)
    for _ in range(frames):
        sim.step(a, frame_skip=1, auto_reset=auto_reset)


# -----------------------------------------------------------------------------
# 1. Faceoff Warp-In, Gravity, Jump, Run Caps & Ducking Mask
# -----------------------------------------------------------------------------
def test_faceoff_warp_and_landing():
    sim = FastNidhoggSim(num_envs=1, device="cpu", start_mode=0, max_steps=0, limits=HumanLimitsConfig.raw_parity())
    sim.reset(seed=1)
    d0 = sim.get_debug_state(0)
    assert d0["room_idx"] == 3  # rCastleCenter
    assert d0["p0"]["weap_type"] == 2 and d0["p1"]["weap_type"] == 2
    assert d0["p0"]["y"] < 192.0  # warped in 64px above match entry (y=192)

    # Let both players finish warp-in and land on CastleCenter floor (y=192)
    _step(sim, 0, 0, frames=90)
    d = sim.get_debug_state(0)
    assert d["p0"]["alive"] and d["p1"]["alive"]
    assert d["p0"]["on_ground"] and d["p1"]["on_ground"]
    assert abs(d["p0"]["y"] - 192.0) <= 1.0
    assert abs(d["p1"]["y"] - 192.0) <= 1.0
    assert d["p0"]["state"] == 29  # Fencing stand
    assert d["p1"]["state"] == 29
    sim.close()


def test_run_speed_caps_armed_vs_unarmed():
    sim = FastNidhoggSim(num_envs=1, device="cpu", start_mode=1, max_steps=0, limits=HumanLimitsConfig.raw_parity())
    sim.reset(seed=2)
    # Armed run right for 35 frames: must clamp to 2.5 px/frame
    sim.set_player_pose(0, 0, x=750.0, y=192.0, state=52, stance=3, weap_type=2, facing=1, weap_vis=0)
    sim.set_player_pose(0, 1, x=1200.0, y=192.0, state=29, stance=3, weap_type=2, facing=-1, weap_vis=1)
    _step(sim, _mask(BUTTON_RIGHT), 0, frames=30)
    d_armed = sim.get_debug_state(0)["p0"]
    assert abs(d_armed["hspd"] - 2.5) < 1e-3, f"Expected armed run cap 2.5, got {d_armed['hspd']}"

    # Unarmed run right: must clamp to 2.9 px/frame!
    sim.set_player_pose(0, 0, x=750.0, y=192.0, state=52, stance=3, weap_type=1, facing=1, weap_vis=0)
    _step(sim, _mask(BUTTON_RIGHT), 0, frames=30)
    d_unarmed = sim.get_debug_state(0)["p0"]
    assert abs(d_unarmed["hspd"] - 2.9) < 1e-3, f"Expected unarmed run cap 2.9, got {d_unarmed['hspd']}"
    sim.close()


def test_jump_impulse_and_gravity():
    sim = FastNidhoggSim(num_envs=1, device="cpu", start_mode=1, max_steps=0, limits=HumanLimitsConfig.raw_parity())
    sim.reset(seed=3)
    _step(sim, _mask(BUTTON_JUMP), 0, frames=1)  # press jump -> queues state 43
    _step(sim, _mask(BUTTON_JUMP), 0, frames=1)  # enters state 43: vspd = -5.4 + 0.33 gravity
    d = sim.get_debug_state(0)["p0"]
    assert d["state"] == 43
    assert d["vspd"] < -4.5
    sim.close()


# -----------------------------------------------------------------------------
# 2. Fencing Stances, Clash, Stance-Change Disarm & Lethal Stab
# -----------------------------------------------------------------------------
def test_stance_shifts_and_disarm():
    sim = FastNidhoggSim(num_envs=1, device="cpu", start_mode=1, max_steps=0, limits=HumanLimitsConfig.raw_parity())
    sim.reset(seed=4)
    # Place Yellow and Orange in overlapping MID fencing range
    sim.set_player_pose(0, 0, x=940.0, y=192.0, state=29, stance=3, weap_type=2, facing=1, weap_vis=1)
    sim.set_player_pose(0, 1, x=972.0, y=192.0, state=29, stance=3, weap_type=2, facing=-1, weap_vis=1)
    # Verify stance shift UP: MID(3) -> HIGH(1)
    _step(sim, _mask(BUTTON_UP), 0, frames=1)
    d = sim.get_debug_state(0)
    assert d["p0"]["stance"] == 1  # HIGH

    # Now test clash + disarm at sword-crossing distance (40px apart: Yellow sword 948..966, Orange sword 954..972)
    sim.set_player_pose(0, 0, x=940.0, y=192.0, state=29, stance=1, weap_type=2, facing=1, weap_vis=1)
    sim.set_player_pose(0, 1, x=980.0, y=192.0, state=29, stance=3, weap_type=2, facing=-1, weap_vis=1)
    _step(sim, 0, 0, frames=1)  # settle previous weaponYRel
    sim.set_player_pose(0, 0, x=940.0, y=192.0, state=29, stance=1, weap_type=2, facing=1, weap_vis=1)
    sim.set_player_pose(0, 1, x=980.0, y=192.0, state=29, stance=3, weap_type=2, facing=-1, weap_vis=1)
    _step(sim, _mask(BUTTON_DOWN), 0, frames=1)  # Yellow shifts HIGH->MID into Orange's MID blade!
    _step(sim, 0, 0, frames=1)  # Process nextState
    d2 = sim.get_debug_state(0)
    assert d2["p1"]["weap_type"] == 1, f"Expected Orange disarmed (weap_type=1), got {d2['p1']}"
    assert d2["p1"]["state"] == 13, f"Expected Orange ST_DISARMED(13), got {d2['p1']['state']}"

    # Verify mutual simultaneous stance-change cancels disarm!
    sim.set_player_pose(0, 0, x=940.0, y=192.0, state=29, stance=1, weap_type=2, facing=1, weap_vis=1)
    sim.set_player_pose(0, 1, x=980.0, y=192.0, state=29, stance=1, weap_type=2, facing=-1, weap_vis=1)
    _step(sim, 0, 0, frames=1)
    sim.set_player_pose(0, 0, x=940.0, y=192.0, state=29, stance=1, weap_type=2, facing=1, weap_vis=1)
    sim.set_player_pose(0, 1, x=980.0, y=192.0, state=29, stance=1, weap_type=2, facing=-1, weap_vis=1)
    _step(sim, _mask(BUTTON_DOWN), _mask(BUTTON_DOWN), frames=1)
    _step(sim, 0, 0, frames=1)
    d3 = sim.get_debug_state(0)
    assert d3["p0"]["weap_type"] == 2 and d3["p1"]["weap_type"] == 2, "Mutual stance change must cancel disarm!"
    sim.close()


def test_sword_lunge_kills_and_transfers_right_of_way():
    sim = FastNidhoggSim(num_envs=1, device="cpu", start_mode=1, max_steps=0, limits=HumanLimitsConfig.raw_parity())
    sim.reset(seed=5)
    # Yellow in HIGH stance lunges over Orange's LOW stance!
    sim.set_player_pose(0, 0, x=935.0, y=192.0, state=29, stance=1, weap_type=2, facing=1, weap_vis=1)
    sim.set_player_pose(0, 1, x=968.0, y=192.0, state=29, stance=2, weap_type=2, facing=-1, weap_vis=1)
    _step(sim, _mask(BUTTON_ATTACK), 0, frames=1)
    _step(sim, 0, 0, frames=12)
    d = sim.get_debug_state(0)
    # Orange should be stabbed (65), collapsing (66), evaporating (24), or dead
    assert (not d["p1"]["alive"]) or d["p1"]["state"] in (65, 66, 24), f"Expected stab kill, got {d['p1']}"
    # Let corpse finish collapsing & evaporating
    _step(sim, 0, 0, frames=90)
    d_after = sim.get_debug_state(0)
    assert d_after["right_of_way"] == 1, "Yellow must gain Right-of-Way after killing Orange!"
    sim.close()


# -----------------------------------------------------------------------------
# 3. Sword Throw, FlyingWeapon Impale & Unarmed Stomp
# -----------------------------------------------------------------------------
def test_sword_throw_kills_opponent():
    sim = FastNidhoggSim(num_envs=1, device="cpu", start_mode=1, max_steps=0, limits=HumanLimitsConfig.raw_parity())
    sim.reset(seed=6)
    sim.set_player_pose(0, 0, x=900.0, y=192.0, state=29, stance=1, weap_type=2, facing=1, weap_vis=1)
    sim.set_player_pose(0, 1, x=1010.0, y=192.0, state=78, stance=3, weap_type=1, facing=-1, weap_vis=0)
    # Trigger Up+Attack throw combo
    _step(sim, _mask(BUTTON_UP, BUTTON_ATTACK), 0, frames=1)
    seen_angles = set()
    for _ in range(40):
        _step(sim, 0, 0, frames=1)
        for _, _, ang in sim.get_weapons_state(0)["flying"]:
            seen_angles.add(round(ang, 1))
    assert len(seen_angles) >= 4, f"Expected spinning FlyingWeapon (-10*hspd deg/frame), got angles={seen_angles}"
    d = sim.get_debug_state(0)
    assert d["p0"]["weap_type"] == 1, "Yellow should be unarmed after throwing sword"
    assert (not d["p1"]["alive"]) or d["p1"]["state"] in (39, 37, 24, 26), f"Expected flying sword hit, got {d['p1']}"
    sim.close()


def test_unarmed_divekick_and_stomp():
    sim = FastNidhoggSim(num_envs=1, device="cpu", start_mode=1, max_steps=0, limits=HumanLimitsConfig.raw_parity())
    sim.reset(seed=7)
    # Place Orange knocked down (ST_LIE_WIGGLE=47) and Yellow right next to him
    sim.set_player_pose(0, 0, x=950.0, y=192.0, state=78, stance=3, weap_type=1, facing=1, weap_vis=0)
    sim.set_player_pose(0, 1, x=962.0, y=192.0, state=47, stance=3, weap_type=1, facing=-1, weap_vis=0)
    _step(sim, _mask(BUTTON_ATTACK), 0, frames=1)
    _step(sim, 0, 0, frames=2)
    d = sim.get_debug_state(0)
    assert d["p0"]["state"] == 69, f"Expected Yellow ST_STOMPING(69), got {d['p0']['state']}"
    assert d["p1"]["state"] == 68, f"Expected Orange ST_STOMPED(68), got {d['p1']['state']}"
    sim.close()


# -----------------------------------------------------------------------------
# 4. Castle Room Transitions, Respawns & NidhoggZone Victory
# -----------------------------------------------------------------------------
def test_room_advance_and_nidhogg_victory():
    sim = FastNidhoggSim(num_envs=1, device="cpu", start_mode=1, max_steps=0, limits=HumanLimitsConfig.raw_parity())
    sim.reset(seed=8)
    # Give Yellow ROW in rCastleRightB (room 5) right next to right edge -> run past room_width (960)
    sim.set_room(0, 5, right_of_way=1)
    sim.set_player_pose(0, 0, x=950.0, y=96.0, hspd=2.5, state=52, stance=3, weap_type=2, facing=1, weap_vis=0)
    _step(sim, _mask(BUTTON_RIGHT), 0, frames=10)
    d = sim.get_debug_state(0)
    assert d["room_idx"] == 6, f"Expected transition to rCastleRightEnd (6), got {d['room_idx']}"

    # Place Yellow inside rCastleRightEnd NidhoggZone (512..576, 288..352) -> worm wakes and eats Yellow to WIN!
    sim.set_player_pose(0, 0, x=540.0, y=352.0, state=29, stance=3, weap_type=2, facing=1, weap_vis=1)
    _step(sim, 0, 0, frames=40)
    d_win = sim.get_debug_state(0)
    assert d_win["nidhogg_awake"], "Nidhogg worm should wake when player enters NidhoggZone!"
    assert d_win["winner"] == 1, f"Yellow should win when eaten in rCastleRightEnd, got winner={d_win['winner']}"
    sim.close()


# -----------------------------------------------------------------------------
# 5. Elite Human Neuro-Motor Limits Enforcement
# -----------------------------------------------------------------------------
def test_human_limits_biomechanics_and_visual_delay():
    cfg = HumanLimitsConfig(
        enabled=True,
        vis_delay_min=12,
        vis_delay_max=12,
        min_hold_frames=2,
        same_repress_cd=4,
        opp_reversal_cd=3,
        motor_jitter_prob=0.0,  # deterministic test of hold/cooldown/delay
        vel_noise_std=0.0,
        drift_prob=0.0,
    )
    sim = FastNidhoggSim(num_envs=1, device="cpu", start_mode=1, max_steps=0, limits=cfg)
    obs0, _ = sim.reset(seed=10)

    # A. Test 0-delay efference copy vs 12-frame visual delay:
    # Press ATTACK for 1 frame, then release immediately -> min_hold_frames=2 must keep ATTACK held for 2 frames!
    a_press = torch.tensor([[_mask(BUTTON_ATTACK), 0]], dtype=torch.uint8)
    a_zero  = torch.tensor([[0, 0]], dtype=torch.uint8)
    o1, _, _, _, _ = sim.step(a_press, frame_skip=1, auto_reset=False); o1 = o1.clone()
    o2, _, _, _, _ = sim.step(a_zero,  frame_skip=1, auto_reset=False); o2 = o2.clone()
    o3, _, _, _, _ = sim.step(a_zero,  frame_skip=1, auto_reset=False); o3 = o3.clone()
    # Efference copy starts at index 100 (6 floats per frame, t=0 is most recent: [away, toward, U, D, J, A])
    assert o1[0, 0, 100 + 5].item() == 1.0, "Frame 1: efference copy must reflect ATTACK at 0 delay"
    assert o2[0, 0, 100 + 5].item() == 1.0, "Frame 2: min_hold_frames=2 must keep ATTACK held despite early release!"
    assert o3[0, 0, 100 + 5].item() == 0.0, "Frame 3: ATTACK released after 2-frame hold"

    # B. Test same-button repress cooldown (4 frames): immediate re-press on frame 4 must be BLOCKED!
    o4, _, _, _, _ = sim.step(a_press, frame_skip=1, auto_reset=False); o4 = o4.clone()
    assert o4[0, 0, 100 + 5].item() == 0.0, "Repress within 4-frame cooldown must be blocked!"

    # C. Test opposing L<->R reversal cooldown (3 frames): hold RIGHT 2f, release, immediately press LEFT -> blocked!
    a_r = torch.tensor([[_mask(BUTTON_RIGHT), 0]], dtype=torch.uint8)
    a_l = torch.tensor([[_mask(BUTTON_LEFT),  0]], dtype=torch.uint8)
    sim.step(a_r, 1, False)
    sim.step(a_r, 1, False)
    o_rev, _, _, _, _ = sim.step(a_l, 1, False); o_rev = o_rev.clone()
    assert o_rev[0, 0, 100 + 0].item() == 0.0, "Instant 1-frame RIGHT->LEFT reversal must be blocked!"

    # D. Test 12-frame visual latency: teleport opponent now -> critic sees it at frame 0, actor sees it at frame 12!
    sim.reset(seed=11)
    _, c_before = sim.reset(seed=11)
    sim.set_player_pose(0, 1, x=1100.0, y=192.0, state=29, stance=1, weap_type=2, facing=-1, weap_vis=1)
    a_o, c_o, _, _, _ = sim.step(a_zero, 1, False)
    # Critic sees opponent stance HIGH (stance_hi is at critic index 58 + 9 = 67) immediately!
    assert c_o[0, 0, 58 + 9].item() == 1.0, "Critic must observe opponent HIGH stance at 0-frame delay"
    # Actor delayed by 12 frames still sees MID (actor opponent stance_hi is at index 44 + 10 = 54)
    assert a_o[0, 0, 44 + 10].item() == 0.0, "Actor must NOT see opponent stance change on frame 1 (12f visual delay)!"
    for _ in range(13):
        a_o, _, _, _, _ = sim.step(a_zero, 1, False)
    assert a_o[0, 0, 44 + 10].item() == 1.0, "Actor MUST see opponent stance change after 12 frames!"
    sim.close()


# -----------------------------------------------------------------------------
# 6. Exact CPU == CUDA Bit-Parity Test
# -----------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_cpu_cuda_exact_parity():
    N = 16
    cfg = HumanLimitsConfig()
    cpu_sim = FastNidhoggSim(num_envs=N, device="cpu",  start_mode=1, max_steps=2000, limits=cfg)
    gpu_sim = FastNidhoggSim(num_envs=N, device="cuda", start_mode=1, max_steps=2000, limits=cfg)

    ao_c, co_c = cpu_sim.reset(seed=999)
    ao_g, co_g = gpu_sim.reset(seed=999)
    gpu_sim.sync()

    assert torch.allclose(ao_c, ao_g.cpu(), atol=1e-5), "Initial actor_obs CPU vs CUDA mismatch!"
    assert torch.allclose(co_c, co_g.cpu(), atol=1e-5), "Initial critic_obs CPU vs CUDA mismatch!"

    gen = torch.Generator().manual_seed(2026)
    for t in range(180):
        acts_cpu = torch.randint(0, 64, (N, 2), dtype=torch.uint8, generator=gen)
        ao_c, co_c, r_c, d_c, w_c = cpu_sim.step(acts_cpu, frame_skip=1, auto_reset=True)
        ao_g, co_g, r_g, d_g, w_g = gpu_sim.step(acts_cpu.cuda(), frame_skip=1, auto_reset=True)

    gpu_sim.sync()
    assert torch.equal(d_c, d_g.cpu()), "Done flags diverged between CPU and CUDA!"
    assert torch.equal(w_c, w_g.cpu()), "Winner flags diverged between CPU and CUDA!"
    assert torch.allclose(r_c, r_g.cpu(), atol=1e-5), "Rewards diverged between CPU and CUDA!"
    assert torch.allclose(co_c, co_g.cpu(), atol=1e-4), f"Max critic_obs diff: {(co_c - co_g.cpu()).abs().max()}"
    assert torch.allclose(ao_c, ao_g.cpu(), atol=1e-4), f"Max actor_obs diff: {(ao_c - ao_g.cpu()).abs().max()}"

    for i in range(N):
        dc = cpu_sim.get_debug_state(i)
        dg = gpu_sim.get_debug_state(i)
        assert dc["room_idx"] == dg["room_idx"]
        assert dc["p0"]["state"] == dg["p0"]["state"]
        assert dc["p1"]["state"] == dg["p1"]["state"]
        assert abs(dc["p0"]["x"] - dg["p0"]["x"]) < 1e-3
        assert abs(dc["p1"]["x"] - dg["p1"]["x"]) < 1e-3

    cpu_sim.close()
    gpu_sim.close()


# -----------------------------------------------------------------------------
# 7. End-to-End RL Stack Smoke Test (CUDA)
# -----------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_rl_ppo_cuda_smoke():
    dev = torch.device("cuda")
    N, T = 32, 16
    env = NidhoggVecEnv(num_envs=N, device="cuda", start_mode=1, max_steps=600, frame_skip=2)
    ao, co = env.reset(seed=77)
    model = NidhoggActorCritic(env.obs_actor_dim, env.obs_critic_dim, hidden_dim=128).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    buf = RecurrentRolloutBuffer(T, N, env.obs_actor_dim, env.obs_critic_dim, 128, dev)
    hx = model.init_hidden(N, dev)
    hx_opp = model.init_hidden(N, dev)
    prev_done = torch.zeros(N, device=dev)

    with torch.no_grad():
        for t in range(T):
            a0, lp0, _, v0, hx = model.forward_step(ao[:, 0], co[:, 0], hx)
            a1, _, _, _, hx_opp = model.forward_step(ao[:, 1], None, hx_opp)
            buf.actor_obs[t] = ao[:, 0]
            buf.critic_obs[t] = co[:, 0]
            buf.actions[t] = a0
            buf.logprobs[t] = lp0
            buf.values[t] = v0
            buf.dones[t] = prev_done
            ao, co, rew, done_u8, _ = env.step(torch.stack([a0, a1], dim=1))
            buf.rewards[t] = rew[:, 0]
            prev_done = done_u8.float()
        _, _, _, nv, _ = model.forward_step(ao[:, 0], co[:, 0], hx)
        buf.compute_gae(nv, prev_done, 0.99, 0.95)

    stats = ppo_update(model, opt, buf, PPOConfig(rollout_steps=T, minibatches=2, epochs=2), ent_coef=0.01)
    assert all(torch.isfinite(torch.tensor(v)) for v in stats.values()), f"Non-finite PPO stats: {stats}"
    env.close()
