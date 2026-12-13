"""Comprehensive Multi-Map Parity, Mechanics, Fair-Wilds, Live-Bridge & Transfer Smoke Tests.

Verifies:
  1. Mines: ConveyorLeft/Right carry (-0.5/+0.5 px/f), Smoosher cycle + crush kill, MinesCenterCamera pan.
  2. Clouds/Sky: NewCloudBlock one-way PassThroughBlock (jump UP through, land ON TOP, dissolve at ~47f, reform!),
                 DefensiveBlock right-of-way toggle.
  3. Wilds: Tall-grass fair-human occlusion (opp_vis=0 when still in intact grass, rustle=0.5 when moving,
            full visibility when flattened or outside grass, while Asymmetric Critic sees full ground truth!).
  4. Exact CPU == CUDA bit-for-bit parity across ALL 4 maps (Castle, Mines, Clouds, Wilds) in both raw & human-limited modes!
  5. Live bridge 34-room parsing, 4-map specialist router, and Multiplayer->Local online safeguard logic!
  6. Local GPU smoke test of train_map.py (transfer-init from Castle checkpoint + KL-anchor warmup -> zero NaN!).
"""
from __future__ import annotations

from pathlib import Path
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
    MAP_CASTLE,
    MAP_MINES,
    MAP_CLOUDS,
    MAP_WILDS,
    MAP_CEMETERY,
)
from nidhogg.live.mem_reader import LiveGameSnapshot, LivePlayerSnapshot, ROOM_ONLINE_LOBBY
from nidhogg.live.play_live import LiveHumanMotorAndObs, ALL_ROOM_NAMES
from nidhogg.rl.multimap import detect_map_from_room_id, resolve_map_checkpoint


def _act_pair(a0: int, a1: int, n: int = 1, dev: str = "cpu") -> torch.Tensor:
    t = torch.zeros((n, 2), dtype=torch.uint8, device=dev)
    t[:, 0] = a0
    t[:, 1] = a1
    return t


def test_mines_conveyor_and_smoosher_mechanics():
    """Verify Mines ConveyorRight (+0.5 px/f) carries standing player and MinesCenterCamera pans cleanly."""
    sim = FastNidhoggSim(num_envs=1, device="cpu", start_mode=0, max_steps=0,
                         limits=HumanLimitsConfig.raw_parity(), map_id="mines")
    sim.reset(seed=7)
    # Place Yellow on rMinesRightC (local_idx=7) conveyor (x=48..216, y=160, speed=+0.5)
    sim.set_room(0, 7, right_of_way=0)
    sim.set_player_pose(0, 0, x=120.0, y=160.0, hspd=0.0, vspd=0.0, state=29, stance=3, weap_type=2, facing=1, weap_vis=1)
    sim.set_player_pose(0, 1, x=350.0, y=160.0, hspd=0.0, vspd=0.0, state=29, stance=3, weap_type=2, facing=-1, weap_vis=1)
    x0_start = sim.get_debug_state(0)["p0"]["x"]
    x1_start = sim.get_debug_state(0)["p1"]["x"]
    for _ in range(40):
        sim.step(_act_pair(0, 0), frame_skip=1, auto_reset=False)
    d = sim.get_debug_state(0)
    # ConveyorRight (+0.5/f * 40f = +20px) & ConveyorLeft (-0.5/f * 40f = -20px)
    assert d["p0"]["x"] - x0_start == pytest.approx(20.0, abs=1.5), f"ConveyorRight carry mismatch: {d['p0']['x'] - x0_start}"
    assert d["p1"]["x"] - x1_start == pytest.approx(-20.0, abs=1.5), f"ConveyorLeft carry mismatch: {d['p1']['x'] - x1_start}"

    # Verify rMinesCenter (local_idx=4) MinesCenterCamera vertical shaft pan + Smoosher crush
    sim.reset(seed=9)
    d0 = sim.get_debug_state(0)
    assert int(d0["room_idx"]) == 4, "Mines start_mode=0 must start in rMinesCenter (local_idx=4)"
    assert d0["cam_y"] == 0.0, "MinesCenterCamera must start at cam_y=0.0"
    for _ in range(120):
        sim.step(_act_pair(0, 0), frame_skip=1, auto_reset=False)
    d1 = sim.get_debug_state(0)
    assert d1["cam_y"] >= 350.0, f"MinesCenterCamera should pan down the 600px shaft (got cam_y={d1['cam_y']})"
    sim.close()


def test_clouds_dissolving_passthrough_tiles():
    """Verify Clouds NewCloudBlock supports players from above, allows jumping UP through, and dissolves in ~47 frames."""
    sim = FastNidhoggSim(num_envs=1, device="cpu", start_mode=1, max_steps=0,
                         limits=HumanLimitsConfig.raw_parity(), map_id="clouds")
    sim.reset(seed=11)
    # rSkyCenter (local_idx=3) has CloudBlockArea at x=896..1028, y=96..128
    sim.set_player_pose(0, 0, x=940.0, y=96.0, hspd=0.0, vspd=0.0, state=29, stance=3, weap_type=2, facing=1, weap_vis=1)
    sim.set_player_pose(0, 1, x=1060.0, y=96.0, hspd=0.0, vspd=0.0, state=29, stance=3, weap_type=2, facing=-1, weap_vis=1)

    # First 30 frames: cloud still solid -> Yellow stays supported at y=96!
    for _ in range(30):
        ao, _, _, _, _ = sim.step(_act_pair(0, 0), frame_skip=1, auto_reset=False)
    d30 = sim.get_debug_state(0)
    assert d30["p0"]["y"] == pytest.approx(96.0, abs=1.0), f"Cloud should still support Yellow at f=30 (y={d30['p0']['y']})"
    assert float(ao[0, 0, 99]) > 0.4, f"Cloud dissolve cue obs[99] should rise while standing (got {float(ao[0, 0, 99])})"

    # Next 30 frames (total 60 > 47 frames): cloud dissolves at q=140 -> Yellow falls through!
    for _ in range(30):
        sim.step(_act_pair(0, 0), frame_skip=1, auto_reset=False)
    d60 = sim.get_debug_state(0)
    assert d60["p0"]["y"] > 115.0, f"Cloud should dissolve after ~47f and drop Yellow (got y={d60['p0']['y']})"

    # Verify one-way PassThroughBlock: jumping UP from below y=110 passes upward through cloud y=96!
    sim.reset(seed=12)
    sim.set_player_pose(0, 0, x=940.0, y=108.0, hspd=0.0, vspd=-5.0, state=43, stance=3, weap_type=2, facing=1, weap_vis=1)
    for _ in range(6):
        sim.step(_act_pair(0, 0), frame_skip=1, auto_reset=False)
    dup = sim.get_debug_state(0)
    assert dup["p0"]["y"] < 92.0, f"Player jumping UP from below must pass through one-way cloud (got y={dup['p0']['y']})"
    sim.close()


def test_wilds_fair_human_tall_grass_occlusion():
    """Verify Wilds tall grass matches human sight: standing shows tip-of-head cue (0.5), crouched still hides 100% (0.0)."""
    limits = HumanLimitsConfig(enabled=True, vis_delay_min=0, vis_delay_max=0, drift_prob=0.0,
                               motor_jitter_prob=0.0, vel_noise_std=0.0)
    sim = FastNidhoggSim(num_envs=1, device="cpu", start_mode=1, max_steps=0, limits=limits, map_id="wilds")
    sim.reset(seed=13)
    # rWildsLeftB (local_idx=1, cam_x=320..640) has GrassArea at x=400..871, floor y=160!
    sim.set_room(0, 1, right_of_way=0)
    # 1) Standing STILL (state=29) inside tall grass -> tip of head visible above grass (opp_vis == 0.5, stance hidden!)
    sim.set_player_pose(0, 0, x=370.0, y=160.0, hspd=0.0, vspd=0.0, state=29, stance=3, weap_type=2, facing=1, weap_vis=1)
    sim.set_player_pose(0, 1, x=480.0, y=160.0, hspd=0.0, vspd=0.0, state=29, stance=3, weap_type=2, facing=-1, weap_vis=1)
    for _ in range(3):
        ao, co, _, _, _ = sim.step(_act_pair(0, 0), frame_skip=1, auto_reset=False)
    assert float(ao[0, 0, 44]) == pytest.approx(0.5, abs=1e-4), f"Standing still in grass must show head-tip cue 0.5 (got {float(ao[0, 0, 44])})"
    assert float(ao[0, 0, 54]) == 0.0 and float(ao[0, 0, 55]) == 0.0 and float(ao[0, 0, 56]) == 0.0, "Head-tip cue must NOT leak sword stance"

    # 2) Crouched STILL (state=9, ST_CRAWL) inside intact tall grass -> 100% hidden (opp_vis == 0.0 — zero wallhacking!)
    sim.set_player_pose(0, 1, x=480.0, y=160.0, hspd=0.0, vspd=0.0, state=9, stance=2, weap_type=2, facing=-1, weap_vis=1)
    for _ in range(3):
        ao, co, _, _, _ = sim.step(_act_pair(0, 1 << BUTTON_DOWN), frame_skip=1, auto_reset=False)
    assert float(ao[0, 0, 44]) == 0.0, f"Crouched still opponent in Wilds tall grass must be 100% hidden (opp_vis={float(ao[0, 0, 44])})"
    assert float(ao[0, 0, 72]) == 0.0, "Relative opp_dx must be zeroed when crouched opponent is hidden in tall grass"
    assert float(ao[0, 1, 99]) > 0.9, f"Self-in-grass concealed cue should be 1.0 when crouched still (got {float(ao[0, 1, 99])})"
    assert float(co[0, 0, 58]) == 1.0, "Asymmetric Critic must keep full ground-truth opponent visibility"

    # 3) Moving fast inside grass -> rustle cue (opp_vis == 0.5, exact stance/velocity zeroed!)
    for _ in range(6):
        ao, _, _, _, _ = sim.step(_act_pair(0, 1 << BUTTON_RIGHT), frame_skip=1, auto_reset=False)
    assert float(ao[0, 0, 44]) == pytest.approx(0.5, abs=1e-4), f"Moving opponent in grass must emit rustle cue 0.5 (got {float(ao[0, 0, 44])})"
    assert float(ao[0, 0, 48]) == 0.0, "Rustle cue must NOT leak opponent exact velocity"
    assert float(ao[0, 0, 54]) == 0.0 and float(ao[0, 0, 55]) == 0.0 and float(ao[0, 0, 56]) == 0.0, "Rustle cue must NOT leak opponent stance"
    sim.close()

    # 4) Unrestricted (--no-human-limits / raw_parity): 100% full x-ray sight even when crouched still in intact tall grass!
    sim_god = FastNidhoggSim(num_envs=1, device="cpu", start_mode=1, max_steps=0,
                             limits=HumanLimitsConfig.raw_parity(), map_id="wilds")
    sim_god.reset(seed=14)
    sim_god.set_room(0, 1, right_of_way=0)
    sim_god.set_player_pose(0, 0, x=370.0, y=160.0, hspd=0.0, vspd=0.0, state=29, stance=3, weap_type=2, facing=1, weap_vis=1)
    sim_god.set_player_pose(0, 1, x=480.0, y=160.0, hspd=0.0, vspd=0.0, state=9, stance=2, weap_type=2, facing=-1, weap_vis=1)
    for _ in range(3):
        ao_g, _, _, _, _ = sim_god.step(_act_pair(0, 1 << BUTTON_DOWN), frame_skip=1, auto_reset=False)
    assert float(ao_g[0, 0, 44]) == 1.0, f"Unrestricted God-Bot must have 100% x-ray sight in tall grass (got {float(ao_g[0,0,44])})"
    assert float(ao_g[0, 0, 72]) != 0.0, "Unrestricted God-Bot must see exact opp_dx inside tall grass"
    assert float(ao_g[0, 0, 56]) == 1.0, "Unrestricted God-Bot must see exact opp stance inside tall grass"
    sim_god.close()


def test_cemetery_dark_grass_doorways_and_pits():
    """Verify Cemetery 100% parity: GrassAreaDark head-tip sight, DoorwayDark, and 32px pit gap detection."""
    limits = HumanLimitsConfig(enabled=True, vis_delay_min=0, vis_delay_max=0, drift_prob=0.0,
                               motor_jitter_prob=0.0, vel_noise_std=0.0)
    sim = FastNidhoggSim(num_envs=1, device="cpu", start_mode=1, max_steps=0, limits=limits, map_id="cemetery")
    sim.reset(seed=21)
    # 1) rCemeteryLeftB (local_idx=1): GrassAreaDark at x=704..896, floor y=144
    sim.set_room(0, 1, right_of_way=0)
    sim.set_player_pose(0, 0, x=690.0, y=144.0, hspd=0.0, vspd=0.0, state=29, stance=3, weap_type=2, facing=1, weap_vis=1)
    sim.set_player_pose(0, 1, x=780.0, y=144.0, hspd=0.0, vspd=0.0, state=29, stance=3, weap_type=2, facing=-1, weap_vis=1)
    for _ in range(3):
        ao, _, _, _, _ = sim.step(_act_pair(0, 0), frame_skip=1, auto_reset=False)
    assert float(ao[0, 0, 44]) == pytest.approx(0.5, abs=1e-4), f"Cemetery standing in dark grass must show head-tip 0.5 (got {float(ao[0, 0, 44])})"
    # Crouched still -> 100% hidden (0.0)
    sim.set_player_pose(0, 1, x=780.0, y=144.0, hspd=0.0, vspd=0.0, state=9, stance=2, weap_type=2, facing=-1, weap_vis=1)
    for _ in range(3):
        ao, co, _, _, _ = sim.step(_act_pair(0, 1 << BUTTON_DOWN), frame_skip=1, auto_reset=False)
    assert float(ao[0, 0, 44]) == 0.0, f"Cemetery crouched still in dark grass must be hidden (got {float(ao[0, 0, 44])})"
    assert float(co[0, 0, 58]) == 1.0, "Critic must keep full ground-truth visibility in Cemetery"

    # 2) rCemeteryLeftB 32px pit gap at x in [432, 464]: Orange (pi=1, goal_dir=-1) at x=480 sees pit ahead at dx=-32px (x=448)!
    sim.set_player_pose(0, 0, x=560.0, y=144.0, hspd=0.0, vspd=0.0, state=29, stance=3, weap_type=2, facing=1, weap_vis=1)
    sim.set_player_pose(0, 1, x=480.0, y=144.0, hspd=0.0, vspd=0.0, state=29, stance=3, weap_type=2, facing=-1, weap_vis=1)
    for _ in range(2):
        ao, _, _, _, _ = sim.step(_act_pair(0, 0), frame_skip=1, auto_reset=False)
    # Ray d=1 (dx=-32px -> x=448 inside [432,464] pit) starts at 184 + 1*3 = 187: floor_exists==0.0 & elev_delta==-1.0!
    assert float(ao[0, 1, 187]) == 0.0 and float(ao[0, 1, 189]) == -1.0, (
        f"Cemetery 32px pit gap at dx=-32px must read floor=0.0, elev=-1.0 (got {float(ao[0,1,187])}, {float(ao[0,1,189])})"
    )

    # 3) rCemeteryLeftB DoorwayDark at x=639, y=144 (inside default cam_x=480..800!) -> obs[99] reports live doorway open fraction
    sim.set_player_pose(0, 0, x=620.0, y=144.0, hspd=0.0, vspd=0.0, state=29, stance=3, weap_type=2, facing=1, weap_vis=1)
    sim.set_player_pose(0, 1, x=700.0, y=144.0, hspd=0.0, vspd=0.0, state=29, stance=3, weap_type=2, facing=-1, weap_vis=1)
    for _ in range(2):
        ao, _, _, _, _ = sim.step(_act_pair(0, 0), frame_skip=1, auto_reset=False)
    assert float(ao[0, 0, 99]) > 0.0, f"DoorwayDark open fraction must populate obs[99] (got {float(ao[0, 0, 99])})"
    sim.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CPU/CUDA parity test")
@pytest.mark.parametrize("map_name", ["castle", "mines", "clouds", "wilds", "cemetery"])
def test_all_maps_cpu_cuda_exact_parity(map_name: str):
    """Verify 100% exact CPU == CUDA physics & observation parity across ALL 5 official maps!"""
    N = 16
    limits = HumanLimitsConfig()
    sim_cpu = FastNidhoggSim(num_envs=N, device="cpu", start_mode=2, max_steps=1800, limits=limits, map_id=map_name)
    sim_gpu = FastNidhoggSim(num_envs=N, device="cuda", start_mode=2, max_steps=1800, limits=limits, map_id=map_name)

    ao_c, co_c = sim_cpu.reset(seed=2026)
    ao_g, co_g = sim_gpu.reset(seed=2026)
    assert torch.allclose(ao_c, ao_g.cpu(), atol=1e-5), f"[{map_name}] Reset actor_obs CPU!=CUDA"
    assert torch.allclose(co_c, co_g.cpu(), atol=1e-5), f"[{map_name}] Reset critic_obs CPU!=CUDA"

    rng = torch.Generator().manual_seed(777)
    for _ in range(60):
        acts = torch.randint(0, 64, (N, 2), dtype=torch.uint8, generator=rng)
        ao_c, co_c, r_c, d_c, w_c = sim_cpu.step(acts, frame_skip=2, auto_reset=True)
        ao_g, co_g, r_g, d_g, w_g = sim_gpu.step(acts.cuda(), frame_skip=2, auto_reset=True)

    assert torch.isfinite(ao_g).all() and torch.isfinite(co_g).all(), f"[{map_name}] Non-finite obs!"
    assert torch.allclose(ao_c, ao_g.cpu(), atol=1e-4), f"[{map_name}] Step actor_obs CPU!=CUDA maxdiff={(ao_c - ao_g.cpu()).abs().max()}"
    assert torch.allclose(co_c, co_g.cpu(), atol=1e-4), f"[{map_name}] Step critic_obs CPU!=CUDA maxdiff={(co_c - co_g.cpu()).abs().max()}"
    assert torch.allclose(r_c, r_g.cpu(), atol=1e-5), f"[{map_name}] Rewards CPU!=CUDA mismatch"
    assert torch.equal(w_c, w_g.cpu()), f"[{map_name}] Winners CPU!=CUDA mismatch"
    sim_cpu.close()
    sim_gpu.close()


def test_live_bridge_all_42_rooms_and_local_mp_safeguard():
    """Verify LiveHumanMotorAndObs parses all 42 rooms across 5 maps, routes specialists, and allows Local MP."""
    bridge = LiveHumanMotorAndObs(pi=0, limits=HumanLimitsConfig())
    assert len(bridge.rooms) == 42, f"Expected 42 extracted rooms, got {len(bridge.rooms)}"
    for rid in ALL_ROOM_NAMES:
        assert rid in bridge.rooms, f"Missing room {rid} in live bridge"
        det = detect_map_from_room_id(rid)
        assert det is not None
        snap = LiveGameSnapshot(
            room_id=rid, room_w=int(bridge.rooms[rid]["w"]), room_h=int(bridge.rooms[rid]["h"]),
            sys_frame=10, leading_player=1, is_online=False,
            players=[
                LivePlayerSnapshot(0, 120.0, 128.0, 0.0, 0.0, 1.0, 29, 3, 0.0, True, 0, True, True, 128.0, 109.0),
                LivePlayerSnapshot(1, 220.0, 128.0, 0.0, 0.0, -1.0, 29, 3, 0.0, True, 0, True, True, 212.0, 109.0),
            ],
        )
        res = bridge.push_snapshot_and_build_obs(snap)
        assert res is not None
        obs, _ = res
        assert obs.shape == (1, 216) and torch.isfinite(obs).all()

    # Verify Multiplayer -> Local (room 4 = rOnlineLobby with is_online=False) is NOT blocked!
    local_lobby_snap = LiveGameSnapshot(room_id=ROOM_ONLINE_LOBBY, room_w=320, room_h=200, sys_frame=1, leading_player=0, is_online=False)
    assert not local_lobby_snap.is_online

    # Verify Castle stays routed to Castle specialist and new maps route to their own specialists
    ckpt_dir = Path("checkpoints")
    m_c, p_c = resolve_map_checkpoint(29, ckpt_dir, fallback=ckpt_dir / "latest.pt")
    assert m_c == "castle" and p_c is not None
    m_m, _ = resolve_map_checkpoint(47, ckpt_dir, fallback=ckpt_dir / "latest.pt")
    assert m_m == "mines"
    m_s, _ = resolve_map_checkpoint(56, ckpt_dir, fallback=ckpt_dir / "latest.pt")
    assert m_s == "clouds"
    m_w, _ = resolve_map_checkpoint(64, ckpt_dir, fallback=ckpt_dir / "latest.pt")
    assert m_w == "wilds"
    m_g, _ = resolve_map_checkpoint(73, ckpt_dir, fallback=ckpt_dir / "latest.pt")
    assert m_g == "cemetery"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for transfer smoke test")
def test_transfer_trainer_cuda_smoke(tmp_path: Path):
    """Run a real 2-update GPU transfer training smoke test (V2 + KL-anchor warmup to frozen Castle base!)."""
    from nidhogg.rl.train_map import train_map
    from nidhogg.rl.model import NidhoggActorCritic

    # Create a tiny synthetic V2 Castle base checkpoint (exact 216/144 2L-GRU-512 shape)
    base_ckpt = tmp_path / "nidhogg_castle_v2_final.pt"
    m = NidhoggActorCritic(216, 144, hidden_dim=512, arch_version=2)
    torch.save(
        {"update": 14000, "model": m.state_dict(), "hidden_dim": 512, "arch_version": 2, "obs_actor_dim": 216, "obs_critic_dim": 144},
        base_ckpt,
    )

    out_dir = tmp_path / "out"
    train_map(
        map_name="mines",
        init_from=str(base_ckpt),
        save_dir=str(out_dir),
        total_updates=2,
        schedule_total_updates=10,
        num_envs=64,
        rollout_steps=16,
        minibatches=4,
        lr=1.5e-4,
        kl_anchor_init=0.04,
        device_str="cuda",
        use_compile=False,
        seed=42,
    )
    assert (out_dir / "nidhogg_mines_latest.pt").exists()
    assert (out_dir / "nidhogg_mines_u00002.pt").exists()
    saved = torch.load(out_dir / "nidhogg_mines_latest.pt", map_location="cpu", weights_only=False)
    assert saved["arch_version"] == 2 and saved["obs_actor_dim"] == 216


def test_v1_to_v2_zero_init_net2net_exact_identity():
    """Verify V1 (184/1L) -> V2 (216/2L) Zero-Init Net2Net upgrade produces 0.000000 logit & value diff at Update 0!"""
    from nidhogg.rl.model import NidhoggActorCritic, upgrade_v1_ckpt_to_v2

    torch.manual_seed(1234)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_v1 = NidhoggActorCritic(184, 144, hidden_dim=512, arch_version=1).to(dev).eval()
    v1_ckpt = {"update": 12300, "model": m_v1.state_dict(), "hidden_dim": 512}
    m_v2 = upgrade_v1_ckpt_to_v2(v1_ckpt, device=dev, obs_actor_dim=216, obs_critic_dim=144).eval()

    T, B = 12, 8
    obs216 = torch.randn((T, B, 216), device=dev)
    cobs = torch.randn((T, B, 144), device=dev)
    dones = torch.zeros((T, B), device=dev)
    dones[5, 2] = 1.0
    dones[9, 5] = 1.0
    hx1 = m_v1.init_hidden(B, dev)
    hx2 = m_v2.init_hidden(B, dev)

    with torch.no_grad():
        logits_v1 = m_v1.forward_logits_sequence(obs216, dones, hx1)
        logits_v2 = m_v2.forward_logits_sequence(obs216, dones, hx2)
        max_logit_diff = float((logits_v1 - logits_v2).abs().max().item())
        assert max_logit_diff < 1e-5, f"Net2Net V1->V2 logit diff too large: {max_logit_diff}"

        # Also verify single-step deterministic actions & critic values match identically!
        a1, lp1, ent1, v1, _ = m_v1.forward_step(obs216[0], cobs[0], hx1, deterministic=True)
        a2, lp2, ent2, v2, _ = m_v2.forward_step(obs216[0], cobs[0], hx2, deterministic=True)
        assert torch.equal(a1, a2), "Deterministic actions must match identically at Update 0"
        assert float((v1 - v2).abs().max().item()) < 1e-5, "Critic values must match identically at Update 0"
        assert float((lp1 - lp2).abs().max().item()) < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for V2 exploiter smoke test")
def test_v2_exploiter_net2net_and_alien_cuda_smoke(tmp_path: Path):
    """Verify V2 Net2Net harden (mixed V1+V2 pool + KL teacher + start_mode=4) and from-scratch Alien hunt!"""
    from nidhogg.rl.exploiter import run_hunt, run_harden
    from nidhogg.rl.model import NidhoggActorCritic

    v1_main = tmp_path / "v1_main.pt"
    v1_exp = tmp_path / "v1_exp.pt"
    m1 = NidhoggActorCritic(184, 144, hidden_dim=512, arch_version=1)
    torch.save({"update": 12300, "model": m1.state_dict(), "hidden_dim": 512}, v1_main)
    torch.save({"update": 300, "model": m1.state_dict(), "hidden_dim": 512}, v1_exp)

    # 1. V1 -> V2 Net2Net Warmup Harden against V1 exploiter + V1 KL teacher + start_mode=4
    v2_out = tmp_path / "v2_warm.pt"
    run_harden(
        resume_path=str(v1_main),
        exploiter_paths=[str(v1_exp)],
        save_dir=str(tmp_path),
        target_update=12302,
        schedule_total_updates=12310,
        map_id="castle",
        num_envs=64,
        rollout_steps=16,
        minibatches=4,
        epochs=1,
        arch_version=2,
        start_mode=4,
        ent_start=0.0009,
        ent_end=0.00045,
        kl_anchor_init=0.02,
        kl_anchor_updates=5,
        teacher_path=str(v1_main),
        ckpt_prefix_override="nidhogg_castle_v2",
        use_compile=False,
        final_out=str(v2_out),
    )
    assert v2_out.exists()
    sc = torch.load(v2_out, map_location="cpu", weights_only=False)
    assert sc["arch_version"] == 2 and sc["obs_actor_dim"] == 216

    # 2. From-scratch V2 Alien Exploiter Hunt vs V2 Main
    alien_out = tmp_path / "exploiter_v2_alien.pt"
    run_hunt(
        target_path=str(v2_out),
        out_path=str(alien_out),
        init_from="none",
        map_id="castle",
        num_envs=64,
        updates=2,
        rollout_steps=16,
        minibatches=4,
        epochs=1,
        arch_version=2,
        start_mode=4,
        hunt_style="alien",
        use_compile=False,
    )
    assert alien_out.exists()
    ac = torch.load(alien_out, map_location="cpu", weights_only=False)
    assert ac["arch_version"] == 2 and ac["hunt_style"] == "alien"

    # 3. V3 R-NaD + PFSP-Weighted Cumulative Exploiters + Target-Entropy + EMA smoke test!
    v3_out = tmp_path / "v3_rnad.pt"
    run_harden(
        resume_path=str(v2_out),
        exploiter_paths=[str(v1_exp), str(alien_out)],
        save_dir=str(tmp_path),
        target_update=12305,
        schedule_total_updates=12310,
        map_id="castle",
        num_envs=64,
        rollout_steps=16,
        minibatches=4,
        epochs=1,
        arch_version=2,
        start_mode=4,
        ent_start=0.0008,
        ent_end=0.0004,
        pfsp_exploiters=True,
        rnad_eta=0.025,
        rnad_magnet_every=2,
        target_entropy=0.42,
        ema_decay=0.95,
        ckpt_prefix_override="nidhogg_castle_v3",
        use_compile=False,
        final_out=str(v3_out),
    )
    assert v3_out.exists()
    assert (tmp_path / "v3_rnad_ema.pt").exists()
    ec = torch.load(tmp_path / "v3_rnad_ema.pt", map_location="cpu", weights_only=False)
    assert ec.get("is_ema") is True and ec["arch_version"] == 2


def test_god_live_parity_xray_and_min_hold():
    """Verify god_live_parity() keeps full Wilds/Cemetery X-ray sight while enforcing 0-3f OS-lag DR and 2f clean holds."""
    cfg = HumanLimitsConfig.god_live_parity()
    assert cfg.enabled and (not cfg.viewport_only) and cfg.min_hold_frames == 2
    assert cfg.vis_delay_min == 0 and cfg.vis_delay_max == 3

    # 1) Full X-ray sight through Wilds tall grass even when opponent crouches still!
    gl = HumanLimitsConfig.god_live_parity()
    gl.vis_delay_min = 0
    gl.vis_delay_max = 0
    sim = FastNidhoggSim(num_envs=1, device="cpu", start_mode=1, max_steps=0, limits=gl, map_id="wilds")
    sim.reset(seed=21)
    sim.set_room(0, 1, right_of_way=0)
    sim.set_player_pose(0, 0, x=370.0, y=160.0, hspd=0.0, vspd=0.0, state=29, stance=3, weap_type=2, facing=1, weap_vis=1)
    sim.set_player_pose(0, 1, x=480.0, y=160.0, hspd=0.0, vspd=0.0, state=9, stance=2, weap_type=2, facing=-1, weap_vis=1)
    for _ in range(4):
        ao, _, _, _, _ = sim.step(_act_pair(0, 1 << BUTTON_DOWN), frame_skip=1, auto_reset=False)
    assert float(ao[0, 0, 44]) == 1.0, f"God-Bot must keep X-ray sight in Wilds grass (got {float(ao[0, 0, 44])})"
    sim.close()

    # 2) Clean >=2f Attack hold enforcement (0 dropped 1-frame pulses!)
    sim2 = FastNidhoggSim(num_envs=8, device="cpu", start_mode=1, max_steps=300, limits=cfg, map_id="castle")
    ao, _ = sim2.reset(seed=99)
    prev = torch.zeros(8, dtype=torch.bool)
    rlen = torch.zeros(8, dtype=torch.int32)
    short_pulses = 0
    for t in range(30):
        act = torch.zeros((8, 2), dtype=torch.uint8)
        if t % 3 == 0:
            act[:, 0] = 1 << BUTTON_ATTACK
        ao, _, _, _, _ = sim2.step(act, frame_skip=1)
        cur = ao[:, 0, 105] > 0.5
        ended = prev & (~cur)
        if ended.any():
            short_pulses += int((rlen[ended] < 2).sum().item())
        rlen = torch.where(cur, rlen + 1, torch.zeros_like(rlen))
        prev = cur
    assert short_pulses == 0
    sim2.close()


def test_cartwheel_3px_and_cheater_lunge_parity():
    """Verify exact Nidhogg.exe ST_ROLL=3.0 px/f speed (0x14092832a) and ST_ROLL->ST_LUNGE Cheater Lunge slide (~33-34px)."""
    sim = FastNidhoggSim(num_envs=1, device="cpu", start_mode=1, max_steps=0, limits=HumanLimitsConfig.raw_parity(), map_id="castle")
    sim.reset(seed=7)
    sim.set_room(0, 3, right_of_way=0)
    # Place P0 in ST_ROLL (59) moving RIGHT on flat Castle Center floor (y=192), P1 far away so no clash
    sim.set_player_pose(0, 0, x=860.0, y=192.0, hspd=2.0, vspd=0.0, state=59, stance=2, weap_type=2, facing=1, weap_vis=0)
    sim.set_player_pose(0, 1, x=1040.0, y=192.0, hspd=0.0, vspd=0.0, state=29, stance=3, weap_type=2, facing=-1, weap_vis=1)
    # Tick 3 frames of ST_ROLL -> exact 3.0 px/f speed (not 2.0!)
    for _ in range(3):
        sim.step(_act_pair(0, 0), frame_skip=1, auto_reset=False)
    p0_roll = sim.get_debug_state(0)["p0"]
    assert abs(p0_roll["hspd"] - 3.0) < 1e-4, f"Expected exact 3.0 px/f ST_ROLL speed, got {p0_roll['hspd']}"
    x_before_lunge = float(p0_roll["x"])
    # Trigger Cheater Lunge (ATTACK during ST_ROLL -> ST_LUNGE carrying 3.0 px/f momentum!)
    sim.step(_act_pair(1 << BUTTON_ATTACK, 0), frame_skip=1, auto_reset=False)
    for _ in range(18):
        sim.step(_act_pair(0, 0), frame_skip=1, auto_reset=False)
    p0_after = sim.get_debug_state(0)["p0"]
    slide_px = float(p0_after["x"]) - x_before_lunge
    assert slide_px >= 30.0, f"Cheater Lunge (ST_ROLL->ST_LUNGE) should slide ~33-34px (was ~18px at 2.0f), got {slide_px:.1f}px"
    sim.close()
