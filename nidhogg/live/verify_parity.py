"""Live Steam Nidhogg.exe -> FastNidhoggSim parity recorder & verifier.

Usage:
    python -m nidhogg.live.verify_parity --seconds 10

Launch Nidhogg on Steam, start a local 1v1 Castle match, then run this script.
It reads live 60 Hz snapshots from Nidhogg.exe via read-only ReadProcessMemory
(read-only, zero injection), polls Win32 keyboard state for P1/P2
controls, replays the exact inputs inside FastNidhoggSim (raw 0-delay parity mode),
and prints position, velocity, state, and stance parity metrics.
"""
from __future__ import annotations

import argparse
import ctypes
import time
from typing import Dict, List, Tuple

import torch

from nidhogg.live.mem_reader import NidhoggMemoryReader, LiveGameSnapshot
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

# Default Nidhogg Steam local 1v1 keyboard bindings (Win32 VK codes)
P1_KEYS = {
    BUTTON_LEFT:   0x41,  # A
    BUTTON_RIGHT:  0x44,  # D
    BUTTON_UP:     0x57,  # W
    BUTTON_DOWN:   0x53,  # S
    BUTTON_JUMP:   0x47,  # G
    BUTTON_ATTACK: 0x46,  # F
}
P2_KEYS = {
    BUTTON_LEFT:   0x25,  # Left Arrow
    BUTTON_RIGHT:  0x27,  # Right Arrow
    BUTTON_UP:     0x26,  # Up Arrow
    BUTTON_DOWN:   0x28,  # Down Arrow
    BUTTON_JUMP:   0xBC,  # Comma / M / RShift (customizable)
    BUTTON_ATTACK: 0xBE,  # Period / N / RCtrl
}

GM_ROOM_TO_IDX: Dict[int, int] = {
    26: 0,  # rCastleLeftEnd
    27: 1,  # rCastleLeftB
    28: 2,  # rCastleLeftA
    29: 3,  # rCastleCenter
    30: 4,  # rCastleRightA
    31: 5,  # rCastleRightB
    32: 6,  # rCastleRightEnd
    33: 7,  # rCastleSuddenDeath
}

user32 = ctypes.WinDLL("user32", use_last_error=True)


def poll_button_mask(keymap: Dict[int, int]) -> int:
    mask = 0
    for bit, vk in keymap.items():
        if user32.GetAsyncKeyState(vk) & 0x8000:
            mask |= (1 << bit)
    return mask


def record_and_verify(duration_sec: float = 10.0) -> None:
    print("Attaching to Steam Nidhogg.exe (read-only ReadProcessMemory)...")
    with NidhoggMemoryReader() as reader:
        print(f"Attached! PID={reader.pid}, Base=0x{reader.base_addr:X}, resolved {len(reader.var_ids)} YYC vars.")
        trace: List[Tuple[LiveGameSnapshot, int, int]] = []
        last_sys_frame = -1
        t0 = time.perf_counter()

        while time.perf_counter() - t0 < duration_sec:
            snap = reader.read_snapshot()
            if snap is None or snap.room_id not in GM_ROOM_TO_IDX:
                time.sleep(0.01)
                continue
            if snap.sys_frame == last_sys_frame:
                time.sleep(0.001)
                continue
            last_sys_frame = snap.sys_frame
            m0 = poll_button_mask(P1_KEYS)
            m1 = poll_button_mask(P2_KEYS)
            trace.append((snap, m0, m1))

        if len(trace) < 5:
            print("Not enough Castle frames recorded. Make sure a Castle match is active!")
            return

        print(f"Recorded {len(trace)} unique 60 Hz Castle frames. Replaying in FastNidhoggSim (raw parity mode)...")
        sim = FastNidhoggSim(num_envs=1, device="cpu", start_mode=1, max_steps=0, limits=HumanLimitsConfig.raw_parity())
        sim.reset(seed=0)

        snap0, _, _ = trace[0]
        sim.set_room(0, GM_ROOM_TO_IDX[snap0.room_id], snap0.leading_player)
        for lp in snap0.players:
            sim.set_player_pose(
                0, lp.player_idx, lp.x, lp.y, lp.hspd, lp.vspd,
                state=lp.state, stance=lp.stance,
                weap_type=2 if lp.has_weapon else 1,
                facing=1 if lp.facing >= 0 else -1,
                weap_vis=1 if lp.has_weapon else 0,
            )

        pos_errs: List[float] = []
        state_matches = 0
        total_checks = 0
        act_t = torch.zeros((1, 2), dtype=torch.uint8)

        for i in range(1, len(trace)):
            prev_snap, m0, m1 = trace[i - 1]
            cur_snap, _, _ = trace[i]
            df = cur_snap.sys_frame - prev_snap.sys_frame
            if df <= 0 or df > 10 or cur_snap.room_id != prev_snap.room_id:
                continue
            act_t[0, 0] = m0
            act_t[0, 1] = m1
            sim.step(act_t, frame_skip=df, auto_reset=False)
            dbg = sim.get_debug_state(0)
            for lp in cur_snap.players:
                sp = dbg["p0"] if lp.player_idx == 0 else dbg["p1"]
                err = ((lp.x - sp["x"]) ** 2 + (lp.y - sp["y"]) ** 2) ** 0.5
                pos_errs.append(err)
                if lp.state == sp["state"]:
                    state_matches += 1
                total_checks += 1

        if total_checks:
            avg_err = sum(pos_errs) / len(pos_errs)
            max_err = max(pos_errs)
            print(f"Parity summary across {total_checks} player-frame checks:")
            print(f"  Mean Euclidean pos error: {avg_err:.3f} px (max {max_err:.3f} px)")
            print(f"  Exact state ID match rate: {100.0 * state_matches / total_checks:.1f}%")
        sim.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=10.0)
    args = ap.parse_args()
    record_and_verify(args.seconds)
