"""Live Human-Limited Steam Nidhogg.exe Castle AI Controller!

Attaches read-only to running Steam Nidhogg.exe via NidhoggMemoryReader, builds the exact
184-dim human-limited actor observation (11-14f visual delay + 0-delay 14f efference copy +
320x200 viewport + pixel quantization + biomechanical finger filter), runs checkpoints/latest.pt
(auto-hot-reloading whenever a new 15-minute Colab backup arrives!), and controls Player 1 (Yellow)
via Win32 SendInput hardware scan codes.

Safety:
  - Only sends keys while Nidhogg is the active foreground window AND inside a Castle room (26..33).
  - Auto-releases all keys on alt-tab / pause / menu / exit.
  - Press F9 to toggle AI pause/resume; press F10 or Ctrl+C to cleanly release keys and exit.

Usage:
    python -m nidhogg.live.play_live --checkpoint checkpoints/latest.pt
    python -m nidhogg.live.play_live --checkpoint checkpoints/latest.pt --keys arrows
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import dataclasses
import json
import math
import os
import random
import re
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from nidhogg.live.mem_reader import (
    LiveGameSnapshot,
    LivePlayerSnapshot,
    NidhoggMemoryReader,
    ROOM_MAIN_MENU,
    ROOM_MULTI_MENU,
    ROOM_ONLINE_LOBBY,
)
from nidhogg.rl.env import factored_to_raw_masks
from nidhogg.rl.model import NidhoggActorCritic, load_model_from_ckpt
from nidhogg.rl.multimap import MAP_SPECS, detect_map_from_room_id, resolve_map_checkpoint
from nidhogg.sim.fast_sim import (
    BUTTON_ATTACK,
    BUTTON_DOWN,
    BUTTON_JUMP,
    BUTTON_LEFT,
    BUTTON_RIGHT,
    BUTTON_UP,
    HumanLimitsConfig,
    SIM_DIR,
    ensure_castle_assets,
    select_device,
)

# Exact GameMaker room IDs -> (map_name, local_idx, room_name) across ALL 5 official maps (42 rooms!)
ALL_ROOM_NAMES: Dict[int, str] = {
    26: "rCastleLeftEnd", 27: "rCastleLeftB", 28: "rCastleLeftA", 29: "rCastleCenter",
    30: "rCastleRightA", 31: "rCastleRightB", 32: "rCastleRightEnd", 33: "rCastleSuddenDeath",
    43: "rMinesLeftEnd", 44: "rMinesLeftC", 45: "rMinesLeftB", 46: "rMinesLeftA", 47: "rMinesCenter",
    48: "rMinesRightA", 49: "rMinesRightB", 50: "rMinesRightC", 51: "rMinesRightEnd", 52: "rMinesSuddenDeath",
    53: "rSkyLeftEnd", 54: "rSkyLeftB", 55: "rSkyLeftA", 56: "rSkyCenter",
    57: "rSkyRightA", 58: "rSkyRightB", 59: "rSkyRightEnd", 60: "rSkySuddenDeath",
    61: "rWildsLeftEnd", 62: "rWildsLeftB", 63: "rWildsLeftA", 64: "rWildsCenter",
    65: "rWildsRightA", 66: "rWildsRightB", 67: "rWildsRightEnd", 68: "rWildsSuddenDeath",
    70: "rCemeteryLeftEnd", 71: "rCemeteryLeftB", 72: "rCemeteryLeftA", 73: "rCemeteryCenter",
    74: "rCemeteryRightA", 75: "rCemeteryRightB", 76: "rCemeteryRightEnd", 77: "rCemeterySuddenDeath",
}
GM_CASTLE_ROOM_MAP: Dict[int, int] = {26 + i: i for i in range(8)}
MINES_LOCAL_TO_8 = (0, 1, 1, 2, 3, 4, 5, 5, 6, 7)
VIEW_W = 320.0
VIEW_H = 200.0

# ---------------------------------------------------------------------------
# Win32 SendInput hardware scan-code keyboard driver (GameMaker-compatible!)
# ---------------------------------------------------------------------------
INPUT_KEYBOARD = 1
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008

VK_F8 = 0x77
VK_F9 = 0x78
VK_F10 = 0x79

# (vk_code, scan_code, extended) table for standard US layout — sets BOTH wVk & wScan for GameMaker!
KEY_SPECS: Dict[str, Tuple[int, int, bool]] = {
    "a": (0x41, 0x1E, False),
    "d": (0x44, 0x20, False),
    "w": (0x57, 0x11, False),
    "s": (0x53, 0x1F, False),
    "f": (0x46, 0x21, False),
    "g": (0x47, 0x22, False),
    "m": (0x4D, 0x32, False),
    "n": (0x4E, 0x31, False),
    "z": (0x5A, 0x2C, False),
    "x": (0x58, 0x2D, False),
    "space": (0x20, 0x39, False),
    "lctrl": (0xA2, 0x1D, False),
    "rctrl": (0xA3, 0x1D, True),
    "lshift": (0xA0, 0x2A, False),
    "rshift": (0xA1, 0x36, False),
    "enter": (0x0D, 0x1C, False),
    "comma": (0xBC, 0x33, False),
    "period": (0xBE, 0x34, False),
    "slash": (0xBF, 0x35, False),
    "left": (0x25, 0x4B, True),
    "right": (0x27, 0x4D, True),
    "up": (0x26, 0x48, True),
    "down": (0x28, 0x50, True),
}

# Win32 virtual keys that require KEYEVENTF_EXTENDEDKEY in SendInput (Arrows, Nav, RCtrl, RAlt, Numpad /)
_EXTENDED_VKS = {
    0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28,
    0x2D, 0x2E, 0x6F, 0xA3, 0xA5,
}

_VK_NAMES: Dict[int, str] = {
    0x08: "Backspace", 0x09: "Tab", 0x0D: "Enter", 0x10: "Shift", 0x11: "Ctrl", 0x12: "Alt",
    0x20: "Space", 0x21: "PgUp", 0x22: "PgDn", 0x23: "End", 0x24: "Home",
    0x25: "Left", 0x26: "Up", 0x27: "Right", 0x28: "Down", 0x2D: "Ins", 0x2E: "Del",
    0xA0: "LShift", 0xA1: "RShift", 0xA2: "LCtrl", 0xA3: "RCtrl", 0xA4: "LAlt", 0xA5: "RAlt",
    0xBA: ";", 0xBB: "=", 0xBC: ",", 0xBD: "-", 0xBE: ".", 0xBF: "/", 0xC0: "`",
    0xDB: "[", 0xDC: "\\", 0xDD: "]", 0xDE: "'",
}

KEY_PRESETS: Dict[str, Dict[int, object]] = {
    # Steam Nidhogg factory default Player 1 keys (WASD + F Attack + G Jump)
    "wasd": {
        BUTTON_LEFT: "a",
        BUTTON_RIGHT: "d",
        BUTTON_UP: "w",
        BUTTON_DOWN: "s",
        BUTTON_JUMP: "g",
        BUTTON_ATTACK: "f",
    },
    # Steam Nidhogg factory default Player 2 keys (Arrow Keys + M Attack + N Jump)
    "arrows": {
        BUTTON_LEFT: "left",
        BUTTON_RIGHT: "right",
        BUTTON_UP: "up",
        BUTTON_DOWN: "down",
        BUTTON_JUMP: "n",
        BUTTON_ATTACK: "m",
    },
    # Alternate Arrow Keys + RShift Attack + RCtrl Jump
    "arrows_rshift": {
        BUTTON_LEFT: "left",
        BUTTON_RIGHT: "right",
        BUTTON_UP: "up",
        BUTTON_DOWN: "down",
        BUTTON_JUMP: "rctrl",
        BUTTON_ATTACK: "rshift",
    },
    # Alternate Arrow Keys + Space Jump + F Attack
    "arrows_space": {
        BUTTON_LEFT: "left",
        BUTTON_RIGHT: "right",
        BUTTON_UP: "up",
        BUTTON_DOWN: "down",
        BUTTON_JUMP: "space",
        BUTTON_ATTACK: "f",
    },
}

KEY_CHOICES = ["p1", "p2", "wasd", "arrows", "arrows_rshift", "arrows_space"]


def _extract_kb_vk(entry: object) -> Optional[int]:
    """Extract a Win32 virtual-key code from a Nidhogg v1.08 bindingsPlayer{1|2}.json entry."""
    if isinstance(entry, (int, float)):
        iv = int(round(entry))
        return iv if 1 <= iv <= 254 else None
    if isinstance(entry, str):
        s = entry.strip()
        if s.lower().startswith("kb:"):
            parts = s.split(":")
            for p in reversed(parts):
                if p.isdigit():
                    iv = int(p)
                    return iv if 1 <= iv <= 254 else None
        elif s.isdigit():
            iv = int(s)
            return iv if 1 <= iv <= 254 else None
        return None
    if isinstance(entry, list):
        for item in entry:
            vk = _extract_kb_vk(item)
            if vk is not None:
                return vk
        return None
    if isinstance(entry, dict):
        for k in ("kb", "keyboard", "key", "vk", "primary", "value", "code"):
            if k in entry:
                vk = _extract_kb_vk(entry[k])
                if vk is not None:
                    return vk
    return None


def load_nidhogg_player_controls(player_slot: int) -> Optional[Dict[int, int]]:
    """Auto-read custom Nidhogg v1.08 keyboard bindings from %APPDATA%\\Nidhogg\\bindingsPlayer{1|2}.json if present.

    NOTE: Deliberately ignores legacy 2014-2025 controlsPlayer1/2.txt files, which Nidhogg v1.08 no longer uses!
    """
    appdata = os.environ.get("APPDATA", "")
    if not appdata:
        return None
    cfg_path = Path(appdata) / "Nidhogg" / f"bindingsPlayer{1 if player_slot == 1 else 2}.json"
    if not cfg_path.exists():
        return None
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8", errors="ignore"))
        if not isinstance(data, dict):
            return None
        # Search top-level or nested 'kb'/'keyboard'/'bindings' dict
        src = data
        for sub in ("keyboard", "kb", "bindings"):
            if isinstance(data.get(sub), dict):
                src = data[sub]
                break
        lower_map = {str(k).lower(): v for k, v in src.items()}
        req = ("left", "right", "up", "down", "jump", "attack")
        out: Dict[int, int] = {}
        btn_map = {
            "left": BUTTON_LEFT, "right": BUTTON_RIGHT, "up": BUTTON_UP,
            "down": BUTTON_DOWN, "jump": BUTTON_JUMP, "attack": BUTTON_ATTACK,
        }
        for r in req:
            if r not in lower_map:
                return None
            vk = _extract_kb_vk(lower_map[r])
            if vk is None:
                return None
            out[btn_map[r]] = vk
        return out
    except Exception:
        return None


def _key_spec_for(key: object) -> Tuple[int, int, bool]:
    if isinstance(key, str):
        return KEY_SPECS[key]
    vk = int(key) & 0xFF
    scan = int(user32.MapVirtualKeyW(vk, 0)) & 0xFF
    ext = vk in _EXTENDED_VKS
    return vk, scan, ext


def _key_display_name(key: object) -> str:
    if isinstance(key, str):
        return key.upper() if len(key) == 1 else key.capitalize()
    vk = int(key) & 0xFF
    if vk in _VK_NAMES:
        return _VK_NAMES[vk]
    if 0x30 <= vk <= 0x39 or 0x41 <= vk <= 0x5A:
        return chr(vk)
    if 0x60 <= vk <= 0x69:
        return f"Num{vk - 0x60}"
    if 0x70 <= vk <= 0x7B:
        return f"F{vk - 0x6F}"
    return f"VK_0x{vk:02X}"


def resolve_key_binding(keys_arg: str) -> Tuple[Dict[int, object], str]:
    """Resolve --keys ('p1', 'p2', or explicit preset) into a 6-button mapping and human-readable source tag."""
    if keys_arg == "p1":
        auto = load_nidhogg_player_controls(1)
        if auto is not None:
            return auto, "auto-read from Nidhogg bindingsPlayer1.json"
        return dict(KEY_PRESETS["wasd"]), "Nidhogg v1.08 P1 default (WASD + F/G)"
    if keys_arg == "p2":
        auto = load_nidhogg_player_controls(2)
        if auto is not None:
            return auto, "auto-read from Nidhogg bindingsPlayer2.json"
        return dict(KEY_PRESETS["arrows"]), "Nidhogg v1.08 P2 default (Arrows + M/N)"
    return dict(KEY_PRESETS[keys_arg]), f"preset '{keys_arg}'"


def format_key_binding(mapping: Dict[int, object]) -> str:
    names = [
        (BUTTON_LEFT, "L"), (BUTTON_RIGHT, "R"), (BUTTON_UP, "U"),
        (BUTTON_DOWN, "D"), (BUTTON_ATTACK, "ATK"), (BUTTON_JUMP, "JMP"),
    ]
    return ", ".join(f"{lbl}={_key_display_name(mapping[b])}" for b, lbl in names)


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wt.WORD),
        ("wScan", wt.WORD),
        ("dwFlags", wt.DWORD),
        ("time", wt.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wt.LONG),
        ("dy", wt.LONG),
        ("mouseData", wt.DWORD),
        ("dwFlags", wt.DWORD),
        ("time", wt.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wt.DWORD), ("wParamL", wt.WORD), ("wParamH", wt.WORD)]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("ki", _KEYBDINPUT), ("mi", _MOUSEINPUT), ("hi", _HARDWAREINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wt.DWORD), ("union", _INPUT_UNION)]


user32 = ctypes.WinDLL("user32", use_last_error=True)
user32.SendInput.argtypes = [wt.UINT, ctypes.POINTER(_INPUT), ctypes.c_int]
user32.SendInput.restype = wt.UINT
user32.MapVirtualKeyW.argtypes = [wt.UINT, wt.UINT]
user32.MapVirtualKeyW.restype = wt.UINT
user32.GetForegroundWindow.restype = wt.HWND
user32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
user32.GetWindowThreadProcessId.restype = wt.DWORD
user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
user32.GetAsyncKeyState.restype = wt.SHORT


class SafeKeyboardDriver:
    """Tracks held keys via SendInput scan codes and guarantees clean key release."""

    def __init__(self, button_to_key: Dict[int, object]):
        self.button_to_key = button_to_key
        self.held_mask: int = 0
        self.last_send: Optional[Tuple[int, int, int]] = None

    def _make_input(self, key: object, down: bool) -> _INPUT:
        vk, scan, ext = _key_spec_for(key)
        flags = 0
        if ext:
            flags |= KEYEVENTF_EXTENDEDKEY
        if not down:
            flags |= KEYEVENTF_KEYUP
        return _INPUT(type=INPUT_KEYBOARD, union=_INPUT_UNION(ki=_KEYBDINPUT(vk, scan, flags, 0, None)))

    def apply_mask(self, mask: int) -> Optional[Tuple[int, int, int]]:
        mask &= 0x3F
        diff = self.held_mask ^ mask
        if diff == 0:
            self.last_send = None
            return None
        # Send all releases then presses in ONE atomic Win32 SendInput batch so multi-key combos
        # (e.g. UP+ATTACK, DOWN+ATTACK, LEFT->RIGHT) land in the exact same GameMaker poll tick!
        events: List[_INPUT] = []
        for b in range(6):
            bit = 1 << b
            if (diff & bit) and not (mask & bit):
                events.append(self._make_input(self.button_to_key[b], down=False))
        for b in range(6):
            bit = 1 << b
            if (diff & bit) and (mask & bit):
                events.append(self._make_input(self.button_to_key[b], down=True))
        res = None
        if events:
            arr = (_INPUT * len(events))(*events)
            ctypes.set_last_error(0)
            sent = int(user32.SendInput(len(events), arr, ctypes.sizeof(_INPUT)))
            err = int(ctypes.get_last_error()) if sent != len(events) else 0
            res = (sent, len(events), err)
        self.last_send = res
        self.held_mask = mask
        return res

    def release_all(self) -> None:
        if self.held_mask:
            self.apply_mask(0)


def _mask_to_str(mask: int) -> str:
    return "".join(c for b, c in enumerate("LRUDJA") if mask & (1 << b)) or "."


class LiveFlightRecorder:
    """Zero-overhead buffered JSONL black-box flight recorder for diagnosing live Steam Nidhogg matches."""

    def __init__(self, log_path: Optional[Path]):
        self.path = log_path
        self.t0 = time.perf_counter()
        self._buf: List[str] = []
        self._fh = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Keep previous session for side-by-side comparison
            if self.path.exists() and self.path.name == "live_flight_latest.jsonl":
                prev = self.path.with_name("live_flight_prev.jsonl")
                try:
                    if prev.exists():
                        prev.unlink()
                    self.path.rename(prev)
                except Exception:
                    pass
            self._fh = open(self.path, "w", encoding="utf-8", buffering=65536)

    def _emit(self, rec: dict, flush: bool = False) -> None:
        if self._fh is None:
            return
        self._buf.append(json.dumps(rec, separators=(",", ":")))
        if flush or len(self._buf) >= 60:
            self.flush()

    def flush(self) -> None:
        if self._fh is not None and self._buf:
            self._fh.write("\n".join(self._buf) + "\n")
            self._fh.flush()
            self._buf.clear()

    def meta(self, info: dict) -> None:
        self._emit({"t": 0, "type": "meta", **info}, flush=True)

    def event(self, kind: str, **kwargs) -> None:
        tms = int((time.perf_counter() - self.t0) * 1000.0)
        self._emit({"t": tms, "type": "event", "kind": kind, **kwargs}, flush=True)

    def frame(self, rec: dict) -> None:
        rec["t"] = int((time.perf_counter() - self.t0) * 1000.0)
        rec["type"] = "frame"
        self._emit(rec, flush=False)

    def close(self) -> None:
        try:
            self.flush()
            if self._fh is not None:
                self._fh.close()
                self._fh = None
        except Exception:
            pass


def is_pid_foreground(pid: int) -> bool:
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return False
    fg_pid = wt.DWORD(0)
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(fg_pid))
    return int(fg_pid.value) == pid


# ---------------------------------------------------------------------------
# Parse exact 42-room geometry across ALL 5 maps (Castle, Mines, Clouds, Wilds, Cemetery)
# ---------------------------------------------------------------------------
def _load_all_maps_geom() -> Dict[int, dict]:
    ensure_castle_assets()
    am_path = SIM_DIR / "all_maps_assets.cuh"
    txt = am_path.read_text(encoding="utf-8")
    chunk = txt[txt.find("H_ALL_MAP_ROOMS[TOTAL_ALL_MAP_ROOMS]") :]
    rooms: Dict[int, dict] = {}
    for rm_blk in chunk.split("    { // [")[1:]:
        lines = rm_blk.splitlines()
        meta0 = [int(x.strip()) for x in lines[1].split(",") if x.strip()]
        meta1 = [int(x.strip()) for x in lines[2].split(",") if x.strip()]
        cnt0  = [int(x.strip()) for x in lines[3].split(",") if x.strip()]
        cnt1  = [int(x.strip()) for x in lines[4].split(",") if x.strip()]
        map_id, local_idx, has_mines_cam, _ = meta0
        gm_id, rw, rh = meta1[0], float(meta1[1]), float(meta1[2])
        n_blocks, n_slopes, n_doors, n_ledges = cnt0[0], cnt0[1], cnt0[2], cnt0[3]
        n_conv, n_smoosh, n_clouds, n_def, n_grass = cnt1
        blocks = [
            tuple(float(v.replace("f", "")) for v in g)
            for g in re.findall(r"\{(-?[0-9.]+f?),(-?[0-9.]+f?),(-?[0-9.]+f?),(-?[0-9.]+f?)\}", lines[5])
        ][:n_blocks]
        slopes = [
            (float(g[1].replace("f", "")), float(g[2].replace("f", "")))
            for g in re.findall(r"\{(-?\d+),(-?[0-9.]+f?),(-?[0-9.]+f?),(-?[0-9.]+f?),(-?[0-9.]+f?)\}", lines[6])
        ][:n_slopes]
        doors = [
            (float(g[0].replace("f", "")), float(g[1].replace("f", "")))
            for g in re.findall(r"\{(-?[0-9.]+f?),(-?[0-9.]+f?)\}", lines[7])
        ][:n_doors]
        ledges = [
            (float(g[0].replace("f", "")), float(g[1].replace("f", "")))
            for g in re.findall(r"\{(-?[0-9.]+f?),(-?[0-9.]+f?)\}", lines[8])
        ][:n_ledges]
        conveyors = [
            tuple(float(v.replace("f", "")) for v in g)
            for g in re.findall(r"\{(-?[0-9.]+f?),(-?[0-9.]+f?),(-?[0-9.]+f?),(-?[0-9.]+f?),(-?[0-9.]+f?)\}", lines[11])
        ][:n_conv]
        grass_areas = [
            tuple(float(v.replace("f", "")) for v in g)
            for g in re.findall(r"\{(-?[0-9.]+f?),(-?[0-9.]+f?),(-?[0-9.]+f?),(-?[0-9.]+f?)\}", lines[15])
        ][:n_grass]
        rooms[gm_id] = {
            "map_id": map_id,
            "local_idx": local_idx,
            "has_mines_cam": bool(has_mines_cam),
            "w": rw,
            "h": rh,
            "blocks": blocks,
            "slopes": slopes,
            "doors": doors,
            "ledges": ledges,
            "conveyors": conveyors,
            "grass_areas": grass_areas,
        }
    return rooms


# Exact state classifiers matching nidhogg_types.cuh + nidhogg_human.cuh 1-to-1!
def _visible_state_bucket(st: int) -> int:
    if st in (29, 30, 31, 78): return 0                       # FENCE_STAND, STAIR_FENCE_A/B, UNARMED_STAND
    if st in (48, 67): return 1                               # LUNGE, STAND_N_STAB
    if st in (32, 54, 44, 19): return 2                       # SWORD_COCKED, RUN/JUMP/FALL_COCKED
    if st in (72, 73): return 3                               # THROW_STAND, THROW_MIDAIR
    if st in (52, 23, 93): return 4                           # RUN, ENTRANCE_RUN, SPAWN_RUN_IN
    if st in (43, 18, 11, 10, 22, 1): return 5                # JUMP, FALL, CROUCH_JUMP/FALL, EDGE_JUMP, BACKFLIP
    if st in (14, 15, 35): return 6                           # DIVE_KICK, DIVE_KICK_OVER, GROUND_POUND
    if st in (9, 58, 61, 59, 70): return 7                    # CRAWL, SLIDE, SLIDE_INTRO, ROLL, SWEEP
    if st in (49, 55, 45, 7, 8, 69): return 8                 # PUNCH, FOLLOWUP, HI_KICK, CRANE_IDLE/ATK, STOMPING
    if st in (36, 53, 62): return 9                           # HANG_EDGE, RUN_UP_WALL, SLIDE_DOWN_WALL
    if st in (13, 38, 41, 76, 77, 47, 40, 16, 33): return 10  # DISARMED, PUNCHED, TRIP, LIE_WIGGLE, SPIN, SKID, GET_UP
    return 11


def _is_crouched(st: int) -> bool:
    return st in (9, 33, 47, 58, 61, 70)                      # CRAWL, GET_UP, LIE_WIGGLE, SLIDE, SLIDE_INTRO, SWEEP


def _is_knocked_down(st: int) -> bool:
    return st == 47                                           # ST_LIE_WIGGLE


def _is_collapsing_or_stabbed(st: int) -> bool:
    return st in (5, 20, 24, 26, 37, 39, 63, 64, 65, 66)      # CAUGHT/COLLAPSE/EVAP/DEAD/STABBED/HIT_BY_FLYING


class LiveHumanMotorAndObs:
    """Exact Python mirror of FastNidhoggSim's 184-dim human-limited actor_obs + motor filter."""

    def __init__(self, pi: int = 0, limits: Optional[HumanLimitsConfig] = None, os_lag_frames: int = 2):
        self.pi = pi  # 0 = Yellow (P1, Goal -> RIGHT), 1 = Orange (P2, Goal <- LEFT)
        self.goal_dir = 1.0 if pi == 0 else -1.0
        self.cfg = limits if limits is not None else HumanLimitsConfig()
        self.os_lag_frames = max(0, int(os_lag_frames))
        self.rooms = _load_all_maps_geom()
        self.vis_ring: deque = deque(maxlen=16)
        self.eff_ring: deque = deque([0] * 16, maxlen=16)
        self.actual_mask = 0
        self.hold_timer = [0] * 6
        self.release_timer = [30] * 6
        self.jitter_pending = 0
        self.jitter_target = 0
        self.cur_delay = self.cfg.vis_delay_min if self.cfg.enabled else 0
        self.cam_x = 0.0
        self.cam_y = 0.0
        self.last_room_idx = -1
        self.last_reported_delay = 0
        self.last_ring_delay = 0
        self.last_op_hide = 0
        self.rng = random.Random(1337)

    def set_player(self, pi: int) -> None:
        self.pi = 0 if pi == 0 else 1
        self.goal_dir = 1.0 if self.pi == 0 else -1.0

    def set_limits(self, limits: HumanLimitsConfig) -> None:
        self.cfg = limits
        self.cur_delay = (
            max(self.cfg.vis_delay_min, min(self.cfg.vis_delay_max, self.cur_delay))
            if self.cfg.enabled else 0
        )

    def reset(self) -> None:
        self.vis_ring.clear()
        self.eff_ring = deque([0] * 16, maxlen=16)
        self.actual_mask = 0
        self.hold_timer = [0] * 6
        self.release_timer = [30] * 6
        self.jitter_pending = 0
        self.jitter_target = 0
        self.cur_delay = (
            self.rng.randint(self.cfg.vis_delay_min, self.cfg.vis_delay_max)
            if self.cfg.enabled else 0
        )

    def filter_motor(self, desired_mask: int) -> int:
        desired_mask &= 0x3F
        if not self.cfg.enabled:
            self.actual_mask = desired_mask
            self.eff_ring.appendleft(desired_mask)
            return desired_mask

        if self.cfg.vis_delay_max > self.cfg.vis_delay_min and self.rng.random() < self.cfg.drift_prob:
            self.cur_delay = max(
                self.cfg.vis_delay_min,
                min(self.cfg.vis_delay_max, self.cur_delay + (1 if self.rng.random() < 0.5 else -1)),
            )

        changed = self.actual_mask ^ desired_mask
        if (self.jitter_pending | changed) == 0:
            out_mask = self.actual_mask
        else:
            target = desired_mask
            next_p = 0
            next_t = 0
            for b in range(6):
                bit = 1 << b
                if self.jitter_pending & bit:
                    target = (target | bit) if (self.jitter_target & bit) else (target & ~bit)
                elif (changed & bit) and self.rng.random() < self.cfg.motor_jitter_prob:
                    next_p |= bit
                    if desired_mask & bit:
                        next_t |= bit
                    target = (target | bit) if (self.actual_mask & bit) else (target & ~bit)
            self.jitter_pending = next_p
            self.jitter_target = next_t

            out_mask = 0
            for b in range(6):
                bit = 1 << b
                cur_on = bool(self.actual_mask & bit)
                want_on = bool(target & bit)
                final_on = cur_on
                if cur_on:
                    if not want_on and self.hold_timer[b] >= self.cfg.min_hold_frames:
                        final_on = False
                elif want_on:
                    ok = self.release_timer[b] >= self.cfg.same_repress_cd
                    if ok and self.cfg.opp_reversal_cd > 0 and b < 4:
                        opp = b ^ 1
                        if (self.actual_mask & (1 << opp)) or self.release_timer[opp] < self.cfg.opp_reversal_cd:
                            ok = False
                    if ok:
                        final_on = True
                if final_on:
                    out_mask |= bit
            if (out_mask & 1) and (out_mask & 2):
                out_mask &= ~3
            if (out_mask & 4) and (out_mask & 8):
                out_mask &= ~12

        for b in range(6):
            if out_mask & (1 << b):
                self.hold_timer[b] = min(120, self.hold_timer[b] + 1)
                self.release_timer[b] = 0
            else:
                self.hold_timer[b] = 0
                self.release_timer[b] = min(120, self.release_timer[b] + 1)

        self.actual_mask = out_mask
        self.eff_ring.appendleft(out_mask)
        return out_mask

    def push_snapshot_and_build_obs(self, snap: LiveGameSnapshot) -> Optional[Tuple[torch.Tensor, bool]]:
        rm = self.rooms.get(snap.room_id)
        if rm is None:
            return None
        room_changed = (snap.room_id != self.last_room_idx)
        self.last_room_idx = snap.room_id

        map_id = rm["map_id"]
        local_idx = rm["local_idx"]
        rw, rh = rm["w"], rm["h"]
        p_map: Dict[int, LivePlayerSnapshot] = {p.player_idx: p for p in snap.players}
        p0 = p_map.get(0)
        p1 = p_map.get(1)

        # Camera lead direction for whichever player currently holds right-of-way (Yellow=+1, Orange=-1)
        lead_dir = 1.0 if snap.leading_player == 1 else (-1.0 if snap.leading_player == 2 else 0.0)

        # Track exact Nidhogg camera (1-to-1 mirror of nidhogg_core.cuh::manage_camera across all 4 maps!)
        active_ps = [p for p in (p0, p1) if p is not None and not _is_collapsing_or_stabbed(p.state)]
        alive_ps = [p for p in (p0, p1) if p is not None]
        if room_changed or not self.vis_ring:
            if alive_ps:
                mx = sum(p.x for p in alive_ps) / len(alive_ps)
                if len(active_ps) == 1:
                    mx = active_ps[0].x + 64.0 * lead_dir
            else:
                mx = rw * 0.5
            self.cam_x = max(0.0, min(max(0.0, rw - VIEW_W), mx - VIEW_W * 0.5))
            if map_id == 0 and local_idx in (0, 6):  # Castle LeftEnd / RightEnd
                self.cam_y = max(0.0, min(max(0.0, rh - VIEW_H), 208.0 - 20.0 - VIEW_H * 0.5))
            elif rm["has_mines_cam"] and alive_ps and max(p.y for p in alive_ps) < 360.0:
                self.cam_y = 0.0
            else:
                self.cam_y = max(0.0, rh - VIEW_H)
        else:
            cam_cx = self.cam_x + VIEW_W * 0.5
            cam_cy = self.cam_y + VIEW_H * 0.5
            if len(active_ps) > 1 and snap.leading_player != 0:
                match_x = sum(p.x for p in alive_ps) / len(alive_ps)
            elif len(active_ps) == 1:
                lp = active_ps[0]
                match_x = lp.x + 64.0 * lead_dir
                if map_id == 0 and local_idx in (0, 6):
                    target_y = lp.y - 20.0
                    if abs(target_y - cam_cy) > 10.0:
                        dy = max(-8.0, min(8.0, (target_y - cam_cy) * 0.3))
                        ny = min(cam_cy + dy, rh - VIEW_H * 0.5)
                        ny = max(VIEW_H * 0.5, min(rh - VIEW_H * 0.5, ny))
                        self.cam_y = ny - VIEW_H * 0.5
            else:
                match_x = cam_cx  # locked during faceoff / neutral ROW
            if alive_ps:
                diff = max(-8.0, min(8.0, match_x - cam_cx))
                self.cam_x = max(0.0, min(max(0.0, rw - VIEW_W), (cam_cx + diff) - VIEW_W * 0.5))
            if rm["has_mines_cam"] and alive_ps:
                target_cy = max(p.y for p in alive_ps) - 20.0
                if max(p.y for p in alive_ps) > 360.0:
                    target_cy = rh - VIEW_H * 0.5
                self.cam_y = max(0.0, min(max(0.0, rh - VIEW_H), target_cy - VIEW_H * 0.5))

        entry = (
            snap.room_id, self.cam_x, self.cam_y, snap.leading_player, p0, p1,
            list(snap.weapons), list(snap.doors),
            list(snap.smooshers), list(snap.clouds), list(snap.def_blocks), list(snap.grass),
        )
        if not self.vis_ring:
            for _ in range(16):
                self.vis_ring.appendleft(entry)
        else:
            self.vis_ring.appendleft(entry)

        # Calibrate software visual ring for unavoidable OS SendInput -> GameMaker polling lag (~1-2f):
        #  - Human-Limited (viewport_only=True, 11-14f): subtract OS lag from ring so total delay stays 11-14f.
        #  - God-Bot Live-Parity (viewport_only=False, 0-3f): NEVER add artificial ring delay (ring_delay=0) and
        #    report the exact calibrated OS lag into obs[15] so efference-copy phase matches training 1-to-1!
        if not self.cfg.enabled:
            reported_delay = 0
            ring_delay = 0
        elif not self.cfg.viewport_only:
            reported_delay = min(self.cfg.vis_delay_max, max(self.cfg.vis_delay_min, self.os_lag_frames))
            ring_delay = 0
        else:
            reported_delay = self.cur_delay
            ring_delay = min(max(0, reported_delay - self.os_lag_frames), len(self.vis_ring) - 1)
        self.last_reported_delay = int(reported_delay)
        self.last_ring_delay = int(ring_delay)
        (
            v_gmid, cam_x, cam_y, row, vp0, vp1,
            vweaps, vdoors_live, vsmoosh, vclouds, vdefs, vgrass,
        ) = self.vis_ring[ring_delay]
        vrm = self.rooms[v_gmid]
        vmap_id = vrm["map_id"]
        v_local = vrm["local_idx"]
        vrw, vrh = vrm["w"], vrm["h"]
        vblocks, vslopes, vledges, vconvs, vgrass_areas = (
            vrm["blocks"], vrm["slopes"], vrm["ledges"], vrm["conveyors"], vrm["grass_areas"]
        )

        inv_rw = 1.0 / vrw
        inv_rh = 1.0 / vrh
        goal_dir = self.goal_dir
        my_row = 1.0 if row == (self.pi + 1) else (0.0 if row == 0 else -1.0)
        sd_local = 9 if vmap_id == 1 else 7
        center_local = 4.0 if vmap_id == 1 else 3.0
        r_bkt = MINES_LOCAL_TO_8[v_local] if vmap_id == 1 else v_local
        sd = 1 if v_local == sd_local else 0

        obs = [0.0] * 216
        obs[r_bkt] = 1.0
        obs[8] = my_row
        obs[9] = my_row
        obs[10] = float(sd)
        obs[11] = (cam_x + VIEW_W * 0.5) * inv_rw
        obs[12] = (cam_y + VIEW_H * 0.5) * inv_rh
        obs[13] = 0.0 if sd else ((float(v_local) - center_local) / center_local) * goal_dir
        obs[14] = goal_dir
        obs[15] = float(reported_delay) / 16.0

        def in_vp(px: float, py: float) -> bool:
            return (cam_x - 16.0 <= px <= cam_x + VIEW_W + 16.0) and (cam_y - 24.0 <= py <= cam_y + VIEW_H + 24.0)

        def wilds_hide_level(p: Optional[LivePlayerSnapshot]) -> int:
            """Fair-human Wilds/Cemetery tall-grass occlusion matching nidhogg_human.cuh 1-to-1 (0=vis, 1=rustle, 2=hidden)."""
            if vmap_id not in (3, 4) or p is None or not self.cfg.enabled or not self.cfg.viewport_only:
                return 0
            if not p.on_ground and not _is_crouched(p.state):
                return 0
            in_area = False
            for gx0, gy0, gx1, gy1 in vgrass_areas:
                if (gx0 + 2.0) <= p.x <= (gx1 - 2.0) and (gy1 - 10.0) <= p.y <= (gy1 + 4.0):
                    in_area = True
                    break
            if not in_area:
                return 0
            # Check live Grass tufts near player for flattened (img_idx >= 1.5) or rustling (is_occupied)
            crouched = _is_crouched(p.state)
            rustling = (not crouched) or abs(p.hspd) > 1.0 or p.state in (48, 49, 55, 70, 45, 14, 72, 73)
            for gx, gy, is_occ, gimg in vgrass:
                if abs(gx - p.x) < 16.0 and abs(gy - p.y) < 16.0:
                    if (not is_occ) and gimg >= 1.5:
                        return 0  # flattened grass -> fully visible!
                    if is_occ:
                        rustling = True
            return 1 if rustling else 2

        do_q = self.cfg.enabled and self.cfg.quantize_pixels
        me_p = vp0 if self.pi == 0 else vp1
        op_p = vp1 if self.pi == 0 else vp0

        def encode_p(p: Optional[LivePlayerSnapshot], base: int) -> Tuple[bool, float, float]:
            if p is None:
                return False, 0.0, 0.0
            px = math.floor(p.x) if do_q else p.x
            py = math.floor(p.y) if do_q else p.y
            if self.cfg.enabled and self.cfg.viewport_only and not in_vp(px, py):
                return False, px, py
            vx = p.hspd + (self.rng.gauss(0.0, self.cfg.vel_noise_std) if self.cfg.enabled else 0.0)
            vy = p.vspd + (self.rng.gauss(0.0, self.cfg.vel_noise_std) if self.cfg.enabled else 0.0)
            obs[base + 0] = 1.0
            obs[base + 1] = ((px - cam_x) * (2.0 / VIEW_W)) - 1.0
            obs[base + 2] = ((py - cam_y) * (2.0 / VIEW_H)) - 1.0
            obs[base + 3] = (px * inv_rw) * goal_dir
            obs[base + 4] = (vx * goal_dir) * 0.25
            obs[base + 5] = vy * 0.125
            obs[base + 6] = (1.0 if p.facing >= 0 else -1.0) * goal_dir
            obs[base + 7] = 1.0 if p.on_ground else 0.0
            obs[base + 8] = 1.0 if p.has_weapon else 0.0
            obs[base + 9] = 1.0 if p.weap_visible else 0.0
            obs[base + 10] = 1.0 if p.stance == 1 else 0.0
            obs[base + 11] = 1.0 if p.stance == 3 else 0.0
            obs[base + 12] = 1.0 if p.stance == 2 else 0.0
            obs[base + 13] = 1.0 if _is_crouched(p.state) else 0.0
            obs[base + 14] = 1.0 if _is_knocked_down(p.state) else 0.0
            obs[base + 15] = 1.0 if _is_collapsing_or_stabbed(p.state) else 0.0
            bkt = _visible_state_bucket(p.state)
            obs[base + 16 + bkt] = 1.0
            return True, px, py

        me_vis, me_x, me_y = encode_p(me_p, 16)
        op_hide = wilds_hide_level(op_p)
        self.last_op_hide = int(op_hide)
        op_vis = False
        op_rustle = False
        op_x = op_y = 0.0
        if op_hide == 2:
            # 100% hidden in intact Wilds tall grass — zero wallhacking!
            pass
        elif op_hide == 1 and op_p is not None:
            raw_ox = math.floor(op_p.x) if do_q else op_p.x
            raw_oy = math.floor(op_p.y) if do_q else op_p.y
            if not self.cfg.enabled or not self.cfg.viewport_only or in_vp(raw_ox, raw_oy):
                op_rustle = True
                op_x = raw_ox + self.rng.gauss(0.0, 4.0)
                op_y = raw_oy + self.rng.gauss(0.0, 2.0)
                obs[44 + 0] = 0.5
                obs[44 + 1] = ((op_x - cam_x) * (2.0 / VIEW_W)) - 1.0
                obs[44 + 2] = ((op_y - cam_y) * (2.0 / VIEW_H)) - 1.0
                obs[44 + 3] = (op_x * inv_rw) * goal_dir
        else:
            op_vis, op_x, op_y = encode_p(op_p, 44)

        def clamp(v: float, lo: float, hi: float) -> float:
            return lo if v < lo else (hi if v > hi else v)

        if me_vis and op_vis and me_p is not None and op_p is not None:
            mwx = math.floor(me_p.weapon_x) if do_q else me_p.weapon_x
            mwy = math.floor(me_p.weapon_y) if do_q else me_p.weapon_y
            owx = math.floor(op_p.weapon_x) if do_q else op_p.weapon_x
            owy = math.floor(op_p.weapon_y) if do_q else op_p.weapon_y
            obs[72] = clamp(((op_x - me_x) * goal_dir) / 160.0, -2.0, 2.0)
            obs[73] = clamp((op_y - me_y) * 0.01, -2.0, 2.0)
            obs[74] = clamp(((owx - mwx) * goal_dir) / 80.0, -2.0, 2.0)
            obs[75] = clamp((owy - mwy) * 0.025, -2.0, 2.0)
            obs[76] = 1.0 if (abs(op_x - me_x) < 42.0 and abs(op_y - me_y) < 32.0) else 0.0
            obs[77] = 1.0 if (abs(op_x - me_x) < 18.0 and abs(op_y - me_y) < 28.0) else 0.0
        elif me_vis and op_rustle:
            obs[72] = clamp(((op_x - me_x) * goal_dir) / 160.0, -2.0, 2.0)
            obs[73] = clamp((op_y - me_y) * 0.01, -2.0, 2.0)

        cam_cx = cam_x + VIEW_W * 0.5
        flying = sorted([w for w in vweaps if w.kind == "flying"], key=lambda w: abs(w.x - cam_cx))[:2]
        for s, fw in enumerate(flying):
            fx = math.floor(fw.x) if do_q else fw.x
            fy = math.floor(fw.y) if do_q else fw.y
            if not self.cfg.enabled or not self.cfg.viewport_only or in_vp(fx, fy):
                k = 78 + s * 6
                obs[k + 0] = 1.0
                obs[k + 1] = clamp(((fx - me_x) * goal_dir) / 160.0, -2.0, 2.0)
                obs[k + 2] = clamp((fy - me_y) * 0.01, -2.0, 2.0)
                obs[k + 3] = (fw.hspd * goal_dir) / 6.0
                obs[k + 4] = fw.vspd / 6.0
                obs[k + 5] = 1.0 if fw.player_idx == (self.pi + 1) else -1.0

        pickups = sorted([w for w in vweaps if w.kind in ("pickup", "dropped")], key=lambda w: abs(w.x - cam_cx))[:2]
        for s, pw in enumerate(pickups):
            px = math.floor(pw.x) if do_q else pw.x
            py = math.floor(pw.y) if do_q else pw.y
            if not self.cfg.enabled or not self.cfg.viewport_only or in_vp(px, py):
                k = 90 + s * 3
                obs[k + 0] = 1.0
                obs[k + 1] = clamp(((px - me_x) * goal_dir) / 160.0, -2.0, 2.0)
                obs[k + 2] = clamp((py - me_y) * 0.01, -2.0, 2.0)

        def solid_at(qx: float, qy: float, include_clouds: bool = False) -> bool:
            for bx0, by0, bx1, by1 in vblocks:
                if bx0 <= qx < bx1 and by0 <= qy < by1:
                    return True
            for slx, sly in vslopes:
                if slx <= qx < slx + 32.0 and sly <= qy < sly + 16.0:
                    return True
            if vmap_id == 1:
                for cx0, cy0, cx1, cy1, _ in vconvs:
                    if cx0 <= qx < cx1 and cy0 <= qy < cy1:
                        return True
                for sx, sy in vsmoosh:
                    if (sx - 12.0) <= qx < (sx + 11.0) and (sy - 200.0) <= qy < sy:
                        return True
            elif vmap_id == 2:
                for dx, dy, is_on in vdefs:
                    if is_on and dx <= qx < dx + 96.0 and dy <= qy < dy + 32.0:
                        return True
                if include_clouds:
                    for clx, cly, cimg in vclouds:
                        if cimg < 14.0 and clx <= qx < clx + 16.0 and cly <= qy < cly + 32.0:
                            return True
            return False

        ahead_x = me_x + goal_dir * 20.0
        behind_x = me_x - goal_dir * 20.0
        obs[96] = 1.0 if solid_at(ahead_x, me_y - 12.0, False) else 0.0
        obs[97] = 1.0 if solid_at(ahead_x, me_y + 10.0, True) else 0.0
        obs[98] = 1.0 if solid_at(behind_x, me_y + 10.0, True) else 0.0
        nearest_door = 0.0
        found_door = False
        for dr in vdoors_live:
            if abs(dr.x - me_x) < 48.0:
                nearest_door = dr.open_frac
                found_door = True
                break
        if not found_door and vmap_id != 0 and me_p is not None:
            if vmap_id == 2:
                for clx, cly, cimg in vclouds:
                    if clx <= me_x < clx + 16.0 and abs(me_y - cly) <= 20.0:
                        nearest_door = clamp(cimg / 14.0, 0.0, 1.0)
                        break
            elif vmap_id == 1:
                for sx, sy in vsmoosh:
                    if abs(me_x - sx) < 40.0:
                        nearest_door = 1.0
                        break
                if nearest_door == 0.0:
                    for cx0, cy0, cx1, cy1, cspd in vconvs:
                        if cx0 <= me_x < cx1 and abs(me_y - cy0) <= 6.0:
                            nearest_door = (192.0 / 255.0) if (cspd * goal_dir) > 0.0 else (64.0 / 255.0)
                            break
            elif vmap_id in (3, 4):
                mh = wilds_hide_level(me_p)
                nearest_door = 1.0 if mh == 2 else (0.5 if mh == 1 else 0.0)
        obs[99] = nearest_door

        # Zero-delay 14-frame efference copy [100..183]
        for t in range(14):
            mask = self.eff_ring[t]
            b_l = 1.0 if (mask & (1 << BUTTON_LEFT)) else 0.0
            b_r = 1.0 if (mask & (1 << BUTTON_RIGHT)) else 0.0
            k = 100 + t * 6
            obs[k + 0] = b_l if goal_dir > 0.0 else b_r
            obs[k + 1] = b_r if goal_dir > 0.0 else b_l
            obs[k + 2] = 1.0 if (mask & (1 << BUTTON_UP)) else 0.0
            obs[k + 3] = 1.0 if (mask & (1 << BUTTON_DOWN)) else 0.0
            obs[k + 4] = 1.0 if (mask & (1 << BUTTON_JUMP)) else 0.0
            obs[k + 5] = 1.0 if (mask & (1 << BUTTON_ATTACK)) else 0.0

        # V2 Fair-Human Delayed Terrain / Pit / Ledge / Ceiling Scanner [184..215] (exact mirror of nidhogg_human.cuh!)
        k = 184
        for d_idx, dx in enumerate((16.0, 32.0, 48.0, 68.0, 92.0, 120.0)):
            qx = me_x + goal_dir * dx
            f_same = solid_at(qx, me_y + 10.0, True)
            if f_same and d_idx >= 2:
                f_same = solid_at(qx - goal_dir * 8.0, me_y + 10.0, True)
            f_low = (
                (not f_same)
                and solid_at(qx, me_y + 42.0, True)
                and (d_idx < 2 or solid_at(qx - goal_dir * 8.0, me_y + 42.0, True))
            )
            f_high = solid_at(qx, me_y - 22.0, True)
            w_mid = solid_at(qx, me_y - 12.0, False)
            w_high = w_mid and solid_at(qx, me_y - 44.0, False)
            obs[k] = 1.0 if (f_same or f_low or f_high) else 0.0
            obs[k + 1] = (-1.0 if w_high else 1.0) if w_mid else 0.0
            obs[k + 2] = 1.0 if (w_mid and not w_high) else (0.0 if f_same else (-0.5 if f_low else -1.0))
            k += 3

        for dx in (16.0, 36.0, 64.0):
            qx = me_x - goal_dir * dx
            f_any = (
                solid_at(qx, me_y + 10.0, True)
                or solid_at(qx, me_y + 42.0, True)
                or solid_at(qx, me_y - 22.0, True)
            )
            w_mid = solid_at(qx, me_y - 12.0, False)
            w_hi = w_mid and solid_at(qx, me_y - 44.0, False)
            obs[k] = 1.0 if f_any else 0.0
            obs[k + 1] = (-1.0 if w_hi else 1.0) if w_mid else 0.0
            k += 2

        best_d2 = 1e9
        best_lx = 0.0
        best_ly = 0.0
        has_ledge = False
        for lx, ly in vledges:
            if not in_vp(lx, ly):
                continue
            d2 = (lx - me_x) * (lx - me_x) + (ly - me_y) * (ly - me_y)
            if d2 < best_d2:
                best_d2 = d2
                best_lx, best_ly = lx, ly
                has_ledge = True
        if vmap_id == 2:
            for dx_b, dy_b, is_on in vdefs:
                if not is_on:
                    continue
                for lx in (dx_b, dx_b + 96.0):
                    ly = dy_b
                    if not in_vp(lx, ly):
                        continue
                    d2 = (lx - me_x) * (lx - me_x) + (ly - me_y) * (ly - me_y)
                    if d2 < best_d2:
                        best_d2 = d2
                        best_lx, best_ly = lx, ly
                        has_ledge = True
        if has_ledge:
            obs[k] = 1.0
            obs[k + 1] = clamp(((best_lx - me_x) * goal_dir) / 120.0, -2.0, 2.0)
            obs[k + 2] = clamp((best_ly - me_y) / 80.0, -2.0, 2.0)
            obs[k + 3] = 1.0 if (best_ly < me_y - 8.0) else 0.0
        k += 4

        obs[k] = 1.0 if solid_at(me_x, me_y - 36.0, False) else 0.0
        opp_pit = False
        if op_vis:
            oqx = op_x + goal_dir * 20.0
            opp_pit = (not solid_at(oqx, op_y + 10.0, True)) and (not solid_at(oqx, op_y + 42.0, True))
        obs[k + 1] = 1.0 if opp_pit else 0.0
        cam_fwd = ((cam_x + VIEW_W) - me_x) if goal_dir > 0.0 else (me_x - cam_x)
        cam_bwd = (me_x - cam_x) if goal_dir > 0.0 else ((cam_x + VIEW_W) - me_x)
        obs[k + 2] = clamp(cam_fwd / VIEW_W, 0.0, 1.0)
        obs[k + 3] = clamp(cam_bwd / VIEW_W, 0.0, 1.0)

        return torch.tensor(obs, dtype=torch.float32).unsqueeze(0), room_changed


def _parse_ckpt_limits(lim_dict: object, ckpt_human_limits: bool) -> HumanLimitsConfig:
    if isinstance(lim_dict, dict) and lim_dict:
        valid = {f.name for f in dataclasses.fields(HumanLimitsConfig)}
        filtered = {k: v for k, v in lim_dict.items() if k in valid}
        if filtered:
            return HumanLimitsConfig(**filtered)
    return HumanLimitsConfig() if ckpt_human_limits else HumanLimitsConfig.raw_parity()


def _resolve_live_limits(ckpt_hl: bool, ckpt_lim: HumanLimitsConfig, cli_no_human: bool) -> HumanLimitsConfig:
    if (not cli_no_human) and ckpt_hl:
        return ckpt_lim if (ckpt_lim.enabled and ckpt_lim.viewport_only) else HumanLimitsConfig()
    # Unrestricted God-Bot: preserve god_live_parity (0-3f OS-lag immunity + 2f clean holds + X-ray sight)
    if (not ckpt_hl) and ckpt_lim.enabled and (not ckpt_lim.viewport_only):
        return ckpt_lim
    return HumanLimitsConfig.raw_parity()


def _load_model(ckpt_path: Path, device: torch.device) -> Tuple[NidhoggActorCritic, int, float, bool, int, HumanLimitsConfig]:
    mtime = ckpt_path.stat().st_mtime
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = load_model_from_ckpt(ckpt, device=device, use_bf16=False, eval_mode=True)
    lim_dict = ckpt.get("limits", {})
    ckpt_human_limits = bool(ckpt.get("human_limits", lim_dict.get("enabled", True) if isinstance(lim_dict, dict) else True))
    ckpt_frame_skip = max(1, int(ckpt.get("frame_skip", 2)))
    ckpt_limits = _parse_ckpt_limits(lim_dict, ckpt_human_limits)
    return model, int(ckpt.get("update", 0)), mtime, ckpt_human_limits, ckpt_frame_skip, ckpt_limits


def main() -> None:
    ap = argparse.ArgumentParser(description="Live Human-Limited Steam Nidhogg.exe All-Maps AI Controller")
    ap.add_argument("--checkpoint", type=str, default="checkpoints/latest.pt")
    ap.add_argument("--no-auto-map", action="store_true", help="Disable per-map specialist auto-routing (always use --checkpoint)")
    ap.add_argument("--player", type=int, default=0, choices=[0, 1], help="0=Yellow (P1), 1=Orange (P2)")
    ap.add_argument("--keys", type=str, default="p1", choices=KEY_CHOICES, help="p1/p2 auto-read Nidhogg controlsPlayer1/2.txt (or explicit preset)")
    ap.add_argument("--frame-skip", type=int, default=0, help="0=auto-match checkpoint (2=30Hz human-limited, 1=60Hz God-Bot), or explicit 1/2")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature when stochastic (e.g. 0.45 for sharp unexploitable mixups)")
    ap.add_argument("--no-human-limits", action="store_true")
    ap.add_argument(
        "--os-lag-frames",
        type=int,
        default=-1,
        help="Compensate software visual delay ring for Win32 SendInput->GameMaker lag (-1 = auto-detect live in-game, or 0..4 fixed)",
    )
    ap.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Inference device: cpu (default, <0.5ms on any PC & 0 GPU VRAM), auto, cuda, or mps",
    )
    ap.add_argument(
        "--no-auto-side",
        action="store_true",
        help="Disable automatic one-shot Yellow/Orange side detection at match start (force --player or F8)",
    )
    ap.add_argument(
        "--flight-log",
        type=str,
        default="logs/live_flight_latest.jsonl",
        help="Path for zero-overhead live match flight log ('none' to disable)",
    )
    args = ap.parse_args()

    ckpt_path = Path(args.checkpoint)
    ckpt_dir = ckpt_path.parent
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = select_device(args.device)
    model_cache: Dict[Path, Tuple[NidhoggActorCritic, int, float, bool, int, HumanLimitsConfig]] = {}

    def get_model(path: Path) -> Tuple[NidhoggActorCritic, int, float, bool, int, HumanLimitsConfig]:
        resolved = path.resolve()
        mt = resolved.stat().st_mtime
        entry = model_cache.get(resolved)
        if entry is None or mt > entry[2] + 0.5:
            entry = _load_model(resolved, device)
            model_cache[resolved] = entry
        return entry

    active_ckpt_path = ckpt_path.resolve()
    active_map_name = "castle"
    model, upd_num, last_mtime, ckpt_human_limits, ckpt_frame_skip, ckpt_limits = get_model(active_ckpt_path)
    use_human_limits = (not args.no_human_limits) and ckpt_human_limits
    eff_frame_skip = args.frame_skip if args.frame_skip > 0 else ckpt_frame_skip
    limits = _resolve_live_limits(ckpt_human_limits, ckpt_limits, args.no_human_limits)
    mode_tag = (
        f"human({limits.vis_delay_min}-{limits.vis_delay_max}f)"
        if (limits.enabled and limits.viewport_only)
        else (f"god-live({limits.vis_delay_min}-{limits.vis_delay_max}f,hold>={limits.min_hold_frames}f,xray)" if limits.enabled else "god-raw(0f,xray)")
    )
    key_map, key_src = resolve_key_binding(args.keys)
    print(f"[NidhoggLive] Loaded {active_ckpt_path.name} (V{model.arch_version}, obs={model.obs_actor_dim}, update {upd_num}, mode={mode_tag}, {60//eff_frame_skip}Hz fs={eff_frame_skip}) on {device}")
    print(f"[NidhoggLive] All 5 Maps supported (Castle, Mines, Clouds, Wilds, Cemetery) | auto_map={not args.no_auto_map}")
    print(f"[NidhoggLive] Controls ({args.keys}, {key_src}): {format_key_binding(key_map)}")
    if args.keys == "p2":
        p1_auto = load_nidhogg_player_controls(1)
        if p1_auto is not None:
            p1_vks = {_key_spec_for(v)[0] for v in p1_auto.values()}
            p2_vks = {_key_spec_for(v)[0] for v in key_map.values()}
            overlap = sorted(p1_vks & p2_vks)
            if overlap:
                ov_str = ", ".join(_key_display_name(vk) for vk in overlap)
                print(f"[NidhoggLive] Note: Your Nidhogg P1 & P2 configs share key(s): {ov_str} (fine on controller; for shared keyboard, set distinct P1/P2 keys in Nidhogg Options -> Controls).")
    print("[NidhoggLive] Hotkeys: F8 = Swap Yellow/Orange | F9 = Pause/Resume AI | F10 or Ctrl+C = Exit")
    log_path = None if str(args.flight_log).strip().lower() in ("", "none", "off", "false") else Path(args.flight_log)
    flight = LiveFlightRecorder(log_path)
    if log_path is not None:
        print(f"[NidhoggLive] Flight Recorder ON -> {log_path}")
    print("[NidhoggLive] Waiting for Steam Nidhogg.exe (Local/Singleplayer match on ANY map — focus game window)...")

    kbd = SafeKeyboardDriver(key_map)
    active_player = args.player
    auto_os_lag = args.os_lag_frames < 0
    init_os_lag = 1 if auto_os_lag else max(0, min(4, args.os_lag_frames))
    bridge = LiveHumanMotorAndObs(pi=active_player, limits=limits, os_lag_frames=init_os_lag)
    flight.meta({
        "ckpt": active_ckpt_path.name,
        "upd": upd_num,
        "arch": int(model.arch_version),
        "obs_dim": int(model.obs_actor_dim),
        "mode": mode_tag,
        "limits": dataclasses.asdict(limits),
        "frame_skip": int(eff_frame_skip),
        "temperature": float(args.temperature),
        "deterministic": bool(args.deterministic),
        "device": str(device),
        "keys_arg": args.keys,
        "keys_src": key_src,
        "keys_map": format_key_binding(key_map),
        "init_player": int(active_player),
        "auto_os_lag": bool(auto_os_lag),
        "init_os_lag": int(init_os_lag),
    })
    hx = model.init_hidden(1, device)
    paused = False
    f8_was_down = False
    f9_was_down = False
    tick = 0
    desired_mask = 0
    last_brain: dict = {}
    send_warned = False
    # One-shot multi-signal input-response side detector (auto-locks in <1s per match, NEVER flips mid-match!)
    corr_score = [0.0, 0.0]
    prev_p_state: Dict[int, Tuple[float, float, int, bool, int]] = {}
    sent_hist: deque = deque([0] * 10, maxlen=10)
    lag_samples: deque = deque(maxlen=21)
    last_logged_lag: int = -1
    manual_side_lock = bool(args.no_auto_side)
    was_in_cutscene = False
    online_locked = False
    online_streak = 0
    offline_streak = 0
    last_sys_frame = -1
    last_frame_time = time.perf_counter()
    last_reload_check = time.perf_counter()
    last_status = 0.0

    reader = NidhoggMemoryReader()
    # Enable 1ms Windows multimedia timer resolution so sub-ms polling catches every 60Hz frame with <1ms jitter!
    winmm = None
    try:
        winmm = ctypes.windll.winmm
        winmm.timeBeginPeriod(1)
    except Exception:
        winmm = None
    try:
        while not reader.attach():
            if user32.GetAsyncKeyState(VK_F10) & 0x8000:
                return
            time.sleep(0.5)
        print(f"[NidhoggLive] Attached to Nidhogg.exe (PID={reader.pid})! Enter any offline/local match & focus Nidhogg window.")
        flight.event("attached", pid=int(reader.pid or 0))

        while True:
            t0 = time.perf_counter()

            # Hotkey checks
            if user32.GetAsyncKeyState(VK_F10) & 0x8000:
                print("\n[NidhoggLive] F10 pressed — releasing keys and exiting.")
                break
            f8_down = bool(user32.GetAsyncKeyState(VK_F8) & 0x8000)
            if f8_down and not f8_was_down:
                kbd.release_all()
                active_player = 1 - active_player
                bridge.set_player(active_player)
                bridge.reset()
                corr_score = [0.0, 0.0]
                manual_side_lock = True
                hx = model.init_hidden(1, device)
                side_str = "Yellow (P0, Goal -> RIGHT)" if active_player == 0 else "Orange (P1, Goal <- LEFT)"
                print(f"\n[NidhoggLive] Manual swap (F8) -> AI controlling {side_str}")
                flight.event("side_swap_manual", active_player=int(active_player))
            f8_was_down = f8_down
            f9_down = bool(user32.GetAsyncKeyState(VK_F9) & 0x8000)
            if f9_down and not f9_was_down:
                paused = not paused
                if paused:
                    kbd.release_all()
                print(f"\n[NidhoggLive] AI {'PAUSED' if paused else 'RESUMED'} (F9)")
            f9_was_down = f9_down

            # Hot-reload active checkpoint every 10s whenever a newer backup arrives!
            if (t0 - last_reload_check) > 10.0:
                last_reload_check = t0
                try:
                    mt = active_ckpt_path.stat().st_mtime
                    if mt > last_mtime + 0.5:
                        model, upd_num, last_mtime, ck_hl, ckpt_fs, ck_lim = get_model(active_ckpt_path)
                        limits = _resolve_live_limits(ck_hl, ck_lim, args.no_human_limits)
                        bridge.set_limits(limits)
                        if args.frame_skip <= 0:
                            eff_frame_skip = ckpt_fs
                        hx = model.init_hidden(1, device)
                        print(f"\n[NidhoggLive] Hot-reloaded NEW checkpoint {active_ckpt_path.name} -> update {upd_num} ({60//eff_frame_skip}Hz, delay={limits.vis_delay_min}-{limits.vis_delay_max}f, hold>={limits.min_hold_frames}f)!")
                except Exception:
                    pass

            if paused or not is_pid_foreground(reader.pid):
                kbd.release_all()
                if (t0 - last_status) > 3.0:
                    last_status = t0
                    state_msg = "PAUSED (press F9)" if paused else "Click the Nidhogg game window to focus it"
                    print(f"[NidhoggLive] {state_msg}...                      ", end="\r")
                time.sleep(0.05)
                continue

            snap = reader.read_snapshot()
            # Online Anti-Cheat Safeguard: strictly local/offline play only!
            # NOTE: Multiplayer -> Local uses room 4 (rOnlineLobby) with System.localLobby=1 & dp_net_is_online_hx=0,
            # so snap.is_online cleanly allows Multiplayer -> Local while blocking real online play!
            if snap is not None:
                if snap.is_online:
                    online_streak += 1
                    offline_streak = 0
                    # Require 3 consecutive polls (~50ms) so a 1-frame torn read during room load never false-triggers!
                    if online_streak >= 3 and not online_locked:
                        kbd.release_all()
                        reason = f" ({snap.online_reason})" if getattr(snap, "online_reason", "") else ""
                        print(f"\n[SAFEGUARD] Online match/lobby detected{reason} — NidhoggAI is strictly disabled for online play!")
                        print("[SAFEGUARD] Return to the offline Main Menu or Local Multiplayer to re-enable.")
                        online_locked = True
                else:
                    online_streak = 0
                    offline_streak += 1
                    if online_locked and offline_streak >= 5:
                        online_locked = False
                        print("\n[SAFEGUARD] Offline/Local session verified — practice re-enabled.")

            if online_locked:
                kbd.release_all()
                if (t0 - last_status) > 3.0:
                    last_status = t0
                    print("[SAFEGUARD] DISABLED (online session active — return to offline Main Menu)...   ", end="\r")
                time.sleep(0.1)
                continue

            if snap is None or snap.room_id not in ALL_ROOM_NAMES:
                kbd.release_all()
                if bridge.last_room_idx != -1:
                    bridge.reset()
                    bridge.last_room_idx = -1
                    last_sys_frame = -1
                    corr_score = [0.0, 0.0]
                    prev_p_state.clear()
                    lag_samples.clear()
                    manual_side_lock = bool(args.no_auto_side)
                    was_in_cutscene = False
                    hx = model.init_hidden(1, device)
                if (t0 - last_status) > 3.0:
                    last_status = t0
                    rid = snap.room_id if snap else -1
                    print(f"[NidhoggLive] Waiting for match (Castle/Mines/Clouds/Wilds/Cemetery; room_id={rid})...", end="\r")
                time.sleep(0.05)
                continue

            # Auto-route to the matching map specialist checkpoint (0 Castle Elo loss!)
            if not args.no_auto_map:
                det_map, spec_ckpt = resolve_map_checkpoint(
                    snap.room_id, ckpt_dir, fallback=ckpt_path, prefer_unrestricted=(not use_human_limits)
                )
                if det_map is not None and spec_ckpt is not None and spec_ckpt.resolve() != active_ckpt_path:
                    active_ckpt_path = spec_ckpt.resolve()
                    active_map_name = det_map
                    model, upd_num, last_mtime, ck_hl, ckpt_fs, ck_lim = get_model(active_ckpt_path)
                    limits = _resolve_live_limits(ck_hl, ck_lim, args.no_human_limits)
                    bridge.set_limits(limits)
                    if args.frame_skip <= 0:
                        eff_frame_skip = ckpt_fs
                    hx = model.init_hidden(1, device)
                    print(f"\n[NidhoggLive] Map [{det_map.upper()}] -> routed to specialist {active_ckpt_path.name} (upd={upd_num}, {60//eff_frame_skip}Hz, delay={limits.vis_delay_min}-{limits.vis_delay_max}f)!")
                    flight.event("map_route", map=det_map, ckpt=active_ckpt_path.name, upd=int(upd_num), fs=int(eff_frame_skip))
                elif det_map is not None:
                    active_map_name = det_map

            # Lock cleanly to exact 60.0 Hz Nidhogg.exe sys_frame (prevents drift & pause-menu GRU corruption!)
            dsf = 1
            if snap.sys_frame > 0:
                if snap.sys_frame == last_sys_frame:
                    if (t0 - last_frame_time) > 0.15:
                        kbd.release_all()
                    time.sleep(0.0005)
                    continue
                if last_sys_frame > 0 and snap.sys_frame < last_sys_frame:
                    bridge.reset()
                    bridge.last_room_idx = -1
                    corr_score = [0.0, 0.0]
                    prev_p_state.clear()
                    lag_samples.clear()
                    manual_side_lock = bool(args.no_auto_side)
                    was_in_cutscene = False
                    hx = model.init_hidden(1, device)
                    flight.event("sys_frame_reset", prev_sf=int(last_sys_frame), new_sf=int(snap.sys_frame))
                    dsf = 1
                elif last_sys_frame > 0:
                    dsf = int(snap.sys_frame - last_sys_frame)
                last_sys_frame = snap.sys_frame
                last_frame_time = t0
            else:
                dsf = 0

            # One-Shot Multi-Signal Side Auto-Detector (runs ONCE at match start, locks permanently for entire match!)
            # Handles Nidhogg Local Multiplayer / rematch Yellow<->Orange side assignments with 0 mid-match flips!
            in_cutscene = any(p.state == 93 for p in snap.players)
            if was_in_cutscene and not in_cutscene:
                corr_score = [0.0, 0.0]
                manual_side_lock = bool(args.no_auto_side)
            was_in_cutscene = in_cutscene
            both_alive = len(snap.players) >= 2 and all(
                (not _is_collapsing_or_stabbed(p.state)) and p.state not in (23, 79, 93) for p in snap.players
            )
            if not manual_side_lock and both_alive:
                # 1) Compare horizontal motion / air-drift response to keys sent 1f ago (true ~1f Win32->GM lag)
                lag_mask = sent_hist[1]
                cmd_dir = (1 if (lag_mask & (1 << BUTTON_RIGHT)) else 0) - (1 if (lag_mask & (1 << BUTTON_LEFT)) else 0)
                if cmd_dir != 0:
                    corr_score[0] *= 0.96
                    corr_score[1] *= 0.96
                    for p in snap.players:
                        prev = prev_p_state.get(p.player_idx)
                        if prev is None:
                            continue
                        px0, vx0, st0, g0, _ = prev
                        dvx = p.hspd - vx0
                        if (p.hspd * cmd_dir) > 0.15 or (dvx * cmd_dir) > 0.15:
                            corr_score[p.player_idx] += 1.0
                        elif (p.hspd * cmd_dir) < -0.15:
                            corr_score[p.player_idx] -= 0.7
                # 2) Compare discrete Jump / Attack / Stance transitions (+3.0 strong unambiguous signal!)
                for p in snap.players:
                    prev = prev_p_state.get(p.player_idx)
                    if prev is None:
                        continue
                    _, _, st0, _, stance0 = prev
                    ev_b = -1
                    gp = 0
                    if st0 != p.state and p.state in (43, 44, 11):
                        ev_b, gp = BUTTON_JUMP, 1
                    elif st0 != p.state and p.state in (48, 67, 14, 49, 70, 72, 73):
                        ev_b, gp = BUTTON_ATTACK, 1
                    elif st0 == 29 and p.state == 29 and p.stance != stance0:
                        s_ord = {2: 0, 3: 1, 1: 2}
                        if p.stance in s_ord and stance0 in s_ord:
                            ev_b = BUTTON_UP if s_ord[p.stance] > s_ord[stance0] else BUTTON_DOWN
                            gp = 0
                    if ev_b >= 0:
                        bit = 1 << ev_b
                        if any((sent_hist[k] & bit) and not (sent_hist[k + 1] & bit) for k in range(gp, gp + 4)):
                            corr_score[p.player_idx] += 3.0
                other = 1 - active_player
                if corr_score[active_player] > corr_score[other] + 6.0 and corr_score[active_player] > 6.0:
                    manual_side_lock = True  # Confirmed current side -> permanently locked for match!
                    side_str = "Yellow (P0, Goal -> RIGHT)" if active_player == 0 else "Orange (P1, Goal <- LEFT)"
                    print(f"\n[NidhoggLive] Verified keys control {side_str} — locked for match.")
                    flight.event("side_lock_auto", active_player=int(active_player), swapped=False, scores=[round(corr_score[0], 1), round(corr_score[1], 1)])
                elif corr_score[other] > corr_score[active_player] + 6.0 and corr_score[other] > 6.0:
                    kbd.release_all()
                    active_player = other
                    bridge.set_player(active_player)
                    bridge.reset()
                    hx = model.init_hidden(1, device)
                    sc_snap = [round(corr_score[0], 1), round(corr_score[1], 1)]
                    corr_score = [0.0, 0.0]
                    lag_samples.clear()
                    last_logged_lag = -1
                    manual_side_lock = True  # Swapped + permanently locked -> never flips mid-match!
                    side_str = "Yellow (P0, Goal -> RIGHT)" if active_player == 0 else "Orange (P1, Goal <- LEFT)"
                    print(f"\n[NidhoggLive] Auto-detected keys control {side_str}! Swapped & locked for match.")
                    flight.event("side_lock_auto", active_player=int(active_player), swapped=True, scores=sc_snap)

            # Exact Live Auto-Calibration of Win32 SendInput -> GameMaker OS input lag (0..4 frames):
            # Only calibrate AFTER side is locked (or confirmed) so we never calibrate against the human's actions!
            if auto_os_lag and manual_side_lock and not in_cutscene:
                for p in snap.players:
                    if p.player_idx != active_player or _is_collapsing_or_stabbed(p.state) or p.state in (23, 79, 93):
                        continue
                    prev = prev_p_state.get(p.player_idx)
                    if prev is None:
                        continue
                    _, _, st0, g0, stance0 = prev
                    event_btn = -1
                    gm_pipe = 0
                    if st0 != p.state and p.state in (43, 44, 11):
                        event_btn = BUTTON_JUMP
                        gm_pipe = 1
                    elif st0 != p.state and p.state in (48, 67, 14, 49, 70, 72, 73):
                        event_btn = BUTTON_ATTACK
                        gm_pipe = 1
                    elif st0 == 29 and p.state == 29 and p.stance != stance0:
                        # Exact Nidhogg stance enum: LOW=2 (0), MID=3 (1), HIGH=1 (2)
                        s_ord = {2: 0, 3: 1, 1: 2}
                        if p.stance in s_ord and stance0 in s_ord:
                            event_btn = BUTTON_UP if s_ord[p.stance] > s_ord[stance0] else BUTTON_DOWN
                            gm_pipe = 0
                    if event_btn >= 0:
                        bit = 1 << event_btn
                        for k in range(gm_pipe, 6):
                            if (sent_hist[k] & bit) and not (sent_hist[k + 1] & bit):
                                true_os_lag = max(0, min(4, k - gm_pipe))
                                lag_samples.append(true_os_lag)
                                if len(lag_samples) >= 5:
                                    s_sorted = sorted(lag_samples)
                                    med = int(s_sorted[len(s_sorted) // 2])
                                    if med != bridge.os_lag_frames or (last_logged_lag == -1 and len(lag_samples) == 5):
                                        bridge.os_lag_frames = med
                                        last_logged_lag = med
                                        cal_note = (
                                            f"total human delay stays exact {bridge.cfg.vis_delay_min}-{bridge.cfg.vis_delay_max}f"
                                            if (bridge.cfg.enabled and bridge.cfg.viewport_only)
                                            else (f"synced live God-Bot obs delay={min(bridge.cfg.vis_delay_max, max(bridge.cfg.vis_delay_min, med))}f, ring=0f" if bridge.cfg.enabled else "raw 0f mode")
                                        )
                                        print(
                                            f"\n[NidhoggLive] Auto-calibrated OS input lag -> {med}f (~{med * 16.7:.0f}ms) "
                                            f"from {len(lag_samples)} live actions ({cal_note})!"
                                        )
                                        flight.event("os_lag_cal", med=int(med), samples=list(lag_samples), btn=int(event_btn))
                                break

            for p in snap.players:
                prev_p_state[p.player_idx] = (p.x, p.hspd, p.state, p.on_ground, p.stance)

            res = bridge.push_snapshot_and_build_obs(snap)
            if res is None:
                kbd.release_all()
                continue
            obs_t, room_changed = res
            if room_changed:
                rname = ALL_ROOM_NAMES[snap.room_id]
                print(f"\n[NidhoggLive] Active in [{active_map_name.upper()}] {rname} (ckpt={active_ckpt_path.name}, upd={upd_num}, human_limits={limits.enabled})")
                flight.event("room_enter", rid=int(snap.room_id), room=rname, map=active_map_name, pi=int(active_player), ckpt=active_ckpt_path.name)

            inf_ms = 0.0
            if tick % max(1, eff_frame_skip) == 0:
                t_inf0 = time.perf_counter()
                with torch.no_grad():
                    act, _, ent_t, _, hx = model.forward_step(
                        obs_t.to(device), None, hx,
                        deterministic=args.deterministic, temperature=args.temperature,
                        need_logp=False, need_entropy=(log_path is not None),
                        save_logits=(log_path is not None),
                    )
                    # Map canonical factored action using actual goal direction (0=RIGHT, 1=LEFT)!
                    side_idx = 0 if bridge.goal_dir > 0.0 else 1
                    pair = torch.zeros((1, 2, 4), dtype=torch.long)
                    pair[0, side_idx] = act[0].cpu()
                    desired_mask = int(factored_to_raw_masks(pair)[0, side_idx].item())
                    if log_path is not None and getattr(model, "_last_logits", None) is not None:
                        lg = model._last_logits[0].cpu()
                        temp = max(1e-4, float(args.temperature)) if (not args.deterministic and args.temperature > 0.0) else 1.0
                        sl = lg / temp
                        ph = F.softmax(sl[0:3], dim=-1).tolist()
                        pv = F.softmax(sl[3:6], dim=-1).tolist()
                        pj = float(F.softmax(sl[6:8], dim=-1)[1].item())
                        pa = float(F.softmax(sl[8:10], dim=-1)[1].item())
                        last_brain = {
                            "ph": [round(x, 2) for x in ph],
                            "pv": [round(x, 2) for x in pv],
                            "pj": round(pj, 2),
                            "pa": round(pa, 2),
                            "ent": round(float(ent_t[0].item()), 2) if ent_t is not None else 0.0,
                        }
                inf_ms = (time.perf_counter() - t_inf0) * 1000.0

            actual_mask = bridge.filter_motor(desired_mask)
            sent_hist.appendleft(actual_mask)
            send_res = kbd.apply_mask(actual_mask)
            if send_res is not None and send_res[0] != send_res[1]:
                flight.event("sendinput_fail", sent=send_res[0], expected=send_res[1], err=send_res[2], mask=_mask_to_str(actual_mask))
                if not send_warned:
                    send_warned = True
                    print(f"\n[WARN] Win32 SendInput only delivered {send_res[0]}/{send_res[1]} keys (err={send_res[2]}) — is Nidhogg running as Administrator?")

            if log_path is not None:
                ov = obs_t[0]
                p_recs = {}
                for p in snap.players:
                    p_recs[f"p{p.player_idx}"] = {
                        "x": round(p.x, 1), "y": round(p.y, 1),
                        "vx": round(p.hspd, 2), "vy": round(p.vspd, 2),
                        "f": 1 if p.facing >= 0 else -1,
                        "st": int(p.state), "stc": int(p.stance),
                        "g": 1 if p.on_ground else 0,
                        "sw": 1 if p.has_weapon else 0,
                        "wv": 1 if p.weap_visible else 0,
                        "wx": round(p.weapon_x, 1), "wy": round(p.weapon_y, 1),
                    }
                frec = {
                    "tk": int(tick), "sf": int(snap.sys_frame), "dsf": int(dsf),
                    "inf": round(inf_ms, 2),
                    "rid": int(snap.room_id), "row": int(snap.leading_player),
                    "cam": [round(bridge.cam_x, 1), round(bridge.cam_y, 1)],
                    "pi": int(active_player), "gd": 1 if bridge.goal_dir > 0 else -1,
                    "ol": int(bridge.os_lag_frames), "rd": int(bridge.last_reported_delay), "rg": int(bridge.last_ring_delay),
                    "cs": [round(corr_score[0], 1), round(corr_score[1], 1)],
                    **p_recs,
                    "nw": len(snap.weapons),
                    "fly": [[round(w.x, 1), round(w.y, 1), round(w.hspd, 1), int(w.player_idx)] for w in snap.weapons if w.kind == "flying"][:2],
                    "ob": {
                        "mv": round(float(ov[16].item()), 1),
                        "ov": round(float(ov[44].item()), 1),
                        "oh": int(bridge.last_op_hide),
                        "dx": round(float(ov[72].item()) * 160.0, 1),
                        "dy": round(float(ov[73].item()) * 100.0, 1),
                        "sw": int(ov[76].item() > 0.5),
                        "pf": [int(ov[184].item() > 0.5), int(ov[187].item() > 0.5), int(ov[190].item() > 0.5), int(ov[193].item() > 0.5)],
                        "wf": int(ov[96].item() > 0.5),
                        "e0": _mask_to_str(bridge.eff_ring[0]),
                    },
                    "br": last_brain,
                    "des": _mask_to_str(desired_mask),
                    "act": _mask_to_str(actual_mask),
                    "hld": _mask_to_str(kbd.held_mask),
                }
                if send_res is not None:
                    frec["si"] = [send_res[0], send_res[1], send_res[2]]
                flight.frame(frec)
            if (t0 - last_status) > 1.5:
                last_status = t0
                rname = ALL_ROOM_NAMES[snap.room_id]
                btns = "".join(c for b, c in enumerate("LRUDJA") if actual_mask & (1 << b)) or "."
                dir_tag = "Y(P0)->" if active_player == 0 else "<-O(P1)"
                print(
                    f"[NidhoggLive] PLAYING ({dir_tag}) | [{active_map_name[:3].upper()}] {rname:16s} | upd={upd_num} | keys={btns:6s} | p={len(snap.players)}   ",
                    end="\r",
                )
            tick += 1

            # Fallback 60 Hz sleep only if sys_frame wasn't readable; otherwise 0.5ms phase-locked poll
            if snap.sys_frame <= 0:
                dt = time.perf_counter() - t0
                rem = (1.0 / 60.0) - dt
                if rem > 0.0005:
                    time.sleep(rem)
            else:
                time.sleep(0.0005)
    except KeyboardInterrupt:
        print("\n[NidhoggLive] Interrupted — releasing keys.")
    finally:
        kbd.release_all()
        flight.event("shutdown", ticks=int(tick))
        flight.close()
        if winmm is not None:
            try:
                winmm.timeEndPeriod(1)
            except Exception:
                pass
        reader.close()


if __name__ == "__main__":
    main()
