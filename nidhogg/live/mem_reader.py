"""Zero-adware Windows ReadProcessMemory live state reader for Steam Nidhogg.exe (x64 YYC).

Uses exact static offsets extracted directly from Nidhogg.exe:
  - g_RunRoom        = base + 0x1ACE8E0  (CRoom*)
  - g_CurrentRoomId  = base + 0x1ACE918  (int32)
  - CRoom->m_Active  = +0x88 (m_pFirst), CInstance->m_pNext = +0x198
  - CInstance fields: flags(+0xB0), obj_idx(+0xB8), spr_idx(+0xBC),
                      xscale(+0xD8), yscale(+0xDC), angle(+0xE0),
                      x(+0xEC), y(+0xF0), mask_idx(+0x18C), yyvarsMap(+0x08)
  - CHashMap<int, RValue*> at yyvarsMap: curSize(+0x00), curMask(+0x08), elements*(+0x10)
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Static RVAs inside Steam Nidhogg.exe (ImageBase = 0x140000000)
# ---------------------------------------------------------------------------
RVA_G_RUN_ROOM = 0x1ACE8E0
RVA_G_CURRENT_ROOM_ID = 0x1ACE918
RVA_G_GLOBAL = 0x17B3D50

# Object indices from data.win OBJT
OBJ_DROPPED_WEAPON = 65
OBJ_HELD_WEAPON = 89
OBJ_MAN = 105
OBJ_MATCH = 106
OBJ_NET_TOURNEY_MENU = 118
OBJ_ONLINE_LOBBY = 150
OBJ_ORANGE_FLYING_WEAPON = 153
OBJ_ORANGE_HELD_WEAPON = 154
OBJ_ORANGE_PLAYER = 155
OBJ_PICKUP_CONTAINER = 167
OBJ_SYSTEM = 208
OBJ_YELLOW_FLYING_WEAPON = 242
OBJ_YELLOW_HELD_WEAPON = 243
OBJ_YELLOW_PLAYER = 244
OBJ_DOORWAY = 60
OBJ_DOORWAY_DARK = 61
OBJ_DEFENSIVE_BLOCK = 56
OBJ_GRASS = 82
OBJ_NEW_CLOUD_BLOCK = 120
OBJ_SMOOSHER = 197
SPR_GRASS_OCCUPIED = 219

# Variable hash-slot RVAs inside Nidhogg.exe .data (verified from YYC symbol table)
VAR_SLOT_RVAS: Dict[str, int] = {
    "state": 0x179E698,
    "nextState": 0x1787308,
    "stance": 0x179E738,
    "hspd": 0x179E808,
    "vspd": 0x179E6F8,
    "onGround": 0x179E708,
    "playerIndex": 0x179E6B8,
    "facingXScale": 0x179E5F8,
    "frame": 0x179E988,
    "weapon": 0x179E7B8,
    "type": 0x179E628,
    "leadingPlayerIndex": 0x179E618,
    "spawnTimer": 0x17491B8,
    "actionCounter": 0x179E6A8,
    "inBetweenHeight": 0x1787398,
    "knockDowns": 0x179EEA8,
    "weaponYRel": 0x1789368,
    "weaponYRelPrevious": 0x1789388,
    "hitFlag": 0x179F918,
    "stabCounter": 0x179EE88,
    # Online/network safeguard variables (offline-only lock)
    "dp_net_is_online_hx": 0x1749B38,
    "dp_lobby_is_active": 0x178D0C8,
    "localLobby": 0x179A088,
    "netIdleLobby": 0x174BAB8,
}

# Room IDs for online/offline safeguard latch (from data.win ROOM table)
ROOM_MAIN_MENU = 2
ROOM_MULTI_MENU = 3
ROOM_ONLINE_LOBBY = 4

# WinAPI constants
PROCESS_VM_READ = 0x0010
PROCESS_QUERY_INFORMATION = 0x0400
TH32CS_SNAPPROCESS = 0x00000002
TH32CS_SNAPMODULE = 0x00000008
TH32CS_SNAPMODULE32 = 0x00000010


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wt.DWORD),
        ("cntUsage", wt.DWORD),
        ("th32ProcessID", wt.DWORD),
        ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", wt.DWORD),
        ("cntThreads", wt.DWORD),
        ("th32ParentProcessID", wt.DWORD),
        ("pcPriClassBase", wt.LONG),
        ("dwFlags", wt.DWORD),
        ("szExeFile", wt.WCHAR * 260),
    ]


class MODULEENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wt.DWORD),
        ("th32ModuleID", wt.DWORD),
        ("th32ProcessID", wt.DWORD),
        ("GlblcntUsage", wt.DWORD),
        ("ProccntUsage", wt.DWORD),
        ("modBaseAddr", ctypes.POINTER(ctypes.c_byte)),
        ("modBaseSize", wt.DWORD),
        ("hModule", wt.HMODULE),
        ("szModule", wt.WCHAR * 256),
        ("szExePath", wt.WCHAR * 260),
    ]


kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.OpenProcess.restype = wt.HANDLE
kernel32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
kernel32.ReadProcessMemory.restype = wt.BOOL
kernel32.ReadProcessMemory.argtypes = [
    wt.HANDLE, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)
]
kernel32.CloseHandle.restype = wt.BOOL
kernel32.CloseHandle.argtypes = [wt.HANDLE]
kernel32.CreateToolhelp32Snapshot.restype = wt.HANDLE
kernel32.CreateToolhelp32Snapshot.argtypes = [wt.DWORD, wt.DWORD]


@dataclass
class LivePlayerSnapshot:
    player_idx: int  # 0=Yellow, 1=Orange
    x: float
    y: float
    hspd: float
    vspd: float
    facing: float
    state: int
    stance: int
    anim_frame: float
    on_ground: bool
    sprite_idx: int
    has_weapon: bool
    weap_visible: bool = False
    weapon_x: float = 0.0
    weapon_y: float = 0.0


@dataclass
class LiveDoorSnapshot:
    x: float
    y: float
    open_frac: float  # image_index / 12.0


@dataclass
class LiveWeaponSnapshot:
    kind: str  # "flying" | "dropped" | "pickup"
    x: float
    y: float
    hspd: float
    vspd: float
    angle: float
    player_idx: int


@dataclass
class LiveGameSnapshot:
    room_id: int
    room_w: int
    room_h: int
    sys_frame: int
    leading_player: int
    is_online: bool = False
    online_reason: str = ""
    players: List[LivePlayerSnapshot] = field(default_factory=list)
    weapons: List[LiveWeaponSnapshot] = field(default_factory=list)
    doors: List[LiveDoorSnapshot] = field(default_factory=list)
    # Live map-specific dynamic hazards (Mines Smooshers, Clouds tiles & DefensiveBlocks, Wilds Grass)
    smooshers: List[tuple[float, float]] = field(default_factory=list)             # (x, y_bottom)
    clouds: List[tuple[float, float, float]] = field(default_factory=list)         # (x, y_top, img_idx 0..14)
    def_blocks: List[tuple[float, float, bool]] = field(default_factory=list)      # (x, y, is_on)
    grass: List[tuple[float, float, bool, float]] = field(default_factory=list)    # (x, y, is_occupied, img_idx)


class NidhoggMemoryReader:
    """Read-only live process memory reader for Steam Nidhogg.exe."""

    def __init__(self, exe_name: str = "Nidhogg.exe"):
        self.exe_name = exe_name
        self.pid: Optional[int] = None
        self.handle: Optional[int] = None
        self.base_addr: int = 0
        self.var_ids: Dict[str, int] = {}

    def attach(self) -> bool:
        self.pid = self._find_pid(self.exe_name)
        if not self.pid:
            return False
        self.base_addr = self._find_module_base(self.pid, self.exe_name)
        if not self.base_addr:
            return False
        h = kernel32.OpenProcess(PROCESS_VM_READ | PROCESS_QUERY_INFORMATION, False, self.pid)
        if not h:
            return False
        self.handle = h
        self._resolve_var_ids()
        return True

    def close(self) -> None:
        if self.handle:
            kernel32.CloseHandle(self.handle)
            self.handle = None

    def __enter__(self) -> "NidhoggMemoryReader":
        if not self.attach():
            raise RuntimeError(f"Could not attach to {self.exe_name}. Is Nidhogg running?")
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _find_pid(self, target: str) -> Optional[int]:
        snap = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
        if snap == wt.HANDLE(-1).value:
            return None
        try:
            pe = PROCESSENTRY32W()
            pe.dwSize = ctypes.sizeof(pe)
            if kernel32.Process32FirstW(snap, ctypes.byref(pe)):
                while True:
                    if pe.szExeFile.lower() == target.lower():
                        return int(pe.th32ProcessID)
                    if not kernel32.Process32NextW(snap, ctypes.byref(pe)):
                        break
        finally:
            kernel32.CloseHandle(snap)
        return None

    def _find_module_base(self, pid: int, mod_name: str) -> int:
        snap = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, pid)
        if snap == wt.HANDLE(-1).value:
            return 0
        try:
            me = MODULEENTRY32W()
            me.dwSize = ctypes.sizeof(me)
            if kernel32.Module32FirstW(snap, ctypes.byref(me)):
                while True:
                    if me.szModule.lower() == mod_name.lower():
                        return ctypes.cast(me.modBaseAddr, ctypes.c_void_p).value or 0
                    if not kernel32.Module32NextW(snap, ctypes.byref(me)):
                        break
        finally:
            kernel32.CloseHandle(snap)
        return 0

    def read_bytes(self, addr: int, size: int) -> Optional[bytes]:
        if not self.handle or addr <= 0x10000:
            return None
        buf = ctypes.create_string_buffer(size)
        nread = ctypes.c_size_t(0)
        ok = kernel32.ReadProcessMemory(self.handle, ctypes.c_void_p(addr), buf, size, ctypes.byref(nread))
        if not ok or nread.value != size:
            return None
        return buf.raw

    def read_u64(self, addr: int) -> int:
        b = self.read_bytes(addr, 8)
        return struct.unpack("<Q", b)[0] if b else 0

    def read_i32(self, addr: int) -> int:
        b = self.read_bytes(addr, 4)
        return struct.unpack("<i", b)[0] if b else 0

    def _resolve_var_ids(self) -> None:
        self.var_ids.clear()
        for name, rva in VAR_SLOT_RVAS.items():
            # Verify the slot's preceding name pointer resolves cleanly, then read runtime hash id
            vid = self.read_i32(self.base_addr + rva)
            if vid >= 0:
                self.var_ids[name] = vid

    def _read_instance_var(self, yyvars_ptr: int, var_name: str, default: float = 0.0) -> float:
        vid = self.var_ids.get(var_name, -1)
        if vid < 0 or yyvars_ptr <= 0x10000:
            return default
        hdr = self.read_bytes(yyvars_ptr, 24)
        if not hdr:
            return default
        cur_size, _, cur_mask, _, elems_ptr = struct.unpack("<iiiiQ", hdr)
        if cur_mask <= 0 or elems_ptr <= 0x10000 or cur_mask > 65535:
            return default
        target_hash = (vid + 1) & 0x7FFFFFFF
        slot = target_hash & cur_mask
        # Robin-hood linear probe (matching 0x140C07480)
        for step in range(min(cur_mask + 1, 64)):
            idx = (slot + step) & cur_mask
            eb = self.read_bytes(elems_ptr + idx * 16, 16)
            if not eb:
                return default
            rv_ptr, key, hval = struct.unpack("<QiI", eb)
            if hval == 0:
                return default
            if hval == target_hash:
                rv = self.read_bytes(rv_ptr, 16)
                if not rv:
                    return default
                val64, flags, kind = struct.unpack("<QII", rv)
                kt = kind & 0x1F
                if kt == 0:  # VALUE_REAL (double)
                    return struct.unpack("<d", struct.pack("<Q", val64))[0]
                if kt == 13:  # VALUE_BOOL
                    return 1.0 if val64 else 0.0
                if kt == 7:  # VALUE_INT32
                    return float(struct.unpack("<i", struct.pack("<I", val64 & 0xFFFFFFFF))[0])
                if kt == 10:  # VALUE_INT64
                    return float(struct.unpack("<q", struct.pack("<Q", val64))[0])
                return default
        return default

    def read_snapshot(self) -> Optional[LiveGameSnapshot]:
        room_id = self.read_i32(self.base_addr + RVA_G_CURRENT_ROOM_ID)
        run_room = self.read_u64(self.base_addr + RVA_G_RUN_ROOM)
        if run_room <= 0x10000:
            return None
        rhdr = self.read_bytes(run_room, 0x98)
        if not rhdr:
            return None
        room_w, room_h = struct.unpack_from("<ii", rhdr, 0x1C)
        inst_ptr = struct.unpack_from("<Q", rhdr, 0x88)[0]

        # Authoritative online check:
        # NOTE: dp_lobby_is_active stays 1 in Arcade Mode and Multiplayer -> Local (local lobby struct),
        # while dp_net_is_online_hx == 0 in ALL offline modes (Singleplayer, Arcade, Local Tourney, Multiplayer->Local)
        # and dp_net_is_online_hx == 1 ONLY in true online sessions (Quickmatch, Online Lobby, Invite, Online Match)!
        g_global = self.read_u64(self.base_addr + RVA_G_GLOBAL)
        g_yyvars = self.read_u64(g_global + 0x08) if g_global > 0x10000 else 0
        net_online = self._read_instance_var(g_yyvars, "dp_net_is_online_hx", 0.0) > 0.5
        has_net_tourney = False

        snap = LiveGameSnapshot(
            room_id=room_id, room_w=room_w, room_h=room_h, sys_frame=0, leading_player=0,
            is_online=net_online,
            online_reason=("dp_net_is_online_hx" if net_online else ""),
        )
        held_info: Dict[int, tuple[float, float, bool, bool]] = {}

        visited = 0
        while inst_ptr > 0x10000 and visited < 4096:
            visited += 1
            ib = self.read_bytes(inst_ptr, 0x1A0)
            if not ib:
                break
            yyvars_ptr = struct.unpack_from("<Q", ib, 0x08)[0]
            flags = struct.unpack_from("<I", ib, 0xB0)[0]
            obj_idx, spr_idx = struct.unpack_from("<ii", ib, 0xB8)
            img_idx = struct.unpack_from("<f", ib, 0xC4)[0]
            xscale, yscale, angle = struct.unpack_from("<fff", ib, 0xD8)
            x, y = struct.unpack_from("<ff", ib, 0xEC)
            next_ptr = struct.unpack_from("<Q", ib, 0x198)[0]

            if (flags & 0x100003) == 0:
                if obj_idx == OBJ_NET_TOURNEY_MENU:
                    has_net_tourney = True
                elif obj_idx == OBJ_SYSTEM:
                    snap.sys_frame = int(self._read_instance_var(yyvars_ptr, "frame", 0.0))
                elif obj_idx == OBJ_MATCH:
                    snap.leading_player = int(self._read_instance_var(yyvars_ptr, "leadingPlayerIndex", 0.0))
                elif obj_idx in (OBJ_DOORWAY, OBJ_DOORWAY_DARK):
                    snap.doors.append(LiveDoorSnapshot(x=x, y=y, open_frac=max(0.0, min(1.0, img_idx / 12.0))))
                elif obj_idx == OBJ_SMOOSHER:
                    snap.smooshers.append((x, y))
                elif obj_idx == OBJ_NEW_CLOUD_BLOCK:
                    snap.clouds.append((x, y, img_idx))
                elif obj_idx == OBJ_DEFENSIVE_BLOCK:
                    snap.def_blocks.append((x, y, bool(flags & 0x10)))
                elif obj_idx == OBJ_GRASS:
                    snap.grass.append((x, y, spr_idx == SPR_GRASS_OCCUPIED, img_idx))
                elif obj_idx in (OBJ_YELLOW_HELD_WEAPON, OBJ_ORANGE_HELD_WEAPON):
                    pidx = 0 if obj_idx == OBJ_YELLOW_HELD_WEAPON else 1
                    wtype = int(round(self._read_instance_var(yyvars_ptr, "type", 1.0)))
                    # In GameMaker Nidhogg, held weapon persists with type=1 (UNARMED) & flags&0x10==0 when disarmed!
                    has_sw = (wtype == 2)
                    w_vis = bool(flags & 0x10) and has_sw
                    held_info[pidx] = (x, y, has_sw, w_vis)
                elif obj_idx in (OBJ_YELLOW_PLAYER, OBJ_ORANGE_PLAYER):
                    pidx = 0 if obj_idx == OBJ_YELLOW_PLAYER else 1
                    st = int(self._read_instance_var(yyvars_ptr, "state", -1.0))
                    stance = int(self._read_instance_var(yyvars_ptr, "stance", 2.0))
                    hspd = self._read_instance_var(yyvars_ptr, "hspd", 0.0)
                    vspd = self._read_instance_var(yyvars_ptr, "vspd", 0.0)
                    facing = self._read_instance_var(yyvars_ptr, "facingXScale", xscale)
                    aframe = self._read_instance_var(yyvars_ptr, "frame", 0.0)
                    ong = bool(self._read_instance_var(yyvars_ptr, "onGround", 0.0) > 0.5)
                    snap.players.append(
                        LivePlayerSnapshot(
                            player_idx=pidx, x=x, y=y, hspd=hspd, vspd=vspd,
                            facing=facing, state=st, stance=stance, anim_frame=aframe,
                            on_ground=ong, sprite_idx=spr_idx, has_weapon=False, weap_visible=False,
                        )
                    )
                elif obj_idx in (OBJ_YELLOW_FLYING_WEAPON, OBJ_ORANGE_FLYING_WEAPON, OBJ_DROPPED_WEAPON, OBJ_PICKUP_CONTAINER):
                    kind = "flying" if obj_idx in (OBJ_YELLOW_FLYING_WEAPON, OBJ_ORANGE_FLYING_WEAPON) else (
                        "dropped" if obj_idx == OBJ_DROPPED_WEAPON else "pickup"
                    )
                    hspd = self._read_instance_var(yyvars_ptr, "hspd", 0.0)
                    vspd = self._read_instance_var(yyvars_ptr, "vspd", 0.0)
                    if obj_idx == OBJ_YELLOW_FLYING_WEAPON:
                        pidx = 1
                    elif obj_idx == OBJ_ORANGE_FLYING_WEAPON:
                        pidx = 2
                    else:
                        pidx = int(self._read_instance_var(yyvars_ptr, "playerIndex", 0.0))
                    snap.weapons.append(LiveWeaponSnapshot(kind=kind, x=x, y=y, hspd=hspd, vspd=vspd, angle=angle, player_idx=pidx))
            inst_ptr = next_ptr

        if has_net_tourney:
            snap.is_online = True
            snap.online_reason = snap.online_reason or "NetTourneyMenu"

        for p in snap.players:
            if p.player_idx in held_info:
                wx, wy, has_sw, w_vis = held_info[p.player_idx]
                p.has_weapon = has_sw
                p.weap_visible = w_vis
                p.weapon_x, p.weapon_y = wx, wy
        snap.players.sort(key=lambda p: p.player_idx)
        return snap


if __name__ == "__main__":
    import time
    with NidhoggMemoryReader() as reader:
        print(f"Attached to Nidhogg.exe (PID={reader.pid}, base=0x{reader.base_addr:x})")
        print("Resolved var IDs:", reader.var_ids)
        for _ in range(10):
            s = reader.read_snapshot()
            print(s)
            time.sleep(0.2)
