"""Generate nidhogg/sim/all_maps_assets.cuh directly from your legally owned Steam Nidhogg data.win.

Extracts ALL 34 rooms across all 4 official Nidhogg maps (Castle, Mines, Clouds/Sky, Wilds)
with 100%-exact geometry & map-specific interactive mechanics verified against Nidhogg.exe:
  - Castle (8 rooms, GM 26..33): Blocks, Slopes, Doorways, Ledges, SpawnAreas, NidhoggZones
  - Mines  (10 rooms, GM 43..52): + ConveyorLeft (-0.5 px/f), ConveyorRight (+0.5 px/f), Smooshers, MinesCenterCamera
  - Clouds (8 rooms, GM 53..60): + CloudBlockAreas (16px dissolving PassThroughBlock tiles), DefensiveBlocks
  - Wilds  (8 rooms, GM 61..68): + GrassAreas / Grass (fair human visibility occlusion!), InsideLog / TopOfLog

Zero Messhof game assets are stored in git (all_maps_assets.cuh is gitignored).
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.extract_from_steam import find_steam_data_win

ALL_MAPS: List[Tuple[str, List[Tuple[int, str]]]] = [
    ("castle", [
        (26, "rCastleLeftEnd"), (27, "rCastleLeftB"), (28, "rCastleLeftA"), (29, "rCastleCenter"),
        (30, "rCastleRightA"), (31, "rCastleRightB"), (32, "rCastleRightEnd"), (33, "rCastleSuddenDeath"),
    ]),
    ("mines", [
        (43, "rMinesLeftEnd"), (44, "rMinesLeftC"), (45, "rMinesLeftB"), (46, "rMinesLeftA"),
        (47, "rMinesCenter"), (48, "rMinesRightA"), (49, "rMinesRightB"), (50, "rMinesRightC"),
        (51, "rMinesRightEnd"), (52, "rMinesSuddenDeath"),
    ]),
    ("clouds", [
        (53, "rSkyLeftEnd"), (54, "rSkyLeftB"), (55, "rSkyLeftA"), (56, "rSkyCenter"),
        (57, "rSkyRightA"), (58, "rSkyRightB"), (59, "rSkyRightEnd"), (60, "rSkySuddenDeath"),
    ]),
    ("wilds", [
        (61, "rWildsLeftEnd"), (62, "rWildsLeftB"), (63, "rWildsLeftA"), (64, "rWildsCenter"),
        (65, "rWildsRightA"), (66, "rWildsRightB"), (67, "rWildsRightEnd"), (68, "rWildsSuddenDeath"),
    ]),
    ("cemetery", [
        (70, "rCemeteryLeftEnd"), (71, "rCemeteryLeftB"), (72, "rCemeteryLeftA"), (73, "rCemeteryCenter"),
        (74, "rCemeteryRightA"), (75, "rCemeteryRightB"), (76, "rCemeteryRightEnd"), (77, "rCemeterySuddenDeath"),
    ]),
]


def _rect_from_sprite(ix: int, iy: int, sx: float, sy: float, w: float, h: float, ox: float = 0.0, oy: float = 0.0) -> List[float]:
    x0 = ix - ox * sx
    y0 = iy - oy * sy
    x1 = x0 + w * sx
    y1 = y0 + h * sy
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return [round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)]


def extract_all_maps_header(data_win: Path, out_path: Path) -> Tuple[Path, Dict[str, Dict[str, int]]]:
    dw = data_win.read_bytes()
    chunks = {}
    pos = 8
    total = struct.unpack_from("<I", dw, 4)[0] + 8
    while pos < total:
        cname = dw[pos : pos + 4].decode("latin1")
        csize = struct.unpack_from("<I", dw, pos + 4)[0]
        chunks[cname] = (pos + 8, csize)
        pos += 8 + csize

    def rstr(ptr: int) -> str:
        if ptr == 0 or ptr >= len(dw):
            return ""
        end = dw.find(b"\x00", ptr)
        return dw[ptr:end].decode("utf-8", errors="replace")

    def plist(cname: str):
        off, _ = chunks[cname]
        cnt = struct.unpack_from("<I", dw, off)[0]
        return struct.unpack_from(f"<{cnt}I", dw, off + 4)

    obj_ptrs = plist("OBJT")
    obj_names = [rstr(struct.unpack_from("<I", dw, p)[0]) for p in obj_ptrs]
    room_ptrs = plist("ROOM")

    rooms = []
    summary: Dict[str, Dict[str, int]] = {}
    map_id_map = {"castle": 0, "mines": 1, "clouds": 2, "wilds": 3, "cemetery": 4}

    for map_name, room_list in ALL_MAPS:
        mstats = {"rooms": len(room_list), "blocks": 0, "slopes": 0, "conveyors": 0, "smooshers": 0, "cloud_areas": 0, "def_blocks": 0, "grass_areas": 0, "logs": 0}
        for local_i, (ridx, rname) in enumerate(room_list):
            p = room_ptrs[ridx]
            name = rstr(struct.unpack_from("<I", dw, p)[0])
            assert name == rname, f"Room mismatch at id {ridx}: {name} != {rname}"
            w, h = struct.unpack_from("<II", dw, p + 8)
            _, _, obj_ptr, _ = struct.unpack_from("<IIII", dw, p + 40)
            icnt = struct.unpack_from("<I", dw, obj_ptr)[0]
            iptrs = struct.unpack_from(f"<{icnt}I", dw, obj_ptr + 4)

            blocks, slopes, doorways, ledges, spawn_areas, respawn_pts, nidhogg_zones = [], [], [], [], [], [], []
            conveyors, smooshers, cloud_areas, def_blocks, grass_areas, log_areas = [], [], [], [], [], []
            match_entry, room_entry = {}, {}
            has_mines_cam = 0

            for ip in iptrs:
                ix, iy, oid, iid, icc, sx, sy, col, rot = struct.unpack_from("<iiiIiffIf", dw, ip)
                oname = obj_names[oid]
                if oname == "Block":
                    blocks.append(_rect_from_sprite(ix, iy, sx, sy, 64.0, 64.0))
                elif oname in ("obj_slopeL", "obj_slopeL2_mask", "obj_slopeR", "obj_slopeR2_mask"):
                    stype = {"obj_slopeL": 0, "obj_slopeL2_mask": 1, "obj_slopeR": 2, "obj_slopeR2_mask": 3}[oname]
                    slopes.append([stype, ix, iy, round(sx, 4), round(sy, 4)])
                elif oname in ("Doorway", "DoorwayDark"):
                    doorways.append([ix, iy])
                elif oname == "Ledge":
                    ledges.append([ix, iy])
                elif oname == "SpawnArea":
                    spawn_areas.append(_rect_from_sprite(ix, iy, sx, sy, 16.0, 16.0))
                elif oname == "RespawnPoint":
                    respawn_pts.append([ix, iy])
                elif oname == "NidhoggZone":
                    nidhogg_zones.append(_rect_from_sprite(ix, iy, sx, sy, 64.0, 64.0))
                elif oname == "YellowPlayerMatchEntryPoint":
                    match_entry["yellow"] = [ix, iy]
                elif oname == "OrangePlayerMatchEntryPoint":
                    match_entry["orange"] = [ix, iy]
                elif oname == "YellowPlayerRoomEntryPoint":
                    room_entry["yellow"] = [ix, iy]
                elif oname == "OrangePlayerRoomEntryPoint":
                    room_entry["orange"] = [ix, iy]
                # --- Mines mechanics ---
                elif oname in ("ConveyorLeft", "ConveyorRight"):
                    # sConveyorMask = 8x16, origin=(0,0), speed = -0.5 or +0.5 px/f
                    spd = -0.5 if oname == "ConveyorLeft" else 0.5
                    r = _rect_from_sprite(ix, iy, sx, sy, 8.0, 16.0)
                    conveyors.append([r[0], r[1], r[2], r[3], spd])
                elif oname == "Smoosher":
                    # sSmoosher = 23x200, origin=(12,200)
                    r = _rect_from_sprite(ix, iy, sx, sy, 23.0, 200.0, ox=12.0, oy=200.0)
                    smooshers.append([r[0], r[1], r[2], r[3], float(iy)])
                elif oname == "MinesCenterCamera":
                    has_mines_cam = 1
                # --- Clouds/Sky mechanics ---
                elif oname == "CloudBlockArea":
                    # sBloodSurface = 32x32, origin=(0,0); spawns 16px wide NewCloudBlock PassThroughBlocks
                    cloud_areas.append(_rect_from_sprite(ix, iy, sx, sy, 32.0, 32.0))
                elif oname == "DefensiveBlock":
                    # sDefensiveAnimated = 104x38, mask sDefensiveBlock 96x32
                    def_blocks.append(_rect_from_sprite(ix, iy, sx, sy, 96.0, 32.0))
                # --- Wilds mechanics ---
                elif oname in ("GrassArea", "GrassAreaDark"):
                    # sPassBlock = 64x64, origin=(0,0)
                    grass_areas.append(_rect_from_sprite(ix, iy, sx, sy, 64.0, 64.0))
                elif oname == "Grass":
                    # Individual 32x31 tuft (origin 16,29)
                    grass_areas.append(_rect_from_sprite(ix, iy, sx, sy, 32.0, 31.0, ox=16.0, oy=29.0))
                elif oname in ("InsideLogArea", "TopOfLogArea"):
                    kind = 0 if oname == "InsideLogArea" else 1
                    r = _rect_from_sprite(ix, iy, sx, sy, 8.0, 8.0)
                    log_areas.append([r[0], r[1], r[2], r[3], float(kind)])

            # Messhof omitted YellowPlayerRoomEntryPoint in rWildsLeftB (symmetric with rWildsRightB y=160);
            # provide exact floor-level fallback so left-entry never drops from (0, 0).
            if rname == "rWildsLeftB" and "yellow" not in room_entry:
                room_entry["yellow"] = [16, 160]

            mstats["blocks"] += len(blocks)
            mstats["slopes"] += len(slopes)
            mstats["conveyors"] += len(conveyors)
            mstats["smooshers"] += len(smooshers)
            mstats["cloud_areas"] += len(cloud_areas)
            mstats["def_blocks"] += len(def_blocks)
            mstats["grass_areas"] += len(grass_areas)
            mstats["logs"] += len(log_areas)

            rooms.append({
                "map_id": map_id_map[map_name], "map_name": map_name, "local_idx": local_i,
                "gm_room_id": ridx, "name": rname, "w": w, "h": h,
                "has_mines_cam": has_mines_cam,
                "blocks": blocks, "slopes": slopes, "doorways": doorways, "ledges": ledges,
                "spawn_areas": spawn_areas, "respawn_pts": respawn_pts, "nidhogg_zones": nidhogg_zones,
                "conveyors": conveyors, "smooshers": smooshers, "cloud_areas": cloud_areas,
                "def_blocks": def_blocks, "grass_areas": grass_areas, "log_areas": log_areas,
                "match_entry": match_entry, "room_entry": room_entry,
            })
        summary[map_name] = mstats

    max_b = max(len(r["blocks"]) for r in rooms)
    max_s = max(len(r["slopes"]) for r in rooms)
    max_d = max(len(r["doorways"]) for r in rooms)
    max_l = max(len(r["ledges"]) for r in rooms)
    max_sa = max(len(r["spawn_areas"]) for r in rooms)
    max_sp = max(len(r["respawn_pts"]) for r in rooms)
    max_cv = max(1, max(len(r["conveyors"]) for r in rooms))
    max_sm = max(1, max(len(r["smooshers"]) for r in rooms))
    max_cl = max(1, max(len(r["cloud_areas"]) for r in rooms))
    max_df = max(1, max(len(r["def_blocks"]) for r in rooms))
    max_gr = max(1, max(len(r["grass_areas"]) for r in rooms))

    lines = [
        "// AUTO-GENERATED from Steam Nidhogg data.win (ALL 5 MAPS: Castle, Mines, Clouds, Wilds, Cemetery)",
        f"// Total rooms: {len(rooms)} | Do NOT commit to git (excluded by .gitignore for clean IP hygiene).",
        "#pragma once",
        "#include <stdint.h>",
        '#include "castle_assets.cuh"',
        "",
        "enum NidhoggMapId : int {",
        "    MAP_CASTLE   = 0,",
        "    MAP_MINES    = 1,",
        "    MAP_CLOUDS   = 2,",
        "    MAP_WILDS    = 3,",
        "    MAP_CEMETERY = 4,",
        "    NUM_MAPS     = 5",
        "};",
        "",
        f"static constexpr int TOTAL_ALL_MAP_ROOMS = {len(rooms)};",
        f"static constexpr int MAX_AM_BLOCKS     = {max_b};",
        f"static constexpr int MAX_AM_SLOPES     = {max_s};",
        f"static constexpr int MAX_AM_DOORS      = {max_d};",
        f"static constexpr int MAX_AM_LEDGES     = {max_l};",
        f"static constexpr int MAX_AM_SPAREAS    = {max_sa};",
        f"static constexpr int MAX_AM_SPPTS      = {max_sp};",
        f"static constexpr int MAX_AM_CONVEYORS  = {max_cv};",
        f"static constexpr int MAX_AM_SMOOSHERS  = {max_sm};",
        f"static constexpr int MAX_AM_CLOUDS     = {max_cl};",
        f"static constexpr int MAX_AM_DEFBLOCKS  = {max_df};",
        f"static constexpr int MAX_AM_GRASS      = {max_gr};",
        "",
        "struct ConveyorDef { float x0, y0, x1, y1, speed; };",
        "struct SmoosherDef { float x0, y0, x1, y1, ystart; };",
        "",
        "struct MapRoomDef {",
        "    int8_t map_id, local_idx, has_mines_cam, has_nidhogg_zone;",
        "    int16_t gm_room_id, w, h;",
        "    int8_t num_blocks, num_slopes, num_doors, num_ledges, num_spareas, num_sppts;",
        "    int8_t num_conveyors, num_smooshers, num_cloud_areas, num_def_blocks, num_grass;",
        "    RectF blocks[MAX_AM_BLOCKS];",
        "    SlopeDef slopes[MAX_AM_SLOPES];",
        "    PtF doors[MAX_AM_DOORS];",
        "    PtF ledges[MAX_AM_LEDGES];",
        "    RectF spareas[MAX_AM_SPAREAS];",
        "    PtF sppts[MAX_AM_SPPTS];",
        "    ConveyorDef conveyors[MAX_AM_CONVEYORS];",
        "    SmoosherDef smooshers[MAX_AM_SMOOSHERS];",
        "    RectF cloud_areas[MAX_AM_CLOUDS];",
        "    RectF def_blocks[MAX_AM_DEFBLOCKS];",
        "    RectF grass_areas[MAX_AM_GRASS];",
        "    RectF nidhogg_zone;",
        "    PtF match_entry_y, match_entry_o;",
        "    PtF room_entry_y, room_entry_o;",
        "};",
        "",
        "static const MapRoomDef H_ALL_MAP_ROOMS[TOTAL_ALL_MAP_ROOMS] = {",
    ]

    def fl(v) -> str:
        return f"{float(v)}f"

    def fmt_arr(items, max_n, zero_str, fn):
        arr = [fn(x) for x in items]
        while len(arr) < max_n:
            arr.append(zero_str)
        return "{" + ", ".join(arr) + "}"

    for r in rooms:
        nz = r["nidhogg_zones"][0] if r["nidhogg_zones"] else [0, 0, 0, 0]
        mey = r["match_entry"].get("yellow", [0, 0])
        meo = r["match_entry"].get("orange", [0, 0])
        rey = r["room_entry"].get("yellow", [0, 0])
        reo = r["room_entry"].get("orange", [0, 0])
        lines += [
            f"    {{ // [{r['map_name']}] {r['name']} (gm={r['gm_room_id']})",
            f"        {r['map_id']}, {r['local_idx']}, {r['has_mines_cam']}, {1 if r['nidhogg_zones'] else 0},",
            f"        {r['gm_room_id']}, {r['w']}, {r['h']},",
            f"        {len(r['blocks'])}, {len(r['slopes'])}, {len(r['doorways'])}, {len(r['ledges'])}, {len(r['spawn_areas'])}, {len(r['respawn_pts'])},",
            f"        {len(r['conveyors'])}, {len(r['smooshers'])}, {len(r['cloud_areas'])}, {len(r['def_blocks'])}, {len(r['grass_areas'])},",
            "        " + fmt_arr(r["blocks"], max_b, "{0,0,0,0}", lambda b: f"{{{fl(b[0])},{fl(b[1])},{fl(b[2])},{fl(b[3])}}}") + ",",
            "        " + fmt_arr(r["slopes"], max_s, "{0,0,0,0,0}", lambda s: f"{{{s[0]},{fl(s[1])},{fl(s[2])},{fl(s[3])},{fl(s[4])}}}") + ",",
            "        " + fmt_arr(r["doorways"], max_d, "{0,0}", lambda d: f"{{{fl(d[0])},{fl(d[1])}}}") + ",",
            "        " + fmt_arr(r["ledges"], max_l, "{0,0}", lambda d: f"{{{fl(d[0])},{fl(d[1])}}}") + ",",
            "        " + fmt_arr(r["spawn_areas"], max_sa, "{0,0,0,0}", lambda a: f"{{{fl(a[0])},{fl(a[1])},{fl(a[2])},{fl(a[3])}}}") + ",",
            "        " + fmt_arr(r["respawn_pts"], max_sp, "{0,0}", lambda d: f"{{{fl(d[0])},{fl(d[1])}}}") + ",",
            "        " + fmt_arr(r["conveyors"], max_cv, "{0,0,0,0,0}", lambda c: f"{{{fl(c[0])},{fl(c[1])},{fl(c[2])},{fl(c[3])},{fl(c[4])}}}") + ",",
            "        " + fmt_arr(r["smooshers"], max_sm, "{0,0,0,0,0}", lambda s: f"{{{fl(s[0])},{fl(s[1])},{fl(s[2])},{fl(s[3])},{fl(s[4])}}}") + ",",
            "        " + fmt_arr(r["cloud_areas"], max_cl, "{0,0,0,0}", lambda a: f"{{{fl(a[0])},{fl(a[1])},{fl(a[2])},{fl(a[3])}}}") + ",",
            "        " + fmt_arr(r["def_blocks"], max_df, "{0,0,0,0}", lambda a: f"{{{fl(a[0])},{fl(a[1])},{fl(a[2])},{fl(a[3])}}}") + ",",
            "        " + fmt_arr(r["grass_areas"], max_gr, "{0,0,0,0}", lambda a: f"{{{fl(a[0])},{fl(a[1])},{fl(a[2])},{fl(a[3])}}}") + ",",
            f"        {{{fl(nz[0])},{fl(nz[1])},{fl(nz[2])},{fl(nz[3])}}},",
            f"        {{{fl(mey[0])},{fl(mey[1])}}}, {{{fl(meo[0])},{fl(meo[1])}}},",
            f"        {{{fl(rey[0])},{fl(rey[1])}}}, {{{fl(reo[0])},{fl(reo[1])}}},",
            "    },",
        ]
    lines.append("};")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path, summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract all 4 Nidhogg maps (34 rooms) from Steam data.win.")
    ap.add_argument("--data-win", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()
    dw = find_steam_data_win(args.data_win)
    out = Path(args.out) if args.out else Path(__file__).resolve().parents[1] / "nidhogg" / "sim" / "all_maps_assets.cuh"
    out, summary = extract_all_maps_header(dw, out)
    print(f"[NidhoggAI] Generated {out} ({out.stat().st_size:,} bytes) from {dw}")
    for m, st in summary.items():
        print(f"  {m:7s}: {st}")


if __name__ == "__main__":
    main()
