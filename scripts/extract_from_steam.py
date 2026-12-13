"""Generate nidhogg/sim/castle_assets.cuh directly from your legally owned Steam Nidhogg data.win.

Zero Messhof game assets are stored in git. Run this once (takes <1 second) before compiling
FastNidhoggSim or running live Steam play:

    python scripts/extract_from_steam.py
    python scripts/extract_from_steam.py --data-win "/path/to/Nidhogg/data.win"
"""
from __future__ import annotations

import argparse
import os
import platform
import re
import struct
from pathlib import Path
from typing import List, Optional


CASTLE_ROOMS = [
    (26, "rCastleLeftEnd"),
    (27, "rCastleLeftB"),
    (28, "rCastleLeftA"),
    (29, "rCastleCenter"),
    (30, "rCastleRightA"),
    (31, "rCastleRightB"),
    (32, "rCastleRightEnd"),
    (33, "rCastleSuddenDeath"),
]


def find_steam_data_win(explicit: Optional[str] = None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_dir():
            p = p / "data.win"
        if p.exists():
            return p
        raise FileNotFoundError(f"Nidhogg data.win not found at: {explicit}")

    env_path = os.environ.get("NIDHOGG_DATA_WIN")
    if env_path and Path(env_path).exists():
        return Path(env_path)

    candidates: List[Path] = []
    sys_name = platform.system()
    home = Path.home()
    if sys_name == "Windows":
        for drv in ("C", "D", "E", "F", "G"):
            candidates += [
                Path(f"{drv}:/Program Files (x86)/Steam/steamapps/common/Nidhogg/data.win"),
                Path(f"{drv}:/Program Files/Steam/steamapps/common/Nidhogg/data.win"),
                Path(f"{drv}:/SteamLibrary/steamapps/common/Nidhogg/data.win"),
                Path(f"{drv}:/Games/Steam/steamapps/common/Nidhogg/data.win"),
            ]
        # Also parse Steam's libraryfolders.vdf if present
        vdf = Path("C:/Program Files (x86)/Steam/steamapps/libraryfolders.vdf")
        if vdf.exists():
            try:
                txt = vdf.read_text(encoding="utf-8", errors="ignore")
                for m in re.findall(r'"path"\s+"([^"]+)"', txt):
                    lib = Path(m.replace("\\\\", "/"))
                    candidates.append(lib / "steamapps/common/Nidhogg/data.win")
            except Exception:
                pass
    elif sys_name == "Darwin":
        candidates += [
            home / "Library/Application Support/Steam/steamapps/common/Nidhogg/Nidhogg.app/Contents/Resources/game.ios",
            home / "Library/Application Support/Steam/steamapps/common/Nidhogg/data.win",
        ]
    else:
        candidates += [
            home / ".local/share/Steam/steamapps/common/Nidhogg/data.win",
            home / ".steam/steam/steamapps/common/Nidhogg/data.win",
            home / ".var/app/com.valvesoftware.Steam/.local/share/Steam/steamapps/common/Nidhogg/data.win",
        ]

    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        "Could not auto-locate Steam Nidhogg data.win. Install Nidhogg via Steam or pass "
        "--data-win \"<path-to-Nidhogg>/data.win\" (or set NIDHOGG_DATA_WIN)."
    )


def extract_castle_header(data_win: Path, out_path: Path) -> Path:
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

    spr_ptrs = plist("SPRT")
    spr_names = [rstr(struct.unpack_from("<I", dw, p)[0]) for p in spr_ptrs]
    obj_ptrs = plist("OBJT")
    obj_names = [rstr(struct.unpack_from("<I", dw, p)[0]) for p in obj_ptrs]
    room_ptrs = plist("ROOM")

    keep_spr_ids = []
    for i, nm in enumerate(spr_names):
        if "pumpkin" in nm.lower():
            continue
        if (
            nm.startswith("sMan")
            or nm.startswith("sSword")
            or nm in (
                "sFlyingSword", "s_PickupMask", "sBlock", "sDoorway", "sLedgeMarker",
                "spr_slopeL_mask", "spr_slopeL2_mask", "spr_slopeR_mask", "spr_slopeR2_mask",
                "sPassBlock", "sRespawnArea", "sprSpawn", "sDiskIcon", "sYellowPlayerMatchEntry",
                "sOrangePlayerMatchEntry", "markerSprite", "sVectorMask",
            )
        ):
            keep_spr_ids.append(i)

    sprs = []
    mask_blob = bytearray()
    for idx in keep_spr_ids:
        p = spr_ptrs[idx]
        nm = spr_names[idx]
        w, h, ml, mr, mb, mt, tr, sm, pr, bm, sepm, ox, oy, mark = struct.unpack_from("<IIIIIIIIIIIiii", dw, p + 4)
        cur = p + 60
        sver, stype, pspd, pstype = struct.unpack_from("<IIfI", dw, cur)
        cur += 16 + (4 if sver >= 2 else 0) + (4 if sver >= 3 else 0)
        tpag_cnt = struct.unpack_from("<I", dw, cur)[0]
        cur += 4 + tpag_cnt * 4
        mask_cnt = struct.unpack_from("<I", dw, cur)[0]
        cur += 4
        mw = mr - ml + 1
        mh = mb - mt + 1
        stride = (mw + 7) // 8
        mask_offset = -1
        if mask_cnt > 0:
            mask_offset = len(mask_blob)
            mask_bytes = mask_cnt * stride * mh
            mask_blob.extend(dw[cur : cur + mask_bytes])
        sprs.append({
            "gm_id": idx, "name": nm,
            "w": w, "h": h, "ox": ox, "oy": oy,
            "ml": ml, "mt": mt, "mr": mr, "mb": mb,
            "frames": tpag_cnt, "masks": mask_cnt,
            "mw": mw, "mh": mh, "stride": stride,
            "mask_offset": mask_offset,
        })

    rooms = []
    for ridx, rname in CASTLE_ROOMS:
        p = room_ptrs[ridx]
        name = rstr(struct.unpack_from("<I", dw, p)[0])
        assert name == rname, f"Room mismatch at id {ridx}: {name} != {rname}"
        w, h = struct.unpack_from("<II", dw, p + 8)
        _, _, obj_ptr, _ = struct.unpack_from("<IIII", dw, p + 40)
        icnt = struct.unpack_from("<I", dw, obj_ptr)[0]
        iptrs = struct.unpack_from(f"<{icnt}I", dw, obj_ptr + 4)

        blocks, slopes, doorways, ledges, spawn_areas, respawn_pts, nidhogg_zones = [], [], [], [], [], [], []
        match_entry, room_entry = {}, {}
        for ip in iptrs:
            ix, iy, oid, iid, icc, sx, sy, col, rot = struct.unpack_from("<iiiIiffIf", dw, ip)
            oname = obj_names[oid]
            if oname == "Block":
                x0, y0 = float(ix), float(iy)
                x1, y1 = ix + 64.0 * sx, iy + 64.0 * sy
                if x1 < x0: x0, x1 = x1, x0
                if y1 < y0: y0, y1 = y1, y0
                blocks.append([round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)])
            elif oname in ("obj_slopeL", "obj_slopeL2_mask", "obj_slopeR", "obj_slopeR2_mask"):
                stype = {"obj_slopeL": 0, "obj_slopeL2_mask": 1, "obj_slopeR": 2, "obj_slopeR2_mask": 3}[oname]
                slopes.append([stype, ix, iy, round(sx, 4), round(sy, 4)])
            elif oname == "Doorway":
                doorways.append([ix, iy])
            elif oname == "Ledge":
                ledges.append([ix, iy])
            elif oname == "SpawnArea":
                spawn_areas.append([ix, iy, round(ix + 16.0 * sx, 3), round(iy + 16.0 * sy, 3)])
            elif oname == "RespawnPoint":
                respawn_pts.append([ix, iy])
            elif oname == "NidhoggZone":
                nidhogg_zones.append([ix, iy, round(ix + 64.0 * sx, 3), round(iy + 64.0 * sy, 3)])
            elif oname == "YellowPlayerMatchEntryPoint":
                match_entry["yellow"] = [ix, iy]
            elif oname == "OrangePlayerMatchEntryPoint":
                match_entry["orange"] = [ix, iy]
            elif oname == "YellowPlayerRoomEntryPoint":
                room_entry["yellow"] = [ix, iy]
            elif oname == "OrangePlayerRoomEntryPoint":
                room_entry["orange"] = [ix, iy]

        rooms.append({
            "gm_room_id": ridx, "name": rname, "w": w, "h": h,
            "blocks": blocks, "slopes": slopes, "doorways": doorways,
            "ledges": ledges, "spawn_areas": spawn_areas, "respawn_pts": respawn_pts,
            "nidhogg_zones": nidhogg_zones, "match_entry": match_entry, "room_entry": room_entry,
        })

    lines = [
        "// AUTO-GENERATED from Nidhogg data.win (Steam x64 YYC build)",
        f"// Contains all {len(rooms)} Castle rooms, {len(sprs)} sprite descriptors, and {len(mask_blob):,} bytes of exact 1-bit collision masks.",
        "#pragma once",
        "#include <stdint.h>",
        "",
        "#ifndef __CUDACC__",
        "#define NH_HD",
        "#define NH_CONST static const",
        "#else",
        "#define NH_HD __host__ __device__",
        "#define NH_CONST __device__ __constant__",
        "#endif",
        "",
        f"static constexpr int NUM_SPRITES = {len(sprs)};",
        f"static constexpr int MASK_BLOB_SIZE = {len(mask_blob)};",
        "enum SpriteIdx : int {",
        "    SPR_NONE = -1,",
    ]
    for i, s in enumerate(sprs):
        lines.append(f"    SPR_{s['name']} = {i}, // gm_id={s['gm_id']} {s['w']}x{s['h']} fr={s['frames']} mk={s['masks']}")
    lines += [
        "};",
        "",
        "struct SpriteDesc {",
        "    int16_t gm_id;",
        "    int16_t w, h;",
        "    int16_t ox, oy;",
        "    int16_t ml, mt, mr, mb;",
        "    int16_t frames, masks;",
        "    int16_t mw, mh, stride;",
        "    int32_t mask_offset; // -1 if AABB-only",
        "};",
        "",
        "static const SpriteDesc H_SPRITES[NUM_SPRITES] = {",
    ]
    for s in sprs:
        lines.append(
            f"    {{{s['gm_id']}, {s['w']}, {s['h']}, {s['ox']}, {s['oy']}, {s['ml']}, {s['mt']}, "
            f"{s['mr']}, {s['mb']}, {s['frames']}, {s['masks']}, {s['mw']}, {s['mh']}, {s['stride']}, "
            f"{s['mask_offset']}}}, // {s['name']}"
        )
    lines += ["};", "", "static const uint8_t H_MASK_BLOB[MASK_BLOB_SIZE] = {"]
    for i in range(0, len(mask_blob), 24):
        chunk = mask_blob[i : i + 24]
        lines.append("    " + ",".join(f"0x{b:02x}" for b in chunk) + ",")
    lines += ["};", "", "enum CastleRoomIdx : int {"]
    for i, r in enumerate(rooms):
        lines.append(f"    ROOM_{r['name']} = {i}, // gm_room_id={r['gm_room_id']} ({r['w']}x{r['h']})")
    lines += [f"    NUM_CASTLE_ROOMS = {len(rooms)}", "};", ""]

    max_b = max(len(r["blocks"]) for r in rooms)
    max_s = max(len(r["slopes"]) for r in rooms)
    max_d = max(len(r["doorways"]) for r in rooms)
    max_l = max(len(r["ledges"]) for r in rooms)
    max_sa = max(len(r["spawn_areas"]) for r in rooms)
    max_sp = max(len(r["respawn_pts"]) for r in rooms)

    lines += [
        f"static constexpr int MAX_ROOM_BLOCKS = {max_b};",
        f"static constexpr int MAX_ROOM_SLOPES = {max_s};",
        f"static constexpr int MAX_ROOM_DOORS = {max_d};",
        f"static constexpr int MAX_ROOM_LEDGES = {max_l};",
        f"static constexpr int MAX_ROOM_SPAREAS = {max_sa};",
        f"static constexpr int MAX_ROOM_SPPTS = {max_sp};",
        "",
        "struct RectF { float x0, y0, x1, y1; };",
        "struct SlopeDef { int8_t stype; float x, y, sx, sy; }; // 0=L1(16x16), 1=L2(32x16), 2=R1(16x16), 3=R2(32x16)",
        "struct PtF { float x, y; };",
        "",
        "struct CastleRoomDef {",
        "    int16_t gm_room_id;",
        "    int16_t w, h;",
        "    int8_t num_blocks, num_slopes, num_doors, num_ledges, num_spareas, num_sppts, has_nidhogg_zone;",
        "    RectF blocks[MAX_ROOM_BLOCKS];",
        "    SlopeDef slopes[MAX_ROOM_SLOPES];",
        "    PtF doors[MAX_ROOM_DOORS];",
        "    PtF ledges[MAX_ROOM_LEDGES];",
        "    RectF spareas[MAX_ROOM_SPAREAS];",
        "    PtF sppts[MAX_ROOM_SPPTS];",
        "    RectF nidhogg_zone;",
        "    PtF match_entry_y, match_entry_o;",
        "    PtF room_entry_y, room_entry_o;",
        "};",
        "",
        "static const CastleRoomDef H_CASTLE_ROOMS[NUM_CASTLE_ROOMS] = {",
    ]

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
            f"    {{ // {r['name']}",
            f"        {r['gm_room_id']}, {r['w']}, {r['h']},",
            f"        {len(r['blocks'])}, {len(r['slopes'])}, {len(r['doorways'])}, {len(r['ledges'])}, {len(r['spawn_areas'])}, {len(r['respawn_pts'])}, {1 if r['nidhogg_zones'] else 0},",
            "        " + fmt_arr(r["blocks"], max_b, "{0,0,0,0}", lambda b: f"{{{b[0]}f,{b[1]}f,{b[2]}f,{b[3]}f}}") + ",",
            "        " + fmt_arr(r["slopes"], max_s, "{0,0,0,0,0}", lambda s: f"{{{s[0]},{s[1]}f,{s[2]}f,{s[3]}f,{s[4]}f}}") + ",",
            "        " + fmt_arr(r["doorways"], max_d, "{0,0}", lambda p: f"{{{p[0]}f,{p[1]}f}}") + ",",
            "        " + fmt_arr(r["ledges"], max_l, "{0,0}", lambda p: f"{{{p[0]}f,{p[1]}f}}") + ",",
            "        " + fmt_arr(r["spawn_areas"], max_sa, "{0,0,0,0}", lambda b: f"{{{b[0]}f,{b[1]}f,{b[2]}f,{b[3]}f}}") + ",",
            "        " + fmt_arr(r["respawn_pts"], max_sp, "{0,0}", lambda p: f"{{{p[0]}f,{p[1]}f}}") + ",",
            f"        {{{nz[0]}f,{nz[1]}f,{nz[2]}f,{nz[3]}f}},",
            f"        {{{mey[0]}f,{mey[1]}f}}, {{{meo[0]}f,{meo[1]}f}},",
            f"        {{{rey[0]}f,{rey[1]}f}}, {{{reo[0]}f,{reo[1]}f}},",
            "    },",
        ]
    lines.append("};")

    footer = """
#ifdef __CUDACC__
__device__ __constant__ SpriteDesc D_SPRITES[NUM_SPRITES];
__device__ __constant__ CastleRoomDef D_CASTLE_ROOMS[NUM_CASTLE_ROOMS];
__device__ uint8_t D_MASK_BLOB[MASK_BLOB_SIZE];

static bool g_nidhogg_device_assets_uploaded = false;
inline cudaError_t upload_castle_assets_to_device() {
    if (g_nidhogg_device_assets_uploaded) return cudaSuccess;
    cudaError_t e;
    e = cudaMemcpyToSymbol(D_SPRITES, H_SPRITES, sizeof(H_SPRITES));
    if (e != cudaSuccess) return e;
    e = cudaMemcpyToSymbol(D_CASTLE_ROOMS, H_CASTLE_ROOMS, sizeof(H_CASTLE_ROOMS));
    if (e != cudaSuccess) return e;
    e = cudaMemcpyToSymbol(D_MASK_BLOB, H_MASK_BLOB, sizeof(H_MASK_BLOB));
    if (e != cudaSuccess) return e;
    g_nidhogg_device_assets_uploaded = true;
    return cudaSuccess;
}
#endif

NH_HD inline const SpriteDesc& nh_sprite(int idx) {
#ifdef __CUDA_ARCH__
    return D_SPRITES[idx];
#else
    return H_SPRITES[idx];
#endif
}

NH_HD inline const CastleRoomDef& nh_room(int idx) {
#ifdef __CUDA_ARCH__
    return D_CASTLE_ROOMS[idx];
#else
    return H_CASTLE_ROOMS[idx];
#endif
}

NH_HD inline uint8_t nh_mask_byte(int off) {
#ifdef __CUDA_ARCH__
    return __ldg(&D_MASK_BLOB[off]);
#else
    return H_MASK_BLOB[off];
#endif
}
"""
    txt = "\n".join(lines) + "\n\n" + footer.lstrip("\n")
    txt = re.sub(r"(?<![0-9A-Za-z_.])(-?\d+)f\b", r"\1.0f", txt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(txt, encoding="utf-8")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract Castle geometry & collision masks from Steam Nidhogg data.win")
    ap.add_argument("--data-win", type=str, default=None, help="Path to Steam Nidhogg data.win (auto-detected if omitted)")
    ap.add_argument(
        "--out",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "nidhogg" / "sim" / "castle_assets.cuh"),
    )
    args = ap.parse_args()
    dw = find_steam_data_win(args.data_win)
    out = extract_castle_header(dw, Path(args.out))
    print(f"[Extract] Generated {out} ({out.stat().st_size:,} bytes) from {dw}")


if __name__ == "__main__":
    main()
