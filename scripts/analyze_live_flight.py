"""Forensic Live Flight Log Analyzer & Visual Contact-Sheet Renderer for NidhoggAI.

Reads logs/live_flight_latest.jsonl recorded by nidhogg.live.play_live and produces:
  1. Complete forensic audit: SendInput delivery, per-button live OS lag & missed inputs,
     frame pacing (skipped sys_frames), memory-reader sanity, and AI brain action stats.
  2. Frame-by-frame slow-motion play-by-play of EVERY AI death & kill (with exact neural
     net probabilities, obs features, desired vs motor-filtered keys, and live game physics).
  3. Annotated visual contact-sheet PNG (logs/flight_contact_sheet.png) rendering exact room
     geometry, both fencers, swords, states, and AI thought probability HUDs!

Usage:
    python scripts/analyze_live_flight.py
    python scripts/analyze_live_flight.py logs/live_flight_prev.jsonl
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nidhogg.live.play_live import ALL_ROOM_NAMES, _load_all_maps_geom

STATE_NAMES: Dict[int, str] = {
    1: "BACKFLIP", 2: "BATMAN", 4: "CATCH_FALL", 5: "CAUGHT", 7: "CRANE", 8: "CRANE_ATK",
    9: "CRAWL", 10: "CR_FALL", 11: "CR_JUMP", 13: "DISARMED", 14: "DIVEKICK", 15: "DK_OVER",
    16: "DK_SKID", 18: "FALL", 19: "FALL_COCK", 20: "COL_CRWL", 22: "EDGE_JMP", 23: "ENT_RUN",
    24: "EVAP", 26: "DEAD_FALL", 29: "FENCE", 30: "STAIR_A", 31: "STAIR_B", 32: "COCKED",
    33: "GET_UP", 35: "GND_PND", 36: "HANG", 37: "HIT_FLY", 38: "PNCH_ST", 39: "MID_FLY",
    40: "SPIN", 41: "PNCH_AIR", 43: "JUMP", 44: "JMP_COCK", 45: "HI_KICK", 47: "LIE_WIG",
    48: "LUNGE", 49: "PUNCH", 51: "ROLL_STK", 52: "RUN", 53: "WALL_RUN", 54: "RUN_COCK",
    55: "PUNCH2", 58: "SLIDE", 59: "CARTWHEEL", 61: "SLD_INT", 62: "WALL_SLD", 63: "STAB_CR",
    64: "MID_COL", 65: "STAB_ST", 66: "COL_ST", 67: "STND_STB", 69: "STOMP", 70: "SWEEP",
    72: "THROW", 73: "AIR_THRW", 76: "TRIP_B", 77: "TRIP_F", 78: "UNARMED", 79: "WARP",
    93: "SPAWN_IN",
}
STANCE_NAMES = {1: "HI", 2: "LO", 3: "MD"}
DEAD_STATES = {5, 20, 24, 26, 37, 39, 63, 64, 65, 66}


def st_name(st: int) -> str:
    return STATE_NAMES.get(st, f"S{st}")


def stc_name(stc: int) -> str:
    return STANCE_NAMES.get(stc, f"?{stc}")


def render_contact_sheet(frames: List[dict], indices: List[int], out_png: Path) -> bool:
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return False
    if not indices:
        return False
    rooms = _load_all_maps_geom()
    indices = indices[:12]
    cols = 3
    rows = (len(indices) + cols - 1) // cols
    tw, th = 384, 276  # 320x200 game view + 76px HUD
    canvas = Image.new("RGB", (cols * tw, rows * th), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)

    for idx_i, fi in enumerate(indices):
        fr = frames[fi]
        gx = (idx_i % cols) * tw
        gy = (idx_i // cols) * th
        # Viewport box (320x200 scaled 1.15x -> 368x230? Keep exact 320x200 at (gx+32, gy+4)!)
        vx0, vy0 = gx + 32, gy + 4
        draw.rectangle([vx0, vy0, vx0 + 320, vy0 + 200], fill=(28, 30, 38), outline=(70, 76, 92))
        cam_x, cam_y = fr["cam"][0], fr["cam"][1]
        rm = rooms.get(fr["rid"])
        if rm:
            for bx0, by0, bx1, by1 in rm["blocks"]:
                rx0, ry0 = vx0 + bx0 - cam_x, vy0 + by0 - cam_y
                rx1, ry1 = vx0 + bx1 - cam_x, vy0 + by1 - cam_y
                if rx1 < vx0 or rx0 > vx0 + 320 or ry1 < vy0 or ry0 > vy0 + 200:
                    continue
                draw.rectangle(
                    [max(vx0, rx0), max(vy0, ry0), min(vx0 + 320, rx1), min(vy0 + 200, ry1)],
                    fill=(72, 78, 94), outline=(105, 112, 130),
                )
        ai_pi = fr["pi"]
        for pi_i, col in ((0, (245, 215, 66)), (1, (245, 128, 48))):
            p = fr.get(f"p{pi_i}")
            if not p:
                continue
            px = vx0 + p["x"] - cam_x
            py = vy0 + p["y"] - cam_y
            if vx0 - 20 <= px <= vx0 + 340 and vy0 - 20 <= py <= vy0 + 220:
                h_box = 14 if p["st"] in (9, 58, 59, 61, 70) else 26
                outline = (255, 255, 255) if pi_i == ai_pi else (180, 180, 180)
                draw.rectangle([px - 4, py - h_box, px + 4, py], fill=col, outline=outline)
                if p["wv"] and p["sw"]:
                    wx = vx0 + p["wx"] - cam_x
                    wy = vy0 + p["wy"] - cam_y
                    draw.line([wx, wy, wx + 18 * p["f"], wy], fill=(230, 245, 255), width=2)
                tag = f"{'AI' if pi_i == ai_pi else 'HU'}:{st_name(p['st'])}({stc_name(p['stc'])})"
                draw.text((max(vx0 + 2, px - 26), max(vy0 + 2, py - h_box - 12)), tag, fill=col)
        for fw in fr.get("fly", []):
            fx, fy = vx0 + fw[0] - cam_x, vy0 + fw[1] - cam_y
            draw.line([fx - 9, fy, fx + 9, fy], fill=(255, 80, 120), width=2)

        # HUD panel underneath
        hy = vy0 + 204
        rname = ALL_ROOM_NAMES.get(fr["rid"], str(fr["rid"]))
        br = fr.get("br", {})
        ph = br.get("ph", [0, 0, 0])
        pv = br.get("pv", [0, 0, 0])
        pj = br.get("pj", 0.0)
        pa = br.get("pa", 0.0)
        ent = br.get("ent", 0.0)
        ob = fr.get("ob", {})
        draw.text(
            (gx + 6, hy),
            f"sf={fr['sf']} {rname} row={fr['row']} ol={fr['ol']}f rg={fr['rg']}f dx={ob.get('dx',0):.0f}",
            fill=(210, 220, 235),
        )
        draw.text(
            (gx + 6, hy + 14),
            f"THINK H[S:{ph[0]:.2f} B:{ph[1]:.2f} F:{ph[2]:.2f}] V[U:{pv[1]:.2f} D:{pv[2]:.2f}]",
            fill=(140, 230, 180),
        )
        draw.text(
            (gx + 6, hy + 28),
            f"      J:{pj:.2f} A:{pa:.2f} ent={ent:.2f} | des={fr['des']} -> act={fr['act']}",
            fill=(255, 210, 120),
        )
        draw.text(
            (gx + 6, hy + 42),
            f"OBS mv={ob.get('mv')} ov={ob.get('ov')} sw={ob.get('sw')} pit={ob.get('pf')} wf={ob.get('wf')} e0={ob.get('e0')}",
            fill=(160, 185, 220),
        )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    return True


def analyze(path: Path) -> None:
    if not path.exists():
        print(f"Flight log not found: {path}")
        return

    meta = {}
    events: List[dict] = []
    frames: List[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            tp = rec.get("type")
            if tp == "meta":
                meta = rec
            elif tp == "event":
                events.append(rec)
            elif tp == "frame":
                frames.append(rec)

    print("========================================================================")
    print(f"LIVE FLIGHT FORENSICS: {path}")
    print("========================================================================")
    print(f"Meta  : ckpt={meta.get('ckpt')} upd={meta.get('upd')} mode={meta.get('mode')} fs={meta.get('frame_skip')} temp={meta.get('temperature')} dev={meta.get('device')}")
    print(f"Keys  : {meta.get('keys_arg')} ({meta.get('keys_src')}) -> {meta.get('keys_map')}")
    print(f"Frames: {len(frames)} (~{len(frames)/60.0:.1f}s @ 60Hz) | Events: {len(events)}")

    if events:
        print("\n--- EVENTS ---")
        for ev in events[:40]:
            t_s = ev["t"] / 1000.0
            extra = {k: v for k, v in ev.items() if k not in ("t", "type", "kind")}
            print(f"  [{t_s:6.2f}s] {ev['kind']}: {extra}")
        if len(events) > 40:
            print(f"  ... ({len(events) - 40} more events)")

    if not frames:
        print("\nNo match frames recorded yet!")
        return

    # 1. Frame pacing & SendInput audit
    dsfs = Counter(f["dsf"] for f in frames)
    infs = [f["inf"] for f in frames if f.get("inf", 0) > 0]
    infs.sort()
    si_total = sum(1 for f in frames if "si" in f)
    si_fails = [f for f in frames if "si" in f and f["si"][0] != f["si"][1]]
    print("\n--- 1. PACING & SENDINPUT DELIVERY ---")
    print(f"  sys_frame delta counts : {dict(sorted(dsfs.items()))}  (dsf=0 means sys_frame unreadable; dsf>1 means skipped frames!)")
    if infs:
        p50 = infs[len(infs) // 2]
        p95 = infs[int(len(infs) * 0.95)]
        print(f"  inference latency (ms) : p50={p50:.2f}ms, p95={p95:.2f}ms, max={infs[-1]:.2f}ms")
    print(f"  SendInput batches      : {si_total} sent | FAILED={len(si_fails)}")
    if si_fails:
        print(f"  !!! FIRST SENDINPUT FAIL: {si_fails[0]['si']} at t={si_fails[0]['t']}ms")

    # 2. Live key-to-physics responsiveness audit (DOES NIDHOGG ACTUALLY OBEY EACH BUTTON?!)
    btn_lags: Dict[str, List[int]] = {b: [] for b in ("L", "R", "U", "D", "J", "A")}
    btn_missed: Counter = Counter()
    btn_sent: Counter = Counter()
    for i in range(1, len(frames) - 6):
        f0, f1 = frames[i - 1], frames[i]
        if f0["rid"] != f1["rid"] or f0["pi"] != f1["pi"]:
            continue
        ai_k = f"p{f1['pi']}"
        me0 = f0.get(ai_k)
        if not me0 or me0["st"] in DEAD_STATES or me0["st"] in (23, 93):
            continue
        prev_act, cur_act = f0["act"], f1["act"]
        for b in ("L", "R", "U", "D", "J", "A"):
            if (b in cur_act) and (b not in prev_act):
                btn_sent[b] += 1
                found_lag = None
                for k in range(1, 7):
                    fk_prev = frames[i + k - 1].get(ai_k)
                    fk_now = frames[i + k].get(ai_k)
                    if not fk_prev or not fk_now or frames[i + k]["rid"] != f1["rid"]:
                        break
                    ok = False
                    if b == "L":
                        ok = (fk_now["vx"] < fk_prev["vx"] - 0.12) or (fk_now["vx"] < -0.5)
                    elif b == "R":
                        ok = (fk_now["vx"] > fk_prev["vx"] + 0.12) or (fk_now["vx"] > 0.5)
                    elif b == "J":
                        ok = (fk_prev["g"] == 1 and fk_now["g"] == 0 and fk_now["vy"] < -2.0) or (fk_now["st"] in (43, 44, 11, 22))
                    elif b == "A":
                        ok = (fk_now["st"] != fk_prev["st"] and fk_now["st"] in (48, 67, 14, 49, 55, 70, 72, 73, 45, 8))
                    elif b == "U":
                        ok = (fk_now["stc"] != fk_prev["stc"]) or (fk_now["st"] in (32, 54, 44, 19))
                    elif b == "D":
                        ok = (fk_now["stc"] != fk_prev["stc"]) or (fk_now["st"] in (9, 58, 59, 61))
                    if ok:
                        found_lag = k - 1  # k=1 -> next frame -> 0 extra OS lag!
                        break
                if found_lag is not None:
                    btn_lags[b].append(found_lag)
                else:
                    btn_missed[b] += 1

    print("\n--- 2. LIVE BUTTON RESPONSE AUDIT (Did Nidhogg.exe actually obey each key?) ---")
    for b in ("L", "R", "U", "D", "J", "A"):
        n_s = btn_sent[b]
        n_ok = len(btn_lags[b])
        hist = dict(sorted(Counter(btn_lags[b]).items()))
        med = sorted(btn_lags[b])[n_ok // 2] if n_ok else -1
        pct = (100.0 * n_ok / n_s) if n_s else 0.0
        print(f"  Button {b}: rising_edges={n_s:4d} | obeyed={n_ok:4d} ({pct:5.1f}%) | median_os_lag={med}f | lag_hist={hist}")

    # 3. Memory-reader & AI brain sanity
    ai_states = Counter()
    op_states = Counter()
    ai_stances = Counter()
    op_stances = Counter()
    des_ne_act = sum(1 for f in frames if f["des"] != f["act"])
    ents = [f["br"].get("ent", 0.0) for f in frames if f.get("br")]
    has_sw = sum(1 for f in frames if f.get(f"p{f['pi']}", {}).get("sw", 0) == 1)
    wv_on = sum(1 for f in frames if f.get(f"p{f['pi']}", {}).get("wv", 0) == 1)
    op_vis_n = sum(1 for f in frames if f.get("ob", {}).get("ov", 0) > 0.5)
    for f in frames:
        me = f.get(f"p{f['pi']}")
        op = f.get(f"p{1 - f['pi']}")
        if me:
            ai_states[st_name(me["st"])] += 1
            ai_stances[stc_name(me["stc"])] += 1
        if op:
            op_states[st_name(op["st"])] += 1
            op_stances[stc_name(op["stc"])] += 1

    print("\n--- 3. MEMORY READER & AI BRAIN SUMMARY ---")
    print(f"  AI has_weapon={100*has_sw/len(frames):.1f}% | weap_visible={100*wv_on/len(frames):.1f}% | opp_vis_to_AI={100*op_vis_n/len(frames):.1f}%")
    print(f"  Motor filter modified desired->actual: {des_ne_act}/{len(frames)} ({100*des_ne_act/len(frames):.1f}%)")
    if ents:
        print(f"  Policy entropy: mean={sum(ents)/len(ents):.2f}, min={min(ents):.2f}, max={max(ents):.2f}")
    print(f"  AI top states : {ai_states.most_common(10)}")
    print(f"  OP top states : {op_states.most_common(10)}")
    print(f"  AI stances    : {dict(ai_stances)} | OP stances: {dict(op_stances)}")

    # 4. Death & Kill Autopsy (frame-by-frame play-by-play!)
    ai_deaths: List[int] = []
    op_deaths: List[int] = []
    for i in range(1, len(frames)):
        f0, f1 = frames[i - 1], frames[i]
        if f0["rid"] != f1["rid"]:
            continue
        ai_k = f"p{f1['pi']}"
        op_k = f"p{1 - f1['pi']}"
        m0, m1 = f0.get(ai_k), f1.get(ai_k)
        o0, o1 = f0.get(op_k), f1.get(op_k)
        if m0 and (m0["st"] not in DEAD_STATES) and ((not m1) or (m1["st"] in DEAD_STATES)):
            if not ai_deaths or i - ai_deaths[-1] > 45:
                ai_deaths.append(i)
        if o0 and (o0["st"] not in DEAD_STATES) and ((not o1) or (o1["st"] in DEAD_STATES)):
            if not op_deaths or i - op_deaths[-1] > 45:
                op_deaths.append(i)

    print(f"\n--- 4. COMBAT SCORECARD & DEATH AUTOPSY ---")
    print(f"  AI Deaths detected: {len(ai_deaths)} | Human Deaths (AI Kills) detected: {len(op_deaths)}")

    sheet_frames: List[int] = []
    for di, idx in enumerate(ai_deaths[:6]):
        f_end = frames[idx]
        rname = ALL_ROOM_NAMES.get(f_end["rid"], str(f_end["rid"]))
        print(f"\n  === AI DEATH #{di+1} at t={f_end['t']/1000:.2f}s (sf={f_end['sf']}, {rname}, pi={f_end['pi']}, ol={f_end['ol']}f, rg={f_end['rg']}f) ===")
        start = max(0, idx - 22)
        for j in range(start, min(len(frames), idx + 2), 2):
            fr = frames[j]
            me = fr.get(f"p{fr['pi']}", {})
            op = fr.get(f"p{1 - fr['pi']}", {})
            br = fr.get("br", {})
            ph = br.get("ph", [0, 0, 0])
            pv = br.get("pv", [0, 0, 0])
            ob = fr.get("ob", {})
            dx = (op.get("x", 0) - me.get("x", 0)) * fr["gd"] if (me and op) else 0.0
            print(
                f"    sf={fr['sf']:5d} | AI:{me.get('x',0):5.1f},{me.get('y',0):5.1f} {st_name(me.get('st',-1)):9s}({stc_name(me.get('stc',0))}) sw={me.get('sw',0)}{me.get('wv',0)} "
                f"| OP:{op.get('x',0):5.1f},{op.get('y',0):5.1f} {st_name(op.get('st',-1)):9s}({stc_name(op.get('stc',0))}) dx={dx:+5.1f} "
                f"| ob_dx={ob.get('dx',0):+5.1f} ov={ob.get('ov',0):.1f} "
                f"| H[{ph[0]:.1f},{ph[1]:.1f},{ph[2]:.1f}] V[U{pv[1]:.1f},D{pv[2]:.1f}] J{br.get('pj',0):.1f} A{br.get('pa',0):.1f} | {fr['des']:4s}->{fr['act']:4s}"
            )
        # Pick 2 visual frames per death (12 frames before + at impact)
        if idx >= 12:
            sheet_frames.append(idx - 12)
        sheet_frames.append(idx)

    if not sheet_frames and frames:
        step = max(1, len(frames) // 6)
        sheet_frames = list(range(0, len(frames), step))[:6]

    out_png = path.with_name("flight_contact_sheet.png")
    if render_contact_sheet(frames, sheet_frames, out_png):
        print(f"\n[Visual] Saved annotated replay contact sheet -> {out_png}")


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else (REPO_ROOT / "logs" / "live_flight_latest.jsonl")
    analyze(target)
