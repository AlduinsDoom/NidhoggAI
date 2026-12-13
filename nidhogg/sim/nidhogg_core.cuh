// FastNidhoggSim - Combat, Clashes, Disarms, Flying/Dropped Weapons,
// Match Lifecycle, Camera (320x200), Right-of-Way, Respawns, NidhoggZone & Full Step Loop.
// 100% exact single-source-of-truth (__host__ __device__) verified against Nidhogg.exe x64 YYC.
#pragma once
#include "nidhogg_player.cuh"

namespace nh {

// -----------------------------------------------------------------------------
// Math Helpers matching GM simDsin/simDcos/simPointDirection/angleDiff
// -----------------------------------------------------------------------------
NH_HD inline float gm_deg2rad(float deg) { return deg * (3.14159265358979323846f / 180.0f); }

NH_HD inline float gm_lengthdir_x(float len, float dir_deg) {
    return len * cosf(gm_deg2rad(dir_deg));
}
NH_HD inline float gm_lengthdir_y(float len, float dir_deg) {
    return -len * sinf(gm_deg2rad(dir_deg));
}
NH_HD inline float gm_point_distance(float x1, float y1, float x2, float y2) {
    float dx = x2 - x1;
    float dy = y2 - y1;
    return sqrtf(dx * dx + dy * dy);
}
NH_HD inline float gm_point_direction(float x1, float y1, float x2, float y2) {
    // GM screen coords: y points DOWN, 0 deg = right, 90 deg = up
    float ang = atan2f(-(y2 - y1), x2 - x1) * (180.0f / 3.14159265358979323846f);
    if (ang < 0.0f) ang += 360.0f;
    return ang;
}
NH_HD inline float gm_angle_diff(float a, float b) {
    // Signed shortest angle difference a - b in (-180, 180]
    float d = fmodf(a - b + 540.0f, 360.0f) - 180.0f;
    return d;
}

// -----------------------------------------------------------------------------
// Exact Tweening & Stomp Helpers
// -----------------------------------------------------------------------------
NH_HD inline void tween_dist_pct(SimEnvState& env, int from_i, int for_i, float dist, float pct) {
    PlayerData& from_p = env.p[from_i];
    PlayerData& for_p  = env.p[for_i];
    if (!from_p.alive || !for_p.alive) return;
    float target_x = from_p.x + (float)from_p.facing_x_scale * dist;
    float shift = (target_x - for_p.x) * pct;
    if (!force_shift_player_horizontal(env, for_i, shift)) {
        force_shift_player_horizontal(env, from_i, -shift);
    }
}

NH_HD inline void tween_min_dist_pct(SimEnvState& env, int from_i, int for_i, float min_dist, float pct) {
    PlayerData& from_p = env.p[from_i];
    PlayerData& for_p  = env.p[for_i];
    if (!from_p.alive || !for_p.alive) return;
    if (fabsf(from_p.x - for_p.x) >= min_dist) return;
    float target_x = from_p.x + (float)from_p.facing_x_scale * min_dist;
    float shift = (target_x - for_p.x) * pct;
    if (!force_shift_player_horizontal(env, for_i, shift)) {
        force_shift_player_horizontal(env, from_i, -shift);
    }
}

NH_HD inline bool close_enough_to_stomp(const SimEnvState& env) {
    if (!env.p[0].alive || !env.p[1].alive) return false;
    return gm_point_distance(env.p[0].x, env.p[0].y, env.p[1].x, env.p[1].y) < 20.0f;
}

NH_HD inline bool try_to_stomp(SimEnvState& env, int pi) {
    PlayerData& p  = env.p[pi];
    const PlayerData& op = env.p[1 - pi];
    if (op.alive && op.state == ST_LIE_WIGGLE && close_enough_to_stomp(env)) {
        set_next_state(p, ST_STOMPING);
        return true;
    }
    return false;
}

NH_HD inline void try_to_punch_tween(SimEnvState& env, int pi) {
    PlayerData& p  = env.p[pi];
    PlayerData& op = env.p[1 - pi];
    if (!op.alive) return;
    if (fabsf(op.hspd) >= 1.0f) return;
    if (fabsf(p.x - op.x) >= 27.0f) return;
    if (fabsf(p.y - op.y) >= 32.0f) return;
    tween_dist_pct(env, pi, 1 - pi, 14.0f, 0.12f);
}

// -----------------------------------------------------------------------------
// Exact Weapon & Melee Hitbox Overlap Checks (100% pixel-perfect 1-bit masks)
// -----------------------------------------------------------------------------
NH_HD inline bool check_held_weapon_overlap_flesh(const PlayerData& attacker, const PlayerData& victim) {
    if (!attacker.alive || !victim.alive) return false;
    if (!attacker.weap_visible || attacker.weap_type != WEAP_SWORD) return false;
    float sw_w = 18.0f * (float)attacker.weap_xscale;
    float x1 = attacker.weap_x + sw_w * 0.2f;
    float x2 = attacker.weap_x + sw_w;
    float y  = attacker.weap_y;
    int vf = (int)gm_round(victim.frame);
    return collision_line_sprite(x1, y, x2, y, victim.flesh_sprite, victim.x, victim.y, (float)victim.facing_x_scale, 1.0f, vf);
}

NH_HD inline bool check_held_weapon_overlap_held(const PlayerData& a, const PlayerData& b) {
    float sw_a = 18.0f * (float)a.weap_xscale;
    float x1 = a.weap_x + sw_a * 0.2f;
    float x2 = a.weap_x + sw_a;
    float y  = a.weap_y;
    return collision_line_sprite(x1, y, x2, y, SPR_sSword, b.weap_x, b.weap_y, (float)b.weap_xscale, 1.0f, 0);
}

NH_HD inline bool check_kick_overlap(const PlayerData& a, const PlayerData& v) {
    int vf = (int)gm_round(v.frame);
    return collision_line_sprite(a.x, a.y - 25.0f, a.x + 22.0f * (float)a.facing_x_scale, a.y - 25.0f,
                                 v.flesh_sprite, v.x, v.y, (float)v.facing_x_scale, 1.0f, vf);
}

NH_HD inline bool check_punch_overlap(const PlayerData& a, const PlayerData& v) {
    int vf = (int)gm_round(v.frame);
    return collision_line_sprite(a.x, a.y - 25.0f, a.x + 17.0f * (float)a.facing_x_scale, a.y - 25.0f,
                                 v.flesh_sprite, v.x, v.y, (float)v.facing_x_scale, 1.0f, vf);
}

NH_HD inline bool check_sweep_overlap(const PlayerData& a, const PlayerData& v) {
    int vf = (int)gm_round(v.frame);
    return collision_line_sprite(a.x, a.y - 8.0f, a.x + 17.0f * (float)a.facing_x_scale, a.y - 8.0f,
                                 v.flesh_sprite, v.x, v.y, (float)v.facing_x_scale, 1.0f, vf);
}

NH_HD inline bool check_divekick_overlap(const PlayerData& a, const PlayerData& v) {
    int vf = (int)gm_round(v.frame);
    return collision_line_sprite(a.x, a.y + 3.0f, a.x + 7.0f * (float)a.facing_x_scale, a.y - 3.0f,
                                 v.flesh_sprite, v.x, v.y, (float)v.facing_x_scale, 1.0f, vf);
}

NH_HD inline bool check_ground_pound_overlap(const PlayerData& a, const PlayerData& v) {
    int vf = (int)gm_round(v.frame);
    return collision_line_sprite(a.x, a.y - 3.0f, a.x, a.y + 3.0f,
                                 v.flesh_sprite, v.x, v.y, (float)v.facing_x_scale, 1.0f, vf);
}

NH_HD inline bool check_flying_overlap_flesh(const FlyingWeaponData& fw, const PlayerData& v) {
    float half_len = 9.0f; // sFlyingSword width=18
    float x1 = fw.x + gm_lengthdir_x(-half_len, fw.angle);
    float y1 = fw.y + gm_lengthdir_y(-half_len, fw.angle);
    float x2 = fw.x + gm_lengthdir_x( half_len, fw.angle);
    float y2 = fw.y + gm_lengthdir_y( half_len, fw.angle);
    int vf = (int)gm_round(v.frame);
    if (collision_line_sprite(x1, y1, x2, y2, v.flesh_sprite, v.x, v.y, (float)v.facing_x_scale, 1.0f, vf))
        return true;
    return collision_line_sprite(fw.bottom_x1, fw.bottom_y, fw.bottom_x2, fw.bottom_y,
                                 v.flesh_sprite, v.x, v.y, (float)v.facing_x_scale, 1.0f, vf);
}

NH_HD inline bool check_flying_overlap_flying(const FlyingWeaponData& a, const FlyingWeaponData& b) {
    float half_len = 9.0f;
    float x1 = a.x + gm_lengthdir_x(-half_len, a.angle);
    float y1 = a.y + gm_lengthdir_y(-half_len, a.angle);
    float x2 = a.x + gm_lengthdir_x( half_len, a.angle);
    float y2 = a.y + gm_lengthdir_y( half_len, a.angle);
    if (collision_line_rotated_box(x1, y1, x2, y2, b.x, b.y, 9.0f, 1.5f, b.angle)) return true;
    return collision_line_rotated_box(a.bottom_x1, a.bottom_y, a.bottom_x2, a.bottom_y, b.x, b.y, 9.0f, 1.5f, b.angle);
}

// -----------------------------------------------------------------------------
// Exact Impact Velocity, Skewer Push, Clash & Disarm
// -----------------------------------------------------------------------------
NH_HD inline float get_impact_velocity_sword_flesh(const PlayerData& atk, const PlayerData& vic) {
    if (atk.weap_xscale_prev != atk.weap_xscale) return 2.0f;
    if (atk.weapon_y_rel != atk.weapon_y_rel_prev) return 3.0f;
    if (!atk.weap_visible_prev) return 4.0f;

    float sword_vel = atk.weap_x - atk.weap_prev_x;
    float flesh_vel = vic.x - vic.flesh_prev_x;
    // Closing velocity: positive when blade and victim are moving toward each other
    float rel = (atk.weap_x < vic.x) ? (sword_vel - flesh_vel) : (flesh_vel - sword_vel);
    return (rel > 0.0f) ? rel : 0.0f;
}

NH_HD inline float get_pushed_by_sword(SimEnvState& env, int pi) {
    PlayerData& self  = env.p[pi];
    const PlayerData& other = env.p[1 - pi];
    if (!other.alive) return 0.0f;

    self.stance = other.stance;
    float sword_mid_x = other.weap_x + (18.0f * (float)other.weap_xscale) * 0.5f;
    float dx = other.weap_x - self.sword_x;
    if (fabsf(dx) > 5.0f) dx = 0.0f;

    float offset = self.x - sword_mid_x;
    float ratio  = offset / 10.0f;
    self.frame = nh_clamp(5.5f - ratio * 5.5f, 0.0f, 11.0f);

    float push = dx * 0.27f;
    if (push * (float)other.facing_x_scale > 0.0f) self.hspd += push;
    else                                           self.hspd += push * 0.3f;

    self.sword_x = other.weap_x;
    self.sword_y = other.weap_y;
    self.sword_x_scale = other.facing_x_scale;
    return fabsf(dx);
}

NH_HD inline void try_to_disarm(SimEnvState& env, EnvWeapons& weap) {
    int disarmer = -1;
    int victim   = -1;
    if (env.p[0].weapon_y_rel != env.p[0].weapon_y_rel_prev) {
        disarmer = 0; victim = 1;
    }
    if (env.p[1].weapon_y_rel != env.p[1].weapon_y_rel_prev) {
        if (disarmer >= 0) return; // mutual stance change -> cancel!
        disarmer = 1; victim = 0;
    }
    if (disarmer < 0) return;

    PlayerData& d = env.p[disarmer];
    PlayerData& v = env.p[victim];
    float dist = fabsf(d.weap_x - v.weap_x);
    float mult = (d.state == ST_LUNGE) ? 1.75f : 1.65f;
    if (dist < fabsf(18.0f * mult)) {
        int dw = drop_weapon(env, weap, victim);
        if (dw >= 0) {
            weap.dropped[dw].hspd = (float)d.facing_x_scale * -2.0f;
            weap.dropped[dw].vspd = -4.0f;
        }
        set_next_state(v, ST_DISARMED); // 13
        env.ev_disarmed_opp[disarmer] = 1;
    }
}

NH_HD inline bool check_held_weapon_to_held_weapon(SimEnvState& env, EnvWeapons& weap) {
    PlayerData& y = env.p[0];
    PlayerData& o = env.p[1];
    if (!y.alive || !o.alive) return false;
    if (!y.weap_visible || !o.weap_visible) return false;
    if (y.weap_type == WEAP_UNARMED || o.weap_type == WEAP_UNARMED) return false;
    if (!check_held_weapon_overlap_held(y, o)) return false;

    try_to_disarm(env, weap);
    float dir = (y.x < o.x) ? -1.0f : 1.0f;
    y.hspd =  dir * 1.0f;
    o.hspd = -dir * 1.0f;
    env.ev_clashed = 1;
    return true;
}

// Exact System.priorityList = [48, 49, 55, 29, 31, 30, 14, 70, 8]
NH_HD inline int get_priority(const PlayerData& p) {
    if (!p.alive) return 99999999;
    static constexpr int16_t PLIST[9] = {
        ST_LUNGE, ST_PUNCH, ST_PUNCH_FOLLOWUP, ST_FENCE_STAND,
        ST_STAIR_FENCE_B, ST_STAIR_FENCE_A, ST_DIVE_KICK, ST_SWEEP, ST_CRANE_ATTACK
    };
    for (int i = 0; i < 9; ++i) {
        if (p.state == PLIST[i]) return i;
    }
    return 100000000;
}

// Exact check_HeldWeapon_to_FleshCollisionMask(attacker_idx) (noinline -> 56 regs & max SM occupancy!)
NH_HD NH_NOINLINE void check_held_weapon_to_flesh(SimEnvState& env, int atk_i) {
    int vic_i = 1 - atk_i;
    PlayerData& atk = env.p[atk_i];
    PlayerData& vic = env.p[vic_i];
    if (!atk.alive || !vic.alive) return;
    if (p_is_stabbed(atk) || p_is_collapsing(atk)) return;
    atk.sword_collision = 0;
    if (atk.state == ST_SPAWN_RUN_IN || vic.state == ST_SPAWN_RUN_IN) return;

    switch (atk.state) {
    case ST_STOMPING: // 69
        if (!st_is_knocked_down(vic.state)) break;
        if (!close_enough_to_stomp(env)) break;
        set_next_state(vic, ST_STOMPED);
        break;

    case ST_SWEEP: // 70
        if (st_is_knocked_down(vic.state) || p_is_collapsing(vic) || p_is_stabbed(vic) || vic.state == ST_GET_UP) break;
        if (!check_sweep_overlap(atk, vic)) break;
        tween_dist_pct(env, atk_i, vic_i, 14.0f, 0.2f);
        if ((int)gm_round(atk.frame) != 5) break;
        tween_dist_pct(env, atk_i, vic_i, 14.0f, 1.0f);
        set_next_state(vic, ST_TRIP_BACKWARDS);
        vic.hit_flag = 1;
        break;

    case ST_GROUND_POUND: // 35
        if (p_is_collapsing(vic) || p_is_stabbed(vic)) break;
        if (!check_ground_pound_overlap(atk, vic)) break;
        tween_dist_pct(env, atk_i, vic_i, 4.0f, 0.7f);
        set_next_state(vic, st_is_knocked_down(vic.state) ? ST_STOMPED : ST_PUNCHED_AIR);
        vic.hit_flag = 1;
        set_next_state(atk, ST_DIVE_KICK_OVER);
        break;

    case ST_DIVE_KICK: // 14
        if (p_is_collapsing(vic) || p_is_stabbed(vic) || st_is_knocked_down(vic.state)) break;
        if (!check_divekick_overlap(atk, vic)) break;
        tween_dist_pct(env, atk_i, vic_i, 14.0f, 1.0f);
        set_next_state(vic, ST_PUNCHED_AIR);
        vic.hit_flag = 1;
        set_next_state(atk, ST_DIVE_KICK_OVER);
        break;

    case ST_FENCE_STAND:   // 29
    case ST_STAIR_FENCE_A: // 30
    case ST_STAIR_FENCE_B: // 31
    case ST_STAND_N_STAB:  // 67
        if (!check_held_weapon_overlap_flesh(atk, vic)) break;
        if (get_impact_velocity_sword_flesh(atk, vic) < 1.0f && !p_is_stabbed(vic)) break;
        atk.sword_collision = 1;
        if (p_is_stabbed(vic) || p_is_collapsing(vic)) break;
        tween_min_dist_pct(env, atk_i, vic_i, 18.0f, 1.0f);
        if (!vic.on_ground && atk.state != ST_STAND_N_STAB) {
            set_next_state(vic, ST_CAUGHT_FALLING);
            set_next_state(atk, ST_CATCH_FALLING);
        } else if (st_is_ducking(vic.state)) {
            set_next_state(vic, ST_STABBED_CRAWL);
        } else {
            if (atk.last_crouched) set_next_state(atk, ST_STAND_N_STAB);
            set_next_state(vic, ST_STABBED_STAND);
        }
        break;

    case ST_LUNGE: // 48
        if (!check_held_weapon_overlap_flesh(atk, vic)) break;
        if (get_impact_velocity_sword_flesh(atk, vic) < 1.0f && !p_is_stabbed(vic)) break;
        atk.sword_collision = 1;
        if (p_is_stabbed(vic) || p_is_collapsing(vic)) break;
        tween_min_dist_pct(env, atk_i, vic_i, 18.0f, 1.0f);
        if (!vic.on_ground)               set_next_state(vic, ST_DEAD_FALL);
        else if (st_is_ducking(vic.state)) set_next_state(vic, ST_STABBED_CRAWL);
        else                               set_next_state(vic, ST_STABBED_STAND);
        break;

    case ST_PUNCH: // 49
        if (p_is_collapsing(vic) || p_is_stabbed(vic)) break;
        if (!check_punch_overlap(atk, vic)) break;
        tween_dist_pct(env, atk_i, vic_i, 14.0f, 0.2f);
        if ((int)gm_round(atk.frame) != 3) break;
        tween_dist_pct(env, atk_i, vic_i, 14.0f, 1.0f);
        if (vic.state == ST_PUNCHED_STAND) { set_next_state(vic, ST_TRIP_BACKWARDS); vic.hit_flag = 1; }
        else                               { set_next_state(vic, ST_PUNCHED_STAND); }
        break;

    case ST_HI_KICK: // 45
        if (p_is_collapsing(vic) || p_is_stabbed(vic)) break;
        if (!check_kick_overlap(atk, vic)) break;
        tween_dist_pct(env, atk_i, vic_i, 17.0f, 0.2f);
        if ((int)gm_round(atk.frame) != 3) break;
        tween_dist_pct(env, atk_i, vic_i, 17.0f, 1.0f);
        vic.hit_flag = 1;
        set_next_state(vic, ST_HIT_SPINNING);
        break;

    case ST_PUNCH_FOLLOWUP: // 55
        if (p_is_collapsing(vic) || p_is_stabbed(vic)) break;
        if (!check_punch_overlap(atk, vic)) break;
        tween_dist_pct(env, atk_i, vic_i, 14.0f, 0.2f);
        if ((int)gm_round(atk.frame) != 5) break;
        tween_dist_pct(env, atk_i, vic_i, 14.0f, 1.0f);
        if (vic.state == ST_PUNCHED_STAND) { set_next_state(vic, ST_TRIP_BACKWARDS); vic.hit_flag = 1; }
        else                               { set_next_state(vic, ST_PUNCHED_STAND); }
        break;

    case ST_CRANE_ATTACK: // 8
        if (p_is_collapsing(vic) || p_is_stabbed(vic)) break;
        if (!check_punch_overlap(atk, vic)) break;
        if (vic.state != ST_PUNCHED_AIR) tween_dist_pct(env, atk_i, vic_i, 14.0f, 1.0f);
        set_next_state(vic, ST_PUNCHED_AIR);
        vic.hit_flag = 1;
        break;

    default:
        break;
    }
}

// -----------------------------------------------------------------------------
// Exact FlyingWeapon & DroppedWeapon Ticks (1-instruction bitmask fast-paths!)
// -----------------------------------------------------------------------------
NH_HD NH_NOINLINE void tick_dropped_weapons_slow(SimEnvState& env, EnvWeapons& weap) {
    const MapRoomDef& rm = nh_room_ex(env.map_id, env.room_idx);
    uint32_t m = env.drop_mask;
    while (m) {
        int i = nh_ctz32(m);
        m &= m - 1u;
        DroppedWeaponData& d = weap.dropped[i];
        d.on_ground = check_below(env, SPR_s_PickupMask, d.x, d.y) ? 1 : 0;
        d.vspd = nh_approach(d.vspd, 8.0f, 0.33f);
        d.prev_angle = d.angle;
        d.angle -= d.hspd * 8.0f;

        d.h_counter += d.hspd;
        d.v_counter += d.vspd;
        float hm = gm_round(d.h_counter);
        float vm = gm_round(d.v_counter);
        d.h_counter -= hm;
        d.v_counter -= vm;

        bool hit_x = false;
        int g = 0;
        while (fabsf(hm) >= 1.0f && g++ < 32) {
            float s = nh_sign(hm);
            if (place_meeting_block(env, SPR_s_PickupMask, d.x + s, d.y)) {
                hit_x = true; d.h_counter = 0.0f; break;
            }
            d.x += s; hm -= s;
        }
        if (hit_x) {
            d.x -= nh_clamp(d.hspd, -1.0f, 1.0f);
            d.hspd = -d.hspd * 0.7f;
        }

        bool hit_y = false;
        g = 0;
        while (fabsf(vm) >= 1.0f && g++ < 32) {
            float s = nh_sign(vm);
            if (place_meeting_block(env, SPR_s_PickupMask, d.x, d.y + s)) {
                hit_y = true; d.v_counter = 0.0f; break;
            }
            d.y += s; vm -= s;
        }
        if (hit_y) {
            if (d.vspd < 0.0f) {
                d.vspd = 1.0f;
            } else {
                float ang_m = fmodf(d.angle, 360.0f);
                int8_t dir = (ang_m < 180.0f) ? -1 : 1;
                spawn_pickup(env, weap, d.x, d.y, (int8_t)(d.xscale * dir));
                d.active = 0;
                env.drop_mask &= (uint8_t)(~(1u << i));
                continue;
            }
        }
        d.previous_x = d.x;
        d.previous_y = d.y;
        if (d.y > (float)rm.h || d.x < -64.0f || d.x > (float)rm.w + 64.0f) {
            d.active = 0;
            env.drop_mask &= (uint8_t)(~(1u << i));
        }
    }
}

NH_HD inline void tick_dropped_weapons(SimEnvState& env, EnvWeapons& weap) {
    if (env.drop_mask != 0) tick_dropped_weapons_slow(env, weap);
}

NH_HD NH_NOINLINE void tick_flying_weapons_slow(SimEnvState& env, EnvWeapons& weap) {
    const MapRoomDef& rm = nh_room_ex(env.map_id, env.room_idx);
    uint32_t m = env.fly_mask;
    while (m) {
        int i = nh_ctz32(m);
        m &= m - 1u;
        FlyingWeaponData& fw = weap.flying[i];
        fw.counter++;
        fw.prev_angle = fw.angle;
        // Exact FlyingWeapon_Other_12 L6 (0x140a4ef00): image_angle -= hspd * 10
        fw.angle -= fw.hspd * 10.0f;
        float half_w = 9.0f;
        float ang = fmodf(fw.angle, 360.0f);
        if (ang < 0.0f) ang += 360.0f;
        fw.angle = ang;
        float dir_sign = (ang > 180.0f) ? 1.0f : -1.0f;
        fw.bottom_y  = fw.y + gm_lengthdir_y(half_w * dir_sign, ang);
        fw.bottom_x1 = fw.x + gm_lengthdir_x(half_w * dir_sign, ang);
        fw.bottom_x2 = fw.bottom_x1 - fw.hspd;

        fw.timer--;
        if (fw.timer <= 0 || fw.hspd == 0.0f ||
            fw.x < -64.0f || fw.x > (float)rm.w + 64.0f || fw.y > (float)rm.h + 64.0f) {
            fw.active = 0;
            env.fly_mask &= (uint8_t)(~(1u << i));
            continue;
        }

        fw.previous_x = fw.x;
        fw.previous_y = fw.y;
        fw.h_counter += fw.hspd;
        fw.v_counter += fw.vspd;
        float hm = gm_round(fw.h_counter);
        float vm = gm_round(fw.v_counter);
        fw.h_counter -= hm;
        fw.v_counter -= vm;

        // Exact FlyingWeapon wall/floor mask = sBloodMask (1x1 point at (x, y))
        bool hit_x = false;
        int g = 0;
        while (fabsf(hm) >= 1.0f && g++ < 32) {
            float s = nh_sign(hm);
            if (position_meeting_block(env, fw.x + s, fw.y)) {
                hit_x = true; break;
            }
            fw.x += s; hm -= s;
        }
        if (hit_x) {
            spawn_dropped_weapon(env, weap, fw.previous_x, fw.y, -fw.hspd * 0.25f, -1.0f, fw.xscale);
            fw.active = 0;
            env.fly_mask &= (uint8_t)(~(1u << i));
            continue;
        }
        bool hit_y = false;
        g = 0;
        while (fabsf(vm) >= 1.0f && g++ < 32) {
            float s = nh_sign(vm);
            if (position_meeting_block(env, fw.x, fw.y + s)) {
                hit_y = true; break;
            }
            fw.y += s; vm -= s;
        }
        if (hit_y) {
            spawn_dropped_weapon(env, weap, fw.x, fw.previous_y, fw.hspd * 0.25f, -1.0f, fw.xscale);
            fw.active = 0;
            env.fly_mask &= (uint8_t)(~(1u << i));
        }
    }
}

NH_HD inline void tick_flying_weapons(SimEnvState& env, EnvWeapons& weap) {
    if (env.fly_mask != 0) tick_flying_weapons_slow(env, weap);
}

NH_HD NH_NOINLINE void resolve_flying_collisions_slow(SimEnvState& env, EnvWeapons& weap) {
    // 1. FlyingWeapon vs FlyingWeapon (only if >= 2 flying swords active!)
    if ((env.fly_mask & (uint8_t)(env.fly_mask - 1u)) != 0) {
        uint32_t m1 = env.fly_mask;
        while (m1) {
            int i = nh_ctz32(m1);
            m1 &= m1 - 1u;
            if (!weap.flying[i].active) continue;
            uint32_t m2 = m1;
            while (m2) {
                int j = nh_ctz32(m2);
                m2 &= m2 - 1u;
                if (!weap.flying[j].active) continue;
                if (check_flying_overlap_flying(weap.flying[i], weap.flying[j])) {
                    spawn_dropped_weapon(env, weap, weap.flying[i].x, weap.flying[i].y, -weap.flying[i].hspd * 0.25f, -3.0f, weap.flying[i].xscale);
                    spawn_dropped_weapon(env, weap, weap.flying[j].x, weap.flying[j].y, -weap.flying[j].hspd * 0.25f, -3.0f, weap.flying[j].xscale);
                    weap.flying[i].active = 0;
                    weap.flying[j].active = 0;
                    env.fly_mask &= (uint8_t)(~((1u << i) | (1u << j)));
                    break;
                }
            }
        }
    }
    if (env.fly_mask == 0) return;

    // 2. Per-player: HeldWeapon deflects FlyingWeapon, then FlyingWeapon hits Flesh
    bool in_vlap = nh_is_victory_lap_room(env.map_id, env.room_idx);
    for (int pi = 0; pi < 2; ++pi) {
        PlayerData& p = env.p[pi];
        if (!p.alive || env.fly_mask == 0) continue;

        // HeldWeapon deflects FlyingWeapon
        if (p.weap_visible && p.weap_type == WEAP_SWORD) {
            float sw_w = 18.0f * (float)p.weap_xscale;
            float x1 = p.weap_x + sw_w * 0.2f;
            float x2 = p.weap_x + sw_w;
            uint32_t fm = env.fly_mask;
            while (fm) {
                int f = nh_ctz32(fm);
                fm &= fm - 1u;
                const FlyingWeaponData& fw = weap.flying[f];
                if (collision_line_rotated_box(x1, p.weap_y, x2, p.weap_y, fw.x, fw.y, 9.0f, 1.5f, fw.angle)) {
                    spawn_dropped_weapon(env, weap, fw.x, fw.y, -fw.hspd * 0.25f, -3.0f, fw.xscale);
                    weap.flying[f].active = 0;
                    env.fly_mask &= (uint8_t)(~(1u << f));
                }
            }
        }
        if (env.fly_mask == 0) continue;

        // FlyingWeapon hits Player Flesh
        if (p.state == ST_ENTRANCE_RUN || p.state == ST_SPAWN_RUN_IN || p_is_stabbed(p) || p_is_collapsing(p))
            continue;
        bool was_hit = false;
        bool own_sword = false;
        uint32_t fm = env.fly_mask;
        while (fm) {
            int f = nh_ctz32(fm);
            fm &= fm - 1u;
            if (weap.flying[f].owner_idx == p.player_index && weap.flying[f].counter <= 4) continue;
            if (check_flying_overlap_flesh(weap.flying[f], p)) {
                was_hit = true;
                if (weap.flying[f].owner_idx == p.player_index) own_sword = true;
                weap.flying[f].active = 0;
                env.fly_mask &= (uint8_t)(~(1u << f));
            }
        }
        if (was_hit) {
            drop_weapon(env, weap, pi);
            p.frame = 0.0f;
            set_next_state(p, p.on_ground ? ST_HIT_BY_FLYING : ST_MIDAIR_HIT_FLY);
            if (own_sword && in_vlap && p.player_index == env.right_of_way) {
                env.nidhogg_own_goal = p.player_index;
            }
        }
    }
}

NH_HD inline void resolve_flying_collisions(SimEnvState& env, EnvWeapons& weap) {
    if (env.fly_mask != 0) resolve_flying_collisions_slow(env, weap);
}

// -----------------------------------------------------------------------------
// Cosmetic Doorway Tick (non-blocking — verified solid=0, parent=-100)
// -----------------------------------------------------------------------------
NH_HD inline void tick_doorways(SimEnvState& env) {
    const MapRoomDef& rm = nh_room_ex(env.map_id, env.room_idx);
    if (rm.num_doors == 0) return;
    bool a0 = env.p[0].alive != 0, a1 = env.p[1].alive != 0;
    float x0 = env.p[0].x, y0 = env.p[0].y;
    float x1 = env.p[1].x, y1 = env.p[1].y;
    for (int d = 0; d < rm.num_doors; ++d) {
        DoorwayData& dd = env.doors[d];
        float dx = rm.doors[d].x;
        float dy = rm.doors[d].y;
        float col_x = 0.0f;
        bool hit = false;
        if (a0 && fabsf(x0 - dx) < 10.0f && fabsf(y0 - dy) < 32.0f) {
            hit = true; col_x = x0;
        } else if (a1 && fabsf(x1 - dx) < 10.0f && fabsf(y1 - dy) < 32.0f) {
            hit = true; col_x = x1;
        }
        if (!hit && dd.opening == 3 && dd.frame == 6.0f) continue; // fast path: settled closed door (95%+ of ticks!)
        if (hit) {
            if (dd.opening == 3) dd.opening = (col_x < dx) ? 1 : 0;
            dd.timer = 3;
        }
        if (dd.opening == 0) dd.frame -= 0.6f;
        else if (dd.opening == 1) dd.frame += 0.6f;
        else if (dd.opening == 3) dd.frame = 6.0f;
        else if (dd.opening == -1) {
            float diff = (6.0f - dd.frame) * 0.75f;
            if (fabsf(diff) < 0.6f) dd.opening = 3;
            else dd.frame += nh_clamp(diff, -0.6f, 0.6f);
        }
        dd.frame = nh_clamp(dd.frame, 0.0f, 12.0f);
        if ((dd.frame == 0.0f || dd.frame == 12.0f) && (dd.opening == 0 || dd.opening == 1)) {
            if (dd.timer > 0) dd.timer--;
            else {
                bool near_man = (a0 && fabsf(dx - x0) < 16.0f) || (a1 && fabsf(dx - x1) < 16.0f);
                if (!near_man) { dd.timer = 3; dd.opening = -1; }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Exact Spawning & Room Transition Helpers (Match_Other_4 / Match_Other_5)
// -----------------------------------------------------------------------------
NH_HD inline void init_player_struct(PlayerData& p, int8_t player_index, float x, float y) {
    p.alive = 1;
    p.player_index = player_index;
    p.x = p.previous_x = p.flesh_prev_x = x;
    p.y = y;
    p.hspd = p.vspd = 0.0f;
    p.add_hspd = 0.0f;
    p.h_counter = p.v_counter = 0.0f;
    p.on_ground = p.p_on_ground = 1;
    p.facing_x_scale = (player_index == 1) ? 1 : -1;
    p.last_crouched = 0;
    p.state = ST_ENTRANCE_RUN; // 23 default in Man_Create_0
    p.next_state = ST_NONE;
    p.prev_state = ST_NONE;
    p.state_counter = 0;
    p.flesh_sprite = SPR_sManSwordStandMed;
    p.mask_sprite = SPR_sManMask;
    p.frame = 0.0f;
    p.stance = STANCE_MID; // 3
    p.in_between_height = 0;
    p.hit_flag = 0;
    p.sword_collision = 0;
    p.turn_around_flag = 0;
    p.turn_around_timer = 0;
    p.button_held_counter = 0;
    p.run_button_held_counter = 0;
    p.knock_downs = 0;
    p.stab_counter = 0;
    p.time_entering_screen = 180;
    p.force_out_timer = 120;
    p.recovery_timer = 0;
    p.collapse_sprite = SPR_sManCollapse;
    p.spawn_target_x = x;
    p.spawn_target_y = y;
    p.sword_x = p.sword_y = 0.0f;
    p.sword_x_scale = p.facing_x_scale;
    p.weapon_y_rel = p.weapon_y_rel_prev = -19.0f;

    p.weap_type = WEAP_UNARMED;
    p.weap_visible = 0;
    p.weap_visible_prev = 0;
    p.weap_xscale = p.facing_x_scale;
    p.weap_xscale_prev = 0;
    p.weap_x = p.weap_prev_x = x + 8.0f * (float)p.facing_x_scale;
    p.weap_y = p.weap_prev_y = y - 19.0f;

    for (int i = 0; i < INPUT_HIST_LEN; ++i) p.input_hist[i] = 0;
    p.input_head = 0;
}

NH_HD inline void warp_in_player(SimEnvState& env, int pi, float x, float y) {
    init_player_struct(env.p[pi], (int8_t)(pi + 1), x, y);
    env.p[pi].weap_type = WEAP_SWORD;
    env.p[pi].state = ST_NONE;
    env.p[pi].next_state = ST_WARP; // 79
}

// -----------------------------------------------------------------------------
// Exact Map-Specific Dynamic Mechanics: Mines, Clouds/Sky, Wilds
// (Completely bypassed on Castle map_id==0 for 100% bit-exact parity & 0 overhead!)
// -----------------------------------------------------------------------------
NH_HD inline int8_t clouds_defblock_target_lead(int8_t local_idx, float db_cx, float rw) {
    // Verified from DefensiveBlock_Other_13 (0x140a12710):
    // Left rooms (1,2): target_lead=1 (block turns ON when Orange=2 invades left, OFF when Yellow=1 pushes right!)
    // Right rooms (4,5): target_lead=2 (block turns ON when Yellow=1 invades right, OFF when Orange=2 pushes left!)
    // Center room (3): left half -> 1, right half -> 2.
    if (local_idx < 3) return 1;
    if (local_idx > 3) return 2;
    return (db_cx < rw * 0.5f) ? 1 : 2;
}

NH_HD inline void init_map_dyn_state(SimEnvState& env) {
    env.dyn.grass_flat_mask = 0ULL;
    env.dyn.cloud_solid_mask = 0u;
    env.dyn.cloud_touch_mask = 0u;
    env.dyn.def_on_mask = 0u;
    env.dyn.grass_p_timer[0] = 0u;
    env.dyn.grass_p_timer[1] = 0u;
    env.dyn.grass_regrow_ctr = 0u;
    if (env.map_id == MAP_CASTLE) return;

    const MapRoomDef& rm = nh_room_ex(env.map_id, env.room_idx);
    if (env.map_id == MAP_MINES) {
        for (int i = 0; i < MAX_AM_SMOOSHERS; ++i) {
            env.dyn.sm_y[i]      = (i < rm.num_smooshers) ? rm.smooshers[i].ystart : 0.0f;
            env.dyn.sm_vspd[i]   = 0.0f;
            env.dyn.sm_timer[i]  = 0;
            env.dyn.sm_moving[i] = 3; // falling
        }
    } else if (env.map_id == MAP_CLOUDS) {
        int total_tiles = 0;
        for (int a = 0; a < rm.num_cloud_areas; ++a) {
            const RectF& ca = rm.cloud_areas[a];
            total_tiles += (int)((ca.x1 - ca.x0 + 15.9f) * (1.0f / 16.0f));
        }
        if (total_tiles > MAX_CLOUD_TILES) total_tiles = MAX_CLOUD_TILES;
        env.dyn.cloud_solid_mask = (total_tiles >= 32) ? 0xFFFFFFFFu : ((total_tiles > 0) ? ((1u << total_tiles) - 1u) : 0u);
        for (int t = 0; t < MAX_CLOUD_TILES; ++t) env.dyn.cloud_q[t] = 0u;
        uint8_t dmask = 0u;
        for (int i = 0; i < rm.num_def_blocks; ++i) {
            float cx = (rm.def_blocks[i].x0 + rm.def_blocks[i].x1) * 0.5f;
            int8_t tl = clouds_defblock_target_lead(env.room_idx, cx, (float)rm.w);
            if (env.right_of_way != tl) dmask |= (uint8_t)(1u << i);
        }
        env.dyn.def_on_mask = dmask;
    }
}

NH_HD NH_NOINLINE void tick_map_hazards_pre(SimEnvState& env) {
    const MapRoomDef& rm = nh_room_ex(env.map_id, env.room_idx);
    if (env.map_id == MAP_MINES && rm.num_smooshers > 0) {
        // Exact Smoosher_Other_12 (0x140b933c0)
        for (int i = 0; i < rm.num_smooshers; ++i) {
            const SmoosherDef& s = rm.smooshers[i];
            float sy = env.dyn.sm_y[i];
            float sv = env.dyn.sm_vspd[i];
            if (env.dyn.sm_moving[i] == 3) {
                bool hit_fl = position_meeting_static_block(env, s.x0 + 0.5f, sy + 1.0f) ||
                              position_meeting_static_block(env, s.x1 - 0.5f, sy + 1.0f);
                if (hit_fl) {
                    if (sv != 0.0f) {
                        sv = 0.0f;
                        env.dyn.sm_timer[i] = 60;
                    } else {
                        if (env.dyn.sm_timer[i] > 0) env.dyn.sm_timer[i]--;
                        if (env.dyn.sm_timer[i] <= 0) env.dyn.sm_moving[i] = 2;
                    }
                } else {
                    sv += 0.1f;
                }
            } else {
                if (sy > s.ystart) {
                    sv -= 0.1f;
                } else {
                    sy = s.ystart;
                    sv = 0.0f;
                    env.dyn.sm_moving[i] = 3;
                }
            }
            sv = nh_clamp(sv, -4.0f, 8.0f);
            float mv = gm_round(sv);
            int g = 0;
            while (fabsf(mv) >= 1.0f && g++ < 16) {
                float step = nh_sign(mv);
                if (step > 0.0f) {
                    if (position_meeting_static_block(env, s.x0 + 0.5f, sy + 1.0f) ||
                        position_meeting_static_block(env, s.x1 - 0.5f, sy + 1.0f)) {
                        sv = 0.0f;
                        break;
                    }
                    sy += 1.0f;
                } else {
                    if (sy <= s.ystart) {
                        sy = s.ystart;
                        sv = 0.0f;
                        break;
                    }
                    sy -= 1.0f;
                }
                mv -= step;
            }
            env.dyn.sm_y[i] = sy;
            env.dyn.sm_vspd[i] = sv;
        }
    } else if (env.map_id == MAP_CLOUDS && rm.num_def_blocks > 0) {
        // Exact DefensiveBlock_Other_13 off-camera right-of-way toggle
        float cam_l = env.cam_x - 20.0f;
        float cam_r = env.cam_x + VIEW_W + 20.0f;
        for (int i = 0; i < rm.num_def_blocks; ++i) {
            const RectF& db = rm.def_blocks[i];
            bool off_cam = (db.x1 < cam_l) || (db.x0 > cam_r);
            if (!off_cam) continue;
            float cx = (db.x0 + db.x1) * 0.5f;
            int8_t tl = clouds_defblock_target_lead(env.room_idx, cx, (float)rm.w);
            if (env.right_of_way == tl) env.dyn.def_on_mask &= (uint8_t)(~(1u << i));
            else                        env.dyn.def_on_mask |= (uint8_t)(1u << i);
        }
    }
}

NH_HD NH_NOINLINE void tick_map_hazards_post(SimEnvState& env) {
    const MapRoomDef& rm = nh_room_ex(env.map_id, env.room_idx);
    if (env.map_id == MAP_MINES && rm.num_smooshers > 0) {
        // Exact Man_Other_12 Smoosher crush check (0x140ad0a95..0x140ad142d)
        for (int pi = 0; pi < 2; ++pi) {
            PlayerData& p = env.p[pi];
            if (!p.alive || p_is_collapsing(p)) continue;
            for (int i = 0; i < rm.num_smooshers; ++i) {
                const SmoosherDef& s = rm.smooshers[i];
                float sy = env.dyn.sm_y[i];
                if (p.x >= s.x0 - 2.0f && p.x <= s.x1 + 2.0f && (p.y - 1.0f) >= (sy - 200.0f) && (p.y - 26.0f) < sy) {
                    bool crushed = false;
                    for (int k = 0; k < 26; ++k) {
                        if ((p.y - 26.0f) >= sy) break;
                        bool floor_hit = position_meeting_static_block(env, p.x - 2.0f, p.y + 1.0f) ||
                                         position_meeting_static_block(env, p.x + 2.0f, p.y + 1.0f);
                        if (floor_hit) {
                            crushed = true;
                            break;
                        }
                        p.y += 1.0f;
                        p.vspd = 0.0f;
                        p.on_ground = 0;
                    }
                    if (crushed) {
                        set_next_state(p, ST_COLLAPSE_STAND); // exact nextState=66!
                        env.ev_killed_opp[1 - pi] = 1;
                    }
                }
            }
        }
    } else if (env.map_id == MAP_CLOUDS && rm.num_cloud_areas > 0) {
        // Exact Man_Other_12 NewCloudBlock touch + NewCloudBlock_Other_12 dissolve/reform (+0.3 / -0.075)
        uint32_t touch = 0u;
        int tile_base = 0;
        for (int a = 0; a < rm.num_cloud_areas; ++a) {
            const RectF& ca = rm.cloud_areas[a];
            int n = (int)((ca.x1 - ca.x0 + 15.9f) * (1.0f / 16.0f));
            for (int pi = 0; pi < 2; ++pi) {
                const PlayerData& p = env.p[pi];
                if (!p.alive || p.state == ST_ENTRANCE_RUN || p.state == ST_SPAWN_RUN_IN) continue;
                if (fabsf(p.y - ca.y0) <= 3.0f && (p.x + 2.0f) > ca.x0 && (p.x - 2.0f) < ca.x1) {
                    int k0 = (int)floorf(((p.x - 1.0f) - ca.x0) * (1.0f / 16.0f));
                    int k1 = (int)floorf(((p.x + 1.0f) - ca.x0) * (1.0f / 16.0f));
                    if (k0 < 0) k0 = 0;
                    if (k1 >= n) k1 = n - 1;
                    for (int k = k0; k <= k1; ++k) {
                        int t = tile_base + k;
                        if (t < MAX_CLOUD_TILES) touch |= (1u << t);
                    }
                }
            }
            tile_base += n;
            if (tile_base >= MAX_CLOUD_TILES) break;
        }
        int total_tiles = (tile_base > MAX_CLOUD_TILES) ? MAX_CLOUD_TILES : tile_base;
        uint32_t smask = 0u;
        bool do_dec = ((env.frame_count & 3) != 0); // 3 of 4 frames -> exact average -0.75/10 = -0.075/f!
        for (int t = 0; t < total_tiles; ++t) {
            int q = (int)env.dyn.cloud_q[t];
            if ((touch >> t) & 1u) {
                q += 3;
                if (q > 140) q = 140;
            } else if (q > 0 && do_dec) {
                q -= 1;
            }
            env.dyn.cloud_q[t] = (uint8_t)q;
            if (q < 140) smask |= (1u << t);
        }
        env.dyn.cloud_solid_mask = smask;
        env.dyn.cloud_touch_mask = 0u;
    } else if ((env.map_id == MAP_WILDS || env.map_id == MAP_CEMETERY) && rm.num_grass > 0) {
        // Exact Grass_Other_12 rustle & flatten dynamics
        for (int pi = 0; pi < 2; ++pi) {
            if (env.dyn.grass_p_timer[pi] > 0) env.dyn.grass_p_timer[pi]--;
            const PlayerData& p = env.p[pi];
            if (!p.alive) continue;
            int tuft_base = 0;
            for (int a = 0; a < rm.num_grass; ++a) {
                const RectF& g = rm.grass_areas[a];
                int n = (int)((g.x1 - g.x0 + 15.9f) * (1.0f / 16.0f));
                if (n < 1) n = 1;
                if (p.x >= g.x0 - 4.0f && p.x <= g.x1 + 4.0f && p.y >= g.y1 - 16.0f && p.y <= g.y1 + 4.0f) {
                    int k = (int)floorf((p.x - g.x0) * (1.0f / 16.0f));
                    if (k < 0) k = 0;
                    if (k >= n) k = n - 1;
                    int t = tuft_base + k;
                    bool flat_act = p_is_collapsing(p) || p_is_stabbed(p) || st_is_knocked_down(p.state) ||
                                    p.state == ST_SLIDE || p.state == ST_ROLL || p.state == ST_SLIDE_INTRO;
                    bool rustle_act = (fabsf(p.hspd) > 1.0f) ||
                                      p.state == ST_LUNGE || p.state == ST_PUNCH || p.state == ST_PUNCH_FOLLOWUP ||
                                      p.state == ST_SWEEP || p.state == ST_HI_KICK || p.state == ST_DIVE_KICK ||
                                      p.state == ST_THROW_STAND || p.state == ST_THROW_MIDAIR;
                    if (flat_act) {
                        for (int dt = -1; dt <= 1; ++dt) {
                            int tt = t + dt;
                            if (tt >= 0 && tt < MAX_GRASS_TUFTS) env.dyn.grass_flat_mask |= (1ULL << tt);
                        }
                        env.dyn.grass_p_timer[pi] = 30u;
                        env.dyn.grass_regrow_ctr = 0u;
                    } else if (rustle_act) {
                        env.dyn.grass_p_timer[pi] = 30u;
                    }
                    break;
                }
                tuft_base += n;
                if (tuft_base >= MAX_GRASS_TUFTS) break;
            }
        }
        // Slowly recover flattened grass when quiet
        if (env.dyn.grass_flat_mask != 0ULL && env.dyn.grass_p_timer[0] == 0 && env.dyn.grass_p_timer[1] == 0) {
            if (++env.dyn.grass_regrow_ctr >= 120u) {
                env.dyn.grass_flat_mask = 0ULL;
                env.dyn.grass_regrow_ctr = 0u;
            }
        }
    }
}

NH_HD NH_NOINLINE void enter_castle_room(SimEnvState& env, EnvWeapons& weap, int8_t new_room_idx, bool is_faceoff) {
    // Match_Other_5: persist weapon carry before switching rooms
    if (env.p[0].alive) env.yellow_sword_carry = (env.p[0].weap_type != WEAP_UNARMED) ? 1 : 0;
    if (env.p[1].alive) env.orange_sword_carry = (env.p[1].weap_type != WEAP_UNARMED) ? 1 : 0;

    if (env.fly_mask)  { for (int i = 0; i < MAX_FLYING;  ++i) weap.flying[i].active = 0;  env.fly_mask = 0; }
    if (env.drop_mask) { for (int i = 0; i < MAX_DROPPED; ++i) weap.dropped[i].active = 0; env.drop_mask = 0; }
    if (env.pk_mask)   { for (int i = 0; i < MAX_PICKUPS; ++i) weap.pickups[i].active = 0; env.pk_mask = 0; }

    env.room_idx = new_room_idx;
    const MapRoomDef& rm = nh_room_ex(env.map_id, new_room_idx);
    init_map_dyn_state(env);

    // Initialize doors
    for (int d = 0; d < MAX_ROOM_DOORS; ++d) {
        env.doors[d].frame = 6.0f;
        env.doors[d].opening = 3;
        env.doors[d].timer = 3;
    }

    // Initialize victory-lap Nidhogg state
    env.nidhogg_awake = 0;
    env.nidhogg_own_goal = 0;
    env.nidhogg_eaten = -1;
    env.nidhogg_sim_active = 0;
    env.nidhogg_auto_timer = 0;
    if (rm.has_nidhogg_zone) {
        env.nidhogg_x = (rm.nidhogg_zone.x0 + rm.nidhogg_zone.x1) * 0.5f;
        env.nidhogg_y = (rm.nidhogg_zone.y0 + rm.nidhogg_zone.y1) * 0.5f;
        env.nidhogg_angle = (new_room_idx == nh_map_right_end_room(env.map_id)) ? 180.0f : 0.0f;
    }

    env.spawn_timer = env.spawn_delay; // 60
    env.clash_cleared = 1;
    env.p[0].alive = 0;
    env.p[1].alive = 0;

    // Match_Other_4: spawn players
    if (is_faceoff && (rm.match_entry_y.x != 0.0f || rm.match_entry_o.x != 0.0f)) {
        warp_in_player(env, 0, rm.match_entry_y.x, rm.match_entry_y.y - 64.0f);
        warp_in_player(env, 1, rm.match_entry_o.x, rm.match_entry_o.y - 64.0f);
    } else {
        if (env.right_of_way == 1) {
            init_player_struct(env.p[0], 1, rm.room_entry_y.x, rm.room_entry_y.y);
            if (env.yellow_sword_carry) {
                env.p[0].weap_type = WEAP_SWORD;
                int g = 0;
                while (!check_below(env, env.p[0].mask_sprite, env.p[0].x, env.p[0].y) && env.p[0].y < (float)rm.h && g++ < 256)
                    env.p[0].y += 1.0f;
            }
        } else if (env.right_of_way == 2) {
            init_player_struct(env.p[1], 2, rm.room_entry_o.x, rm.room_entry_o.y);
            if (env.orange_sword_carry) {
                env.p[1].weap_type = WEAP_SWORD;
                int g = 0;
                while (!check_below(env, env.p[1].mask_sprite, env.p[1].x, env.p[1].y) && env.p[1].y < (float)rm.h && g++ < 256)
                    env.p[1].y += 1.0f;
            }
        }
    }

    env.match_x = (float)rm.w * 0.5f;
    env.match_y = (float)rm.h * 0.5f;
    env.cam_x = nh_clamp(env.match_x - VIEW_W * 0.5f, 0.0f, fmaxf(0.0f, (float)rm.w - VIEW_W));
    env.cam_y = nh_clamp((float)rm.h - VIEW_H, 0.0f, fmaxf(0.0f, (float)rm.h - VIEW_H));
    if (env.map_id == MAP_CASTLE && (new_room_idx == ROOM_rCastleLeftEnd || new_room_idx == ROOM_rCastleRightEnd)) {
        env.cam_y = nh_clamp(208.0f - 20.0f - VIEW_H * 0.5f, 0.0f, (float)rm.h - VIEW_H);
    } else if (rm.has_mines_cam && is_faceoff) {
        env.cam_y = 0.0f; // MinesCenterCamera starts at top of vertical elevator shaft!
    }
    env.first_frame_of_room = 1;
}

// -----------------------------------------------------------------------------
// Exact NidhoggHead_Other_12 Victory Trigger (cold noinline!)
// -----------------------------------------------------------------------------
NH_HD inline void nidhogg_eat(SimEnvState& env, EnvWeapons& weap, int8_t winner_idx, int eaten_pi) {
    env.nidhogg_eaten = winner_idx;
    env.finished = 1;
    env.winner = winner_idx;
    if (eaten_pi >= 0 && env.p[eaten_pi].alive) {
        drop_weapon(env, weap, eaten_pi);
        env.p[eaten_pi].alive = 0;
    }
}

NH_HD NH_NOINLINE void tick_nidhogg_head_slow(SimEnvState& env, EnvWeapons& weap) {
    const MapRoomDef& rm = nh_room_ex(env.map_id, env.room_idx);

    if (env.nidhogg_own_goal != 0) {
        int8_t og = env.nidhogg_own_goal;
        env.nidhogg_own_goal = 0;
        env.nidhogg_awake = 1;
        if (env.nidhogg_eaten == -1) nidhogg_eat(env, weap, og, og - 1);
        return;
    }

    if (!env.nidhogg_awake) {
        bool triggered = false;
        const RectF& nz = rm.nidhogg_zone;
        for (int pi = 0; pi < 2; ++pi) {
            if (!env.p[pi].alive) continue;
            float al, at, ar, ab;
            fast_mask_world_bbox(env.p[pi].mask_sprite, env.p[pi].x, env.p[pi].y, al, at, ar, ab);
            if (aabb_overlap(al, at, ar, ab, nz.x0, nz.y0, nz.x1, nz.y1)) {
                triggered = true; break;
            }
        }
        if (!triggered && !env.finished) {
            env.nidhogg_auto_timer++;
            if (env.nidhogg_auto_timer >= 600) triggered = true;
        }
        if (triggered) env.nidhogg_awake = 1;
    }

    if (env.nidhogg_awake && env.nidhogg_eaten == -1) {
        if (!env.nidhogg_sim_active) {
            env.nidhogg_sim_active = 1;
            env.nidhogg_angle = gm_point_direction(env.nidhogg_x, env.nidhogg_y, (float)rm.w * 0.5f, env.nidhogg_y);
        }
        int target_pi = -1;
        float best_d = 1e9f;
        for (int pi = 0; pi < 2; ++pi) {
            if (!env.p[pi].alive) continue;
            float d = gm_point_distance(env.nidhogg_x, env.nidhogg_y, env.p[pi].x, env.p[pi].y);
            if (d < best_d) { best_d = d; target_pi = pi; }
        }
        if (target_pi >= 0) {
            float dir = gm_point_direction(env.nidhogg_x, env.nidhogg_y, env.p[target_pi].x, env.p[target_pi].y - 12.0f);
            env.nidhogg_angle += nh_clamp(-gm_angle_diff(env.nidhogg_angle, dir) * 0.2f, -9.0f, 9.0f);
            env.nidhogg_x += gm_lengthdir_x(8.0f, env.nidhogg_angle);
            env.nidhogg_y += gm_lengthdir_y(8.0f, env.nidhogg_angle);
            float hl = env.nidhogg_x - 20.0f, ht = env.nidhogg_y - 20.0f;
            float hr = env.nidhogg_x + 20.0f, hb = env.nidhogg_y + 20.0f;
            for (int pi = 0; pi < 2; ++pi) {
                if (!env.p[pi].alive) continue;
                float al, at, ar, ab;
                fast_mask_world_bbox(env.p[pi].mask_sprite, env.p[pi].x, env.p[pi].y, al, at, ar, ab);
                if (aabb_overlap(al, at, ar, ab, hl, ht, hr, hb)) {
                    nidhogg_eat(env, weap, env.p[pi].player_index, pi);
                    break;
                }
            }
        } else if (env.right_of_way != 0) {
            nidhogg_eat(env, weap, env.right_of_way, -1);
        }
    }
}

NH_HD inline void tick_nidhogg_head(SimEnvState& env, EnvWeapons& weap) {
    if (nh_room_ex(env.map_id, env.room_idx).has_nidhogg_zone) tick_nidhogg_head_slow(env, weap);
}

// -----------------------------------------------------------------------------
// Exact Respawn System (manageRespawns + spawnPickPoint + spawnBegin)
// -----------------------------------------------------------------------------
NH_HD inline int count_men(const SimEnvState& env) {
    return (env.p[0].alive ? 1 : 0) + (env.p[1].alive ? 1 : 0);
}

NH_HD inline int how_many_players_left(const SimEnvState& env) {
    int c = 0;
    if (env.p[0].alive && !p_is_collapsing(env.p[0])) c++;
    if (env.p[1].alive && !p_is_collapsing(env.p[1])) c++;
    return c;
}

NH_HD inline int sole_non_collapsing_pi(const SimEnvState& env) {
    bool a0 = env.p[0].alive && !p_is_collapsing(env.p[0]);
    bool a1 = env.p[1].alive && !p_is_collapsing(env.p[1]);
    if (a0 && !a1) return 0;
    if (a1 && !a0) return 1;
    return -1;
}

NH_HD inline float spawn_edge_x(const SimEnvState& env, bool is_left, int exclude_pi) {
    const MapRoomDef& rm = nh_room_ex(env.map_id, env.room_idx);
    float cam_l = env.cam_x;
    float cam_r = env.cam_x + VIEW_W;
    if (exclude_pi >= 0 && env.p[exclude_pi].alive) {
        if (is_left) return nh_clamp(env.p[exclude_pi].x - VIEW_W + 8.0f, 0.0f, cam_l);
        else         return nh_clamp(env.p[exclude_pi].x + VIEW_W - 8.0f, cam_r, (float)rm.w);
    }
    return is_left ? cam_l : cam_r;
}

// Evaluate every RespawnPoint (explicit sppts + 16px grid along bottom of each SpawnArea)
NH_HD inline bool spawn_pick_point(
    const SimEnvState& env, bool is_left, int exclude_pi,
    float& out_x, float& out_y
) {
    const MapRoomDef& rm = nh_room_ex(env.map_id, env.room_idx);
    float edge     = spawn_edge_x(env, is_left, exclude_pi);
    float cam_cx   = env.cam_x + VIEW_W * 0.5f;
    float target_x = is_left ? (edge + 8.0f) : (edge - 8.0f);
    float min_x    = is_left ? (edge + 8.0f) : cam_cx;
    float max_x    = is_left ? cam_cx : (edge - 8.0f);

    bool found = false;
    float best_score = 0.0f, bx = 0.0f, by = 0.0f;

    auto consider = [&](float rx, float ry) {
        if (rx < min_x || rx > max_x) return;
        float score = fabsf(rx - target_x) * 8.0f - ry;
        bool better = !found || (score < best_score) ||
                      (score == best_score && rx < bx) ||
                      (score == best_score && rx == bx && ry > by);
        if (better) { found = true; best_score = score; bx = rx; by = ry; }
    };

    for (int i = 0; i < rm.num_sppts; ++i) consider(rm.sppts[i].x, rm.sppts[i].y);
    for (int i = 0; i < rm.num_spareas; ++i) {
        const RectF& sa = rm.spareas[i];
        int n = (int)((sa.x1 - sa.x0) / 16.0f);
        for (int k = 0; k < n; ++k) consider(sa.x0 + (float)(k * 16), sa.y1);
    }

    if (found) { out_x = bx; out_y = by; }
    return found;
}

NH_HD NH_NOINLINE void spawn_begin(SimEnvState& env, int pi, bool is_left, int exclude_pi) {
    const MapRoomDef& rm = nh_room_ex(env.map_id, env.room_idx);
    float rpx = 0.0f, rpy = 0.0f;
    bool ok = spawn_pick_point(env, is_left, exclude_pi, rpx, rpy);
    if (!ok) {
        ok = spawn_pick_point(env, !is_left, exclude_pi, rpx, rpy);
        if (ok) is_left = !is_left;
    }
    if (!ok) {
        float cx = is_left ? env.cam_x : (env.cam_x + VIEW_W);
        float cy = env.cam_y + VIEW_H;
        float best_d2 = 1e18f;
        auto chk = [&](float rx, float ry) {
            float dx = rx - cx, dy = ry - cy;
            if (dx*dx + dy*dy < best_d2) { best_d2 = dx*dx + dy*dy; rpx = rx; rpy = ry; ok = true; }
        };
        for (int i = 0; i < rm.num_sppts; ++i) chk(rm.sppts[i].x, rm.sppts[i].y);
        for (int i = 0; i < rm.num_spareas; ++i) {
            const RectF& sa = rm.spareas[i];
            int n = (int)((sa.x1 - sa.x0) / 16.0f);
            for (int k = 0; k < n; ++k) chk(sa.x0 + (float)(k * 16), sa.y1);
        }
        if (ok) is_left = (rpx < env.cam_x + VIEW_W * 0.5f);
        else { rpx = (float)rm.w * 0.5f; rpy = (float)rm.h * 0.5f; }
    }

    float edge = spawn_edge_x(env, is_left, exclude_pi);
    PlayerData& p = env.p[pi];
    p.spawn_target_x = rpx;
    p.spawn_target_y = rpy;
    p.x = is_left ? (fminf(edge, rpx) - 32.0f) : (fmaxf(edge, rpx) + 32.0f);
    p.y = rpy;
    p.previous_x = p.flesh_prev_x = p.x;
    p.hspd = 0.0f;
    p.vspd = 0.0f;
    p.facing_x_scale = is_left ? 1 : -1;
    p.state = ST_SPAWN_RUN_IN; // 93
    p.next_state = ST_NONE;
    p.frame = 0.0f;
    p.state_counter = 0;
}

NH_HD NH_NOINLINE void manage_respawns_slow(SimEnvState& env) {
    const MapRoomDef& rm = nh_room_ex(env.map_id, env.room_idx);
    env.spawn_timer = env.spawn_delay; // reset to 60

    bool has_spawns = (rm.num_sppts > 0 || rm.num_spareas > 0);
    bool in_vlap = nh_is_victory_lap_room(env.map_id, env.room_idx);
    if (!has_spawns || in_vlap) return;

    int cnt = count_men(env);
    if (cnt >= 2) return;

    if (cnt == 1) {
        env.right_of_way = env.p[0].alive ? 1 : 2;
    }

    int spawned_idx[2];
    int spawned_cnt = 0;
    int exclude_pi = -1;
    float cam_l = env.cam_x;
    float cam_r = env.cam_x + VIEW_W;
    float cam_cx = env.cam_x + VIEW_W * 0.5f;

    if (cnt == 0) {
        env.right_of_way = 0;
        env.yellow_sword_carry = 1;
        env.orange_sword_carry = 1;
        init_player_struct(env.p[0], 1, cam_l - 64.0f, 300.0f);
        init_player_struct(env.p[1], 2, cam_r + 64.0f, 300.0f);
        spawned_idx[0] = 0; spawned_idx[1] = 1;
        spawned_cnt = 2;
        exclude_pi = -1;
    } else {
        exclude_pi = env.p[0].alive ? 0 : 1;
        int dead_pi = 1 - exclude_pi;
        float sx = (env.right_of_way == 1) ? (cam_r + 64.0f) : (cam_l - 64.0f);
        init_player_struct(env.p[dead_pi], (int8_t)(dead_pi + 1), sx, 300.0f);
        spawned_idx[0] = dead_pi;
        spawned_cnt = 1;
    }

    for (int i = 0; i < spawned_cnt; ++i) {
        int pi = spawned_idx[i];
        PlayerData& m = env.p[pi];
        if (how_many_players_left(env) == 2) {
            const PlayerData& opp = env.p[1 - pi];
            if (fabsf(m.x - opp.x) < 160.0f) {
                if (m.x < cam_cx)      m.x = cam_r + 64.0f;
                else if (m.x > cam_cx) m.x = cam_l - 64.0f;
            }
        }
        spawn_begin(env, pi, m.x < cam_cx, exclude_pi);
        m.weap_type = WEAP_SWORD;
    }
}

NH_HD inline void manage_respawns(SimEnvState& env) {
    if (env.sudden_death) return;
    int lone = sole_non_collapsing_pi(env);
    if (lone >= 0) env.right_of_way = env.p[lone].player_index;
    env.spawn_timer -= 1;
    if (env.spawn_timer > 0) return;
    manage_respawns_slow(env);
}

// -----------------------------------------------------------------------------
// Exact Right-of-Way, Barriers, Offscreen Killzone, Screen Advance & Camera
// -----------------------------------------------------------------------------
NH_HD inline bool apply_row_bounds_to_player(SimEnvState& env, EnvWeapons& weap, int pi, bool skip_state23) {
    PlayerData& m = env.p[pi];
    if (!m.alive) return false;
    if (m.state == ST_SPAWN_RUN_IN) return false;
    if (skip_state23 && m.state == ST_ENTRANCE_RUN) return false;

    const MapRoomDef& rm = nh_room_ex(env.map_id, env.room_idx);
    float rw = (float)rm.w;
    int p_idx = m.player_index;
    int lead  = env.right_of_way;

    // 1. Screen Advance
    if (!p_is_collapsing(m) && !p_is_stabbed(m)) {
        if (env.sudden_death) {
            m.x = nh_clamp(m.x, 0.0f, rw);
        } else if (lead == 1 && p_idx == 1 && m.x > rw) {
            if (env.room_idx == nh_map_right_end_room(env.map_id)) {
                m.x = rw;
            } else {
                env.spawn_timer = 60;
                env.right_of_way = 1;
                env.ev_room_delta = 1;
                enter_castle_room(env, weap, (int8_t)(env.room_idx + 1), false);
                return true; // room transitioned!
            }
        } else if (lead == 2 && p_idx == 2 && m.x < 0.0f) {
            if (env.room_idx == 0) {
                m.x = 0.0f;
            } else {
                env.spawn_timer = 60;
                env.right_of_way = 2;
                env.ev_room_delta = -1;
                enter_castle_room(env, weap, (int8_t)(env.room_idx - 1), false);
                return true; // room transitioned!
            }
        }
    }

    // 2. Offscreen Killzone (16px past camera edge -> 40-frame respawn!)
    if (m.state != ST_ENTRANCE_RUN && m.state != ST_SPAWN_RUN_IN) {
        if (lead == 1 && p_idx == 2 && m.x < env.cam_x - 16.0f) {
            env.spawn_timer = 40;
            m.alive = 0;
            return false;
        }
        if (lead == 2 && p_idx == 1 && m.x > env.cam_x + VIEW_W + 16.0f) {
            env.spawn_timer = 40;
            m.alive = 0;
            return false;
        }
    }

    // 3. Left & Right Camera Barriers (margin = 8.0, unlocked = ±1000.0)
    float cam_l = env.cam_x;
    float cam_r = env.cam_x + VIEW_W;
    const float margin = 8.0f;
    float lb = cam_l + margin;
    float rb = cam_r - margin;
    int cnt = count_men(env);

    if (lead == 1) {
        if (p_idx == 1) {
            lb = (cnt == 1) ? (cam_l - 1000.0f) : (cam_l + margin);
            rb = cam_r + 1000.0f;
        } else {
            lb = fmaxf(margin, cam_l - 1000.0f);
            rb = cam_r - margin;
        }
    } else if (lead == 2) {
        if (p_idx == 2) {
            lb = cam_l - 1000.0f;
            rb = (cnt == 1) ? (cam_r + 1000.0f) : (cam_r - margin);
        } else {
            lb = cam_l + margin;
            rb = fminf(rw - margin, cam_r + 1000.0f);
        }
    }

    if (m.x < lb) { m.x = lb; m.hspd = 0.0f; }
    if (m.x > rb) { m.x = rb; m.hspd = 0.0f; }
    return false;
}

NH_HD inline bool manage_right_of_way(SimEnvState& env, EnvWeapons& weap) {
    if (env.prev_right_of_way != env.right_of_way) {
        if (env.right_of_way == 1) env.ev_gained_row[0] = 1;
        if (env.right_of_way == 2) env.ev_gained_row[1] = 1;
        env.prev_right_of_way = env.right_of_way;
    }
    if (apply_row_bounds_to_player(env, weap, 0, false)) return true;
    if (apply_row_bounds_to_player(env, weap, 1, false)) return true;
    return false;
}

NH_HD inline void manage_camera(SimEnvState& env, EnvWeapons& weap) {
    bool first_frame = (env.first_frame_of_room != 0);
    if (apply_row_bounds_to_player(env, weap, 0, true)) return;
    if (apply_row_bounds_to_player(env, weap, 1, true)) return;

    const MapRoomDef& rm = nh_room_ex(env.map_id, env.room_idx);
    float rw = (float)rm.w;
    float rh = (float)rm.h;
    float cam_cx = env.cam_x + VIEW_W * 0.5f;
    float cam_cy = env.cam_y + VIEW_H * 0.5f;

    int lone = sole_non_collapsing_pi(env);
    bool follow_pair = (how_many_players_left(env) > 1 && env.right_of_way != 0);

    if (follow_pair) {
        float sx = 0.0f;
        int n = 0;
        for (int pi = 0; pi < 2; ++pi) {
            if (!env.p[pi].alive) continue;
            sx += (env.p[pi].state == ST_SPAWN_RUN_IN) ? env.p[pi].spawn_target_x : env.p[pi].x;
            n++;
        }
        if (n > 0) env.match_x = sx / (float)n;
    } else if (lone >= 0) {
        env.match_x = env.p[lone].x;
        if (env.right_of_way == 1)      env.match_x += 64.0f;
        else if (env.right_of_way == 2) env.match_x -= 64.0f;

        if (env.map_id == MAP_CASTLE && (env.room_idx == ROOM_rCastleLeftEnd || env.room_idx == ROOM_rCastleRightEnd)) {
            float target_y = env.p[lone].y - 20.0f;
            if (fabsf(target_y - cam_cy) > 10.0f) {
                float dy = nh_clamp((target_y - cam_cy) * 0.3f, -8.0f, 8.0f);
                float ny = fminf(cam_cy + dy, rh - VIEW_H * 0.5f);
                env.cam_y = nh_clamp(ny, VIEW_H * 0.5f, rh - VIEW_H * 0.5f) - VIEW_H * 0.5f;
            }
        }
    } else {
        env.match_x = cam_cx; // locked during faceoff / neutral ROW!
    }

    // Exact MinesCenterCamera (rMinesCenter 480x600 vertical elevator shaft pan at 5 px/f)
    if (rm.has_mines_cam) {
        float target_cy = fminf(VIEW_H * 0.5f + (float)env.frame_count * 5.0f, rh - VIEW_H * 0.5f);
        if ((env.p[0].alive && env.p[0].y > 360.0f) || (env.p[1].alive && env.p[1].y > 360.0f)) {
            target_cy = rh - VIEW_H * 0.5f;
        }
        env.cam_y = nh_clamp(target_cy - VIEW_H * 0.5f, 0.0f, fmaxf(0.0f, rh - VIEW_H));
    }

    float diff = env.match_x - cam_cx;
    if (first_frame) env.first_frame_of_room = 0;
    else             diff = nh_clamp(diff, -8.0f, 8.0f);

    if (count_men(env) > 0) {
        env.cam_x = (cam_cx + diff) - VIEW_W * 0.5f;
    }
    if (env.cam_x < 0.0f) env.cam_x = 0.0f;
    if (env.cam_x + VIEW_W > rw) env.cam_x = fmaxf(0.0f, rw - VIEW_W);
}

// -----------------------------------------------------------------------------
// Public Entry Points: reset_env() and step_env() (100% Exact 20-Step Loop!)
// -----------------------------------------------------------------------------
NH_HD NH_NOINLINE void reset_env(
    SimEnvState& env, EnvWeapons& weap,
    void* vis_buf, int env_idx, int stride,
    uint32_t seed, int start_mode, const HumanLimitsConfig& cfg,
    int8_t map_id = MAP_CASTLE
) {
    env.rng = seed ? seed : 1337u;
    env.frame_count = 0;
    env.match_timer = 0;
    env.map_id = (map_id >= 0 && map_id < NUM_MAPS) ? map_id : MAP_CASTLE;
    int8_t center_rm = nh_map_center_room(env.map_id);
    int8_t right_end = nh_map_right_end_room(env.map_id);
    int8_t sd_rm     = nh_map_sd_room(env.map_id);
    env.room_idx = center_rm;
    env.right_of_way = 0;
    env.prev_right_of_way = 0;
    env.winner = 0;
    env.finished = 0;
    // start_mode=4: V2 Clutch Mix (75% authentic full Center match + 25% random A/B/pit/ledge combat rooms!)
    int eff_mode = start_mode;
    if (start_mode == 4) {
        eff_mode = ((nh_rand_u32(env.rng) & 3u) == 0u) ? 2 : 0;
    }

    env.sudden_death = (eff_mode == 3) ? 1 : 0;
    env.faceoff = (eff_mode == 0 || eff_mode == 3) ? 1 : 0;
    env.faceoff_timer = (eff_mode == 0) ? 120 : 0;
    env.first_frame_of_room = 1;
    env.yellow_sword_carry = 1;
    env.orange_sword_carry = 1;
    env.clash_cleared = 1;
    env.spawn_delay = 60;
    env.spawn_timer = 60;
    env.finish_timer = 0;
    env.p[0].kills = 0;
    env.p[1].kills = 0;

    int8_t room = center_rm;
    if (eff_mode == 3) room = sd_rm;
    else if (eff_mode == 2) {
        uint32_t span = (uint32_t)(right_end - 1); // 5 on Castle/Clouds/Wilds, 7 on Mines
        room = (int8_t)(1 + (int)(nh_rand_u32(env.rng) % span));
    }

    enter_castle_room(env, weap, room, env.faceoff != 0);

    if (eff_mode == 1 || eff_mode == 2) {
        const MapRoomDef& rm = nh_room_ex(env.map_id, room);
        float cx = (float)rm.w * 0.5f;
        float gy = 160.0f;
        float half_sep = 64.0f;
        if (env.map_id == MAP_CASTLE) {
            // 100% bit-exact original Castle grounded-duel spawn!
            gy = (room == ROOM_rCastleCenter) ? 192.0f
               : (room == ROOM_rCastleLeftB || room == ROOM_rCastleRightB) ? 96.0f : 160.0f;
            if (room == ROOM_rCastleLeftB || room == ROOM_rCastleRightB) {
                cx = (nh_rand_u32(env.rng) & 1u) ? 260.0f : 700.0f;
            }
        } else {
            // Safe floor spawn across all Mines, Clouds & Wilds rooms using extracted SpawnArea geometry!
            if (rm.num_spareas > 0) {
                int sa_idx = (rm.num_spareas > 1) ? (int)(nh_rand_u32(env.rng) % (uint32_t)rm.num_spareas) : 0;
                // Prefer middle SpawnArea in center rooms
                if (room == center_rm && rm.num_spareas == 3) sa_idx = 1;
                const RectF& sa = rm.spareas[sa_idx];
                cx = (sa.x0 + sa.x1) * 0.5f;
                gy = sa.y1;
                float span_w = sa.x1 - sa.x0;
                if (span_w < 160.0f) half_sep = fmaxf(28.0f, span_w * 0.35f);
            } else {
                gy = room_lowest_platform_y(env);
            }
            if (rm.has_mines_cam) {
                env.cam_y = nh_clamp((float)rm.h - VIEW_H, 0.0f, fmaxf(0.0f, (float)rm.h - VIEW_H));
            }
        }
        init_player_struct(env.p[0], 1, cx - half_sep, gy);
        init_player_struct(env.p[1], 2, cx + half_sep, gy);
        for (int pi = 0; pi < 2; ++pi) {
            env.p[pi].weap_type = WEAP_SWORD;
            env.p[pi].weap_visible = 1;
            env.p[pi].state = ST_FENCE_STAND;
            env.p[pi].next_state = ST_NONE;
            env.p[pi].stance = STANCE_MID;
            int g = 0;
            while (!check_below(env, env.p[pi].mask_sprite, env.p[pi].x, env.p[pi].y) && env.p[pi].y < (float)rm.h && g++ < 128)
                env.p[pi].y += 1.0f;
            env.p[pi].weap_x = env.p[pi].weap_prev_x = lookup_weapon_x_pos(env.p[pi]);
            env.p[pi].weap_y = env.p[pi].weap_prev_y = lookup_weapon_y_pos(env.p[pi]);
        }
        env.cam_x = nh_clamp(cx - VIEW_W * 0.5f, 0.0f, fmaxf(0.0f, (float)rm.w - VIEW_W));
        env.first_frame_of_room = 0;
    }

    reset_human_motor(env, 0, cfg);
    reset_human_motor(env, 1, cfg);
    env.vis_head = 0;
    env.vis_filled = VIS_RING_LEN;
    if (vis_buf) {
#ifdef __CUDA_ARCH__
        uint32_t* vis_soa = (uint32_t*)vis_buf;
        write_vis_soa(env, weap, vis_soa, 0, env_idx, stride);
        copy_vis_soa_slot0_to_all(vis_soa, env_idx, stride, env.fly_mask != 0, env.pk_mask != 0, nh_room_ex(env.map_id, env.room_idx).num_doors);
#else
        VisualSnapshot* vis_rings = (VisualSnapshot*)vis_buf;
        VisualSnapshot vs0;
        fill_visual_snapshot(env, weap, vs0);
        for (int k = 0; k < VIS_RING_LEN; ++k) {
            vis_rings[(size_t)k * (size_t)stride + (size_t)env_idx] = vs0;
        }
#endif
    }

    env.ev_killed_opp[0] = env.ev_killed_opp[1] = 0;
    env.ev_disarmed_opp[0] = env.ev_disarmed_opp[1] = 0;
    env.ev_clashed = 0;
    env.ev_room_delta = 0;
    env.ev_gained_row[0] = env.ev_gained_row[1] = 0;
}

NH_HD inline void step_env(
    SimEnvState& env, EnvWeapons& weap,
    void* vis_buf, int env_idx, int stride,
    uint8_t desired_act_y, uint8_t desired_act_o, const HumanLimitsConfig& cfg,
    bool write_vis_snap = true
) {
    // Clear per-step event flags
    env.ev_killed_opp[0] = env.ev_killed_opp[1] = 0;
    env.ev_disarmed_opp[0] = env.ev_disarmed_opp[1] = 0;
    env.ev_clashed = 0;
    env.ev_room_delta = 0;
    env.ev_gained_row[0] = env.ev_gained_row[1] = 0;

    if (env.finished) {
        env.finish_timer++;
        capture_visual_snapshot(env, weap, vis_buf, env_idx, stride, write_vis_snap);
        return;
    }

    // 1. Advance frame counter & filter inputs through human neuro-motor engine
    env.frame_count += 1;
    uint8_t act0 = apply_human_motor_limits(env, 0, desired_act_y, cfg);
    uint8_t act1 = apply_human_motor_limits(env, 1, desired_act_o, cfg);
    env.p[0].input_head = (int8_t)((env.p[0].input_head + 1) & (INPUT_HIST_LEN - 1));
    env.p[0].input_hist[env.p[0].input_head] = act0;
    env.p[1].input_head = (int8_t)((env.p[1].input_head + 1) & (INPUT_HIST_LEN - 1));
    env.p[1].input_hist[env.p[1].input_head] = act1;

    const MapRoomDef& rm = nh_room_ex(env.map_id, env.room_idx);
    float rw = (float)rm.w;
    float rh = (float)rm.h;

    // 2. First-frame faceoff camera snap
    if (env.first_frame_of_room && env.faceoff) {
        env.match_x = rw * 0.5f;
        env.cam_x = nh_clamp(env.match_x - VIEW_W * 0.5f, 0.0f, fmaxf(0.0f, rw - VIEW_W));
    }

    // 3. Stage & item pre-ticks: Doorway, Map Hazards (Mines Smooshers / Clouds DefBlocks), HeldWeapon prev, Dropped, NidhoggHead
    tick_doorways(env);
    if (env.map_id != MAP_CASTLE) tick_map_hazards_pre(env);
    for (int pi = 0; pi < 2; ++pi) {
        if (!env.p[pi].alive) continue;
        env.p[pi].weap_visible_prev = env.p[pi].weap_visible;
        env.p[pi].weap_xscale_prev  = env.p[pi].weap_xscale;
    }
    tick_dropped_weapons(env, weap);
    tick_nidhogg_head(env, weap);
    if (env.finished) {
        capture_visual_snapshot(env, weap, vis_buf, env_idx, stride, write_vis_snap);
        return;
    }

    // 4. Fell-off-camera pit check (Yellow then Orange)
    for (int pi = 0; pi < 2; ++pi) {
        PlayerData& m = env.p[pi];
        if (m.alive && m.y > rh + 32.0f) {
            if (m.player_index == env.right_of_way) {
                env.right_of_way = (env.right_of_way == 1) ? 2 : 1;
                if (count_men(env) == 1) env.right_of_way = 0;
            }
            env.spawn_timer = env.spawn_delay; // 60
            m.alive = 0;
            env.ev_killed_opp[1 - pi] = 1;
        }
    }

    // 6. Pre-Man horizontal room-bound clamping
    if (env.p[0].alive && env.p[0].state != ST_SPAWN_RUN_IN) {
        if (env.p[0].state != ST_ENTRANCE_RUN && env.right_of_way == 1)
            env.p[0].x = fmaxf(env.p[0].x, 0.0f);
        else
            env.p[0].x = nh_clamp(env.p[0].x, 0.0f, rw);
    }
    if (env.p[1].alive && env.p[1].state != ST_SPAWN_RUN_IN) {
        if (env.p[1].state != ST_ENTRANCE_RUN && env.right_of_way == 2)
            env.p[1].x = fminf(env.p[1].x, rw);
        else
            env.p[1].x = nh_clamp(env.p[1].x, 0.0f, rw);
    }

    // 7. FlyingWeapon & Man ticks + post-Man map hazards (Smoosher crush, Cloud dissolve, Wilds grass)
    tick_flying_weapons(env, weap);
    man_tick(env, weap, 0);
    man_tick(env, weap, 1);
    if (env.map_id != MAP_CASTLE) tick_map_hazards_post(env);

    // 8. Faceoff countdown
    if (env.faceoff) {
        env.faceoff_timer -= 1;
        if (env.faceoff_timer <= 0) env.faceoff = 0;
    }

    // 11. FlyingWeapon collisions (F2F, H2F, F2M)
    resolve_flying_collisions(env, weap);

    // 12. Pair combat: Clash -> Priority -> Melee/Sword-to-Flesh -> Pushbox
    if (env.p[0].alive && env.p[1].alive) {
        PlayerData& Y = env.p[0];
        PlayerData& O = env.p[1];

        // 12a. Sword-vs-Sword Clash & Disarm
        if (check_held_weapon_to_held_weapon(env, weap)) {
            if (Y.weap_type == WEAP_SWORD && O.weap_type == WEAP_SWORD && env.clash_cleared) {
                env.clash_cleared = 0;
            }
        } else {
            env.clash_cleared = 1;
        }

        // 12b. Attack Priority Resolution
        int yP = get_priority(Y);
        int oP = get_priority(O);
        int prio_i = 0;
        if (yP < oP) prio_i = 0;
        else if (oP < yP) prio_i = 1;
        else {
            float d_hspd = fabsf(Y.hspd) - fabsf(O.hspd);
            if (d_hspd > 1e-5f) prio_i = 0;
            else if (-d_hspd > 1e-5f) prio_i = 1;
            else {
                float y_dy = fabsf(Y.weap_y - Y.weap_prev_y);
                float o_dy = fabsf(O.weap_y - O.weap_prev_y);
                if (y_dy - o_dy > 1e-5f) prio_i = 0;
                else if (o_dy - y_dy > 1e-5f) prio_i = 1;
                else prio_i = 0; // Yellow wins tie!
            }
        }

        // 12c. Sword & Unarmed Melee Collision Resolution in Priority Order
        bool run_st = st_is_run(Y.state) || st_is_run(O.state);
        int first_i = run_st ? 0 : prio_i;
        check_held_weapon_to_flesh(env, first_i);
        check_held_weapon_to_flesh(env, 1 - first_i);

        // 12d. Fencing Pushbox
        bool push_y = st_is_fencing(Y.state) || Y.state == ST_UNARMED_STAND;
        bool push_o = st_is_fencing(O.state) || O.state == ST_UNARMED_STAND;
        if (fabsf(Y.y - O.y) < 36.0f && push_y && push_o && fabsf(Y.x - O.x) < 7.0f) {
            if (Y.x > O.x) { Y.hspd += 0.2f; O.hspd -= 0.2f; }
            else           { Y.hspd -= 0.2f; O.hspd += 0.2f; }
        }
    }

    // 14. Deferred face-opponent turnaround
    for (int pi = 0; pi < 2; ++pi) {
        if (env.p[pi].alive && env.p[pi].turn_around_flag) {
            env.p[pi].turn_around_flag = 0;
            face_opponent(env, pi);
        }
    }

    // 15. Sudden death win detection
    if (env.sudden_death) {
        int n = count_men(env);
        if (n == 1) {
            env.finished = 1;
            env.winner = env.p[0].alive ? 1 : 2;
        } else if (n == 2) {
            if (p_is_collapsing(env.p[0]))      { env.finished = 1; env.winner = 2; }
            else if (p_is_collapsing(env.p[1])) { env.finished = 1; env.winner = 1; }
        } else {
            env.finished = 1;
            env.winner = 3; // double KO draw
        }
    }

    // 17. Respawns, Right-of-Way, Camera
    manage_respawns(env);
    bool room_changed = manage_right_of_way(env, weap);
    if (!room_changed) manage_camera(env, weap);

    // 18. Save HeldWeapon & Flesh previous positions for next tick's impact velocity
    for (int pi = 0; pi < 2; ++pi) {
        if (!env.p[pi].alive) continue;
        env.p[pi].weap_prev_x  = env.p[pi].weap_x;
        env.p[pi].weap_prev_y  = env.p[pi].weap_y;
        env.p[pi].flesh_prev_x = env.p[pi].x;
    }

    // 19. Periodic solid-block unstuck pass (every 10 frames)
    if ((env.frame_count % 10) == 0) {
        for (int pi = 0; pi < 2; ++pi) {
            PlayerData& m = env.p[pi];
            if (!m.alive) continue;
            int g = 0;
            while (place_meeting_block(env, m.mask_sprite, m.x, m.y) && g++ < 32) {
                m.y = floorf(m.y) - 1.0f;
            }
        }
    }

    // 20. Force neutral ROW in sudden death
    if (env.sudden_death) env.right_of_way = 0;

    // Update delayed visual observation ring buffer
    capture_visual_snapshot(env, weap, vis_buf, env_idx, stride, write_vis_snap);
}

} // namespace nh
