// FastNidhoggSim - Exact Player Physics, Input, Held/Flying/Dropped Weapons,
// processNextState, stateBehavior, stateFriction, and Man_Other_12.
// Single-source-of-truth (__host__ __device__) verified 1-to-1 against Nidhogg.exe x64 YYC.
#pragma once
#include "nidhogg_collision.cuh"
#include "nidhogg_human.cuh"

namespace nh {

// -----------------------------------------------------------------------------
// Exact Input Helpers (6 physical buttons + virtual FORWARD=8, BACKWARD=9, combo(0))
// -----------------------------------------------------------------------------
NH_HD inline bool raw_bit(uint8_t mask, int b, int8_t facing) {
    if (b == BTN_FORWARD)  b = (facing >= 0) ? BTN_RIGHT : BTN_LEFT;
    if (b == BTN_BACKWARD) b = (facing >= 0) ? BTN_LEFT  : BTN_RIGHT;
    if (b < 0 || b >= NUM_BUTTONS) return false;
    return ((mask >> b) & 1u) != 0;
}

NH_HD inline bool btn_down(const PlayerData& p, int b) {
    return raw_bit(p.input_hist[p.input_head], b, p.facing_x_scale);
}

NH_HD inline bool btn_pressed(const PlayerData& p, int b) {
    uint8_t cur  = p.input_hist[p.input_head];
    uint8_t prev = p.input_hist[(p.input_head - 1) & (INPUT_HIST_LEN - 1)];
    return raw_bit(cur, b, p.facing_x_scale) && !raw_bit(prev, b, p.facing_x_scale);
}

// Exact checkPlayerIndexCombo(idx, 0): UP (2) + ATTACK (5) within a 4-frame window
NH_HD inline bool btn_combo_throw(const PlayerData& p) {
    bool up_now = btn_down(p, BTN_UP);
    bool atk_now = btn_down(p, BTN_ATTACK);
    if (!up_now || !atk_now) return false;
    bool up_p  = btn_pressed(p, BTN_UP);
    bool atk_p = btn_pressed(p, BTN_ATTACK);
    if (!up_p && !atk_p) return false;
    // Check that the OTHER button was pressed within the last 4 frames
    int other_btn = up_p ? BTN_ATTACK : BTN_UP;
    for (int d = 0; d < 4; ++d) {
        uint8_t m0 = p.input_hist[(p.input_head - d) & (INPUT_HIST_LEN - 1)];
        uint8_t m1 = p.input_hist[(p.input_head - d - 1) & (INPUT_HIST_LEN - 1)];
        if (((m0 >> other_btn) & 1u) && !((m1 >> other_btn) & 1u)) return true;
    }
    return false;
}

// -----------------------------------------------------------------------------
// Forward declarations for cross-helpers
// -----------------------------------------------------------------------------
NH_HD inline void set_next_state(PlayerData& p, int16_t st) { p.next_state = st; }
NH_HD inline int  get_weapon_type(const PlayerData& p) { return (int)p.weap_type; }
NH_HD inline void set_weapon_type(PlayerData& p, int8_t wt) { p.weap_type = wt; }
NH_HD inline void man_collide_x(SimEnvState& env, int pi);
NH_HD inline void man_collide_y(SimEnvState& env, int pi);
NH_HD inline int  drop_weapon(SimEnvState& env, EnvWeapons& weap, int pi);
NH_HD inline bool check_held_weapon_overlap_flesh(const PlayerData& attacker, const PlayerData& victim);
NH_HD inline void tween_dist_pct(SimEnvState& env, int from_i, int for_i, float dist, float pct);
NH_HD inline void tween_min_dist_pct(SimEnvState& env, int from_i, int for_i, float min_dist, float pct);
NH_HD inline bool try_to_stomp(SimEnvState& env, int pi);
NH_HD inline void try_to_punch_tween(SimEnvState& env, int pi);
NH_HD inline float get_pushed_by_sword(SimEnvState& env, int pi);

// -----------------------------------------------------------------------------
// Exact Weapon Positioning Tables & Lookups (verified from HeldWeapon_Create_0)
// -----------------------------------------------------------------------------
NH_HD inline float lookup_weapon_x_pos(const PlayerData& p) {
    static constexpr float FIST_X[14]  = {0,1,2,3,4,4,5,5,5,5,4,4,3,0};
    static constexpr float SWORD_X[16] = {3,5,7,11,13,17,17,17,17,13,11,7,5,3,0,0};
    float base_x = 8.0f;
    float extra_x = 0.0f;
    int nf = (p.flesh_sprite >= 0 && p.flesh_sprite < NUM_SPRITES) ? nh_sprite(p.flesh_sprite).frames : 1;
    int idx = (int)floorf(nh_clamp(p.frame, 0.0f, (float)(nf > 0 ? nf - 1 : 0)));
    if (p.state == ST_LUNGE || p.state == ST_UNARMED_STAND) {
        if (p.weap_type == WEAP_UNARMED) {
            if (idx >= 0 && idx < 14) extra_x += FIST_X[idx];
        } else if (p.weap_type == WEAP_SWORD) {
            if (idx >= 0 && idx < 16) extra_x += SWORD_X[idx];
        }
    }
    return p.x + (base_x + extra_x) * (float)p.facing_x_scale;
}

NH_HD inline float lookup_weapon_y_pos(const PlayerData& p) {
    // Weapon vertical offsets per stance/state:
    // y1=y-6, y2=y-12, y3=y-19, y4=y-25, y5=y-34
    if (p.weap_type != WEAP_SWORD) return p.y - 19.0f;
    if (st_is_crouched(p.state))   return p.y - 6.0f;
    if (!p.on_ground)              return p.y - 34.0f;
    if (p.state == ST_FENCE_STAND || p.state == ST_LUNGE ||
        p.state == ST_STAIR_FENCE_A || p.state == ST_STAIR_FENCE_B) {
        if (p.stance == STANCE_HIGH) return p.y - 25.0f;
        if (p.stance == STANCE_MID)  return p.y - 19.0f;
        if (p.stance == STANCE_LOW)  return p.y - 12.0f;
        return p.y - 19.0f;
    }
    if (p.state == ST_RUN_COCKED || p.state == ST_SWORD_COCKED) return p.y - 34.0f;
    return p.y - 19.0f;
}

// -----------------------------------------------------------------------------
// Exact Physics Engine: checkBelow, grandmaPhysicsBeginStep / EndStep, forceShift, force_out
// -----------------------------------------------------------------------------
NH_HD inline bool check_below(const SimEnvState& env, int mask_spr, float tx, float ty, float xoff = 0.0f, float yoff = 1.0f) {
    if (place_meeting_block(env, mask_spr, tx + xoff, ty + yoff)) return true;
    if (env.map_id == MAP_CLOUDS) {
        return check_below_clouds_passthrough(env, mask_spr, tx, ty, xoff, yoff);
    }
    return false;
}

NH_HD inline void grandma_physics_begin_step_player(SimEnvState& env, PlayerData& p) {
    p.p_on_ground = p.on_ground;
    p.on_ground = check_below(env, p.mask_sprite, p.x, p.y) ? 1 : 0;
    p.add_hspd = 0.0f;
    // Exact grandmaPhysicsBeginStep L22 (0x14037c1aa): ConveyorLeft/Right carry (-0.5 / +0.5 px/f)
    if (env.map_id == MAP_MINES && p.on_ground) {
        const MapRoomDef& rm = nh_room_ex(env.map_id, env.room_idx);
        float al, at, ar, ab;
        fast_mask_world_bbox(p.mask_sprite, p.x, p.y + 1.0f, al, at, ar, ab);
        for (int i = 0; i < rm.num_conveyors; ++i) {
            const ConveyorDef& c = rm.conveyors[i];
            if (aabb_overlap(al, at, ar, ab, c.x0, c.y0, c.x1, c.y1)) {
                p.add_hspd = c.speed;
                break;
            }
        }
    }
}

NH_HD inline bool grandma_physics_end_step_player(SimEnvState& env, int pi) {
    PlayerData& p = env.p[pi];
    p.h_counter += p.hspd + p.add_hspd;
    p.v_counter += p.vspd;
    float h_move = gm_round(p.h_counter);
    float v_move = gm_round(p.v_counter);
    p.h_counter -= h_move;
    p.v_counter -= v_move;

    bool hit_wall = false;
    int guard = 0;
    while (fabsf(h_move) >= 1.0f && guard++ < 64) {
        float s = nh_sign(h_move);
        if (place_meeting_block(env, p.mask_sprite, p.x + s, p.y)) {
            // Slope up check (1px step up)
            if (!place_meeting_block(env, p.mask_sprite, p.x + s, p.y - 1.0f)) {
                p.y -= 1.0f;
                p.x += s;
                h_move -= s;
            } else {
                hit_wall = true;
                p.h_counter = 0.0f;
                break;
            }
        } else {
            if (p.on_ground) {
                if (!place_meeting_block(env, p.mask_sprite, p.x + s, p.y + 1.0f) &&
                     place_meeting_block(env, p.mask_sprite, p.x + s, p.y + 2.0f)) {
                    p.y += 1.0f;
                }
            }
            p.x += s;
            h_move -= s;
        }
    }
    if (hit_wall) man_collide_x(env, pi);

    bool hit_vert = false;
    guard = 0;
    while (fabsf(v_move) >= 1.0f && guard++ < 64) {
        float s = nh_sign(v_move);
        if (p.vspd < 0.0f) {
            if (place_meeting_block(env, p.mask_sprite, p.x, p.y + s)) {
                hit_vert = true;
                p.v_counter = 0.0f;
                break;
            }
            p.y += s;
        } else {
            if (check_below(env, p.mask_sprite, p.x, p.y)) {
                hit_vert = true;
                p.v_counter = 0.0f;
                break;
            }
            p.y += s;
        }
        v_move -= s;
    }
    if (hit_vert) man_collide_y(env, pi);

    p.previous_x = p.x;
    return hit_wall;
}

// Returns true if shifted without hitting a wall, false if blocked by a wall
NH_HD NH_NOINLINE bool force_shift_player_horizontal(SimEnvState& env, int pi, float dx) {
    PlayerData& p = env.p[pi];
    p.h_counter += dx;
    float h_move = gm_round(p.h_counter);
    p.h_counter -= h_move;

    bool hit_wall = false;
    int guard = 0;
    while (fabsf(h_move) >= 1.0f && guard++ < 64) {
        float s = nh_sign(h_move);
        if (place_meeting_block(env, p.mask_sprite, p.x + s, p.y)) {
            if (!place_meeting_block(env, p.mask_sprite, p.x + s, p.y - 1.0f)) {
                p.y -= 1.0f;
                p.x += s;
                h_move -= s;
            } else {
                hit_wall = true;
                p.h_counter = 0.0f;
                break;
            }
        } else {
            if (p.on_ground) {
                if (!place_meeting_block(env, p.mask_sprite, p.x + s, p.y + 1.0f) &&
                     place_meeting_block(env, p.mask_sprite, p.x + s, p.y + 2.0f)) {
                    p.y += 1.0f;
                }
            }
            p.x += s;
            h_move -= s;
        }
    }
    if (hit_wall) {
        man_collide_x(env, pi);
        return false;
    }
    return true;
}

NH_HD NH_NOINLINE void force_out_player(SimEnvState& env, PlayerData& p) {
    if (!place_meeting_block(env, p.mask_sprite, p.x, p.y)) return;
    float ox = p.x, oy = p.y;
    float dist = 1.0f;
    int dir = 0;
    static constexpr float DX[4] = {1.0f, 0.0f, -1.0f, 0.0f};
    static constexpr float DY[4] = {0.0f, -1.0f, 0.0f, 1.0f};
    for (int tries = 0; tries < 200; ++tries) {
        p.x = ox + DX[dir] * dist;
        p.y = oy + DY[dir] * dist;
        if (!place_meeting_block(env, p.mask_sprite, p.x, p.y)) return;
        dir = (dir + 1) & 3;
        if (dir == 0) dist += 1.0f;
    }
}

// -----------------------------------------------------------------------------
// Exact Movement & Animation Helpers
// -----------------------------------------------------------------------------
NH_HD inline void apply_gravity(PlayerData& p, float grav) {
    if (!p.on_ground) p.vspd = nh_approach(p.vspd, 8.0f, grav);
}

NH_HD inline void apply_h_friction(PlayerData& p, float fric) {
    p.hspd = nh_approach(p.hspd, 0.0f, fric);
}

NH_HD inline void clamp_horiz_run_based_on_weapon(PlayerData& p) {
    float cap = (p.weap_type == WEAP_UNARMED) ? 2.9f : 2.5f;
    p.hspd = nh_clamp(p.hspd, -cap, cap);
}

NH_HD inline void set_flesh_sprite(PlayerData& p, int16_t spr_idx) {
    p.flesh_sprite = spr_idx;
}

NH_HD inline bool frame_speed_loop(PlayerData& p, float spd, bool loop) {
    int nf = (p.flesh_sprite >= 0 && p.flesh_sprite < NUM_SPRITES) ? nh_sprite(p.flesh_sprite).frames : 1;
    if (nf < 1) nf = 1;
    p.frame += spd;
    float max_f = (float)(nf - 1);
    bool finished = false;
    if (ceilf(p.frame) >= (float)nf || p.frame > max_f) {
        if (loop) {
            if (max_f > 0.0f) {
                int guard = 0;
                while (p.frame >= (float)nf && guard++ < 100) p.frame -= (float)nf;
                if (p.frame < 0.0f) p.frame = 0.0f;
            } else {
                p.frame = 0.0f;
            }
        } else {
            p.frame = max_f;
        }
        finished = true;
    }
    return finished;
}

NH_HD inline void move_lr_accel_fric(PlayerData& p, float accel, float fric) {
    if (btn_down(p, BTN_LEFT)) {
        if (p.hspd > 0.0f) p.hspd = nh_approach(p.hspd, 0.0f, fric);
        else               p.facing_x_scale = -1;
        p.hspd -= accel;
    }
    if (btn_down(p, BTN_RIGHT)) {
        if (p.hspd < 0.0f) p.hspd = nh_approach(p.hspd, 0.0f, fric);
        else               p.facing_x_scale = 1;
        p.hspd += accel;
    }
}

NH_HD inline void step_lr_accel_fric(PlayerData& p, float step_spd, float fric) {
    if (btn_pressed(p, BTN_RIGHT)) {
        if (p.hspd < 0.0f)       p.hspd += step_spd * 0.5f;
        else if (p.hspd < 1.8f)  p.hspd += step_spd * 0.75f;
        else                     p.hspd += step_spd;
    }
    if (btn_pressed(p, BTN_LEFT)) {
        if (p.hspd > 0.0f)       p.hspd -= step_spd * 0.5f;
        else if (p.hspd > -1.8f) p.hspd -= step_spd * 0.75f;
        else                     p.hspd -= step_spd;
    }
    p.hspd = nh_approach(p.hspd, 0.0f, fric);
}

NH_HD inline void update_turn_around_timer(PlayerData& p) {
    p.turn_around_timer -= 1;
    if (p.turn_around_timer <= 0) {
        p.turn_around_flag = 0;
        p.turn_around_timer = 10;
    }
}

NH_HD inline void face_opponent(SimEnvState& env, int pi) {
    PlayerData& p = env.p[pi];
    const PlayerData& op = env.p[1 - pi];
    if (!op.alive || p_is_collapsing(op)) return;
    p.facing_x_scale = (op.x > p.x) ? 1 : -1;
}

NH_HD inline void shift_weapon_stance(PlayerData& p, int dir_btn) {
    int8_t prev = p.stance;
    if (dir_btn == BTN_UP) {
        if (p.stance == STANCE_LOW)      { p.stance = STANCE_MID;  p.in_between_height = -1; }
        else if (p.stance == STANCE_MID) { p.stance = STANCE_HIGH; p.in_between_height = -1; }
    } else if (dir_btn == BTN_DOWN) {
        if (p.stance == STANCE_HIGH)     { p.stance = STANCE_MID;  p.in_between_height =  1; }
        else if (p.stance == STANCE_MID) { p.stance = STANCE_LOW;  p.in_between_height =  1; }
    }
    if (p.stance != prev) {
        p.run_button_held_counter = 0;
    }
}

NH_HD inline int16_t lunge_or_sword_butt(const SimEnvState& env, int pi) {
    const PlayerData& p  = env.p[pi];
    const PlayerData& op = env.p[1 - pi];
    if (op.alive && !st_is_crouched(op.state) && !p_is_collapsing(op) && !p_is_stabbed(op) && op.on_ground) {
        if (fabsf(p.x - op.x) < 16.0f) return ST_PUNCH; // 49 = sword butt!
    }
    return ST_LUNGE; // 48 = sword lunge
}

NH_HD inline bool try_to_grab_ledge(const SimEnvState& env, PlayerData& p) {
    const MapRoomDef& rm = nh_room_ex(env.map_id, env.room_idx);
    float best_d2 = 1e9f;
    float best_lx = 0.0f, best_ly = 0.0f;
    bool found = false;
    for (int i = 0; i < rm.num_ledges; ++i) {
        float dx = rm.ledges[i].x - p.x;
        float dy = rm.ledges[i].y - p.y;
        float d2 = dx * dx + dy * dy;
        if (d2 < best_d2) { best_d2 = d2; best_lx = rm.ledges[i].x; best_ly = rm.ledges[i].y; found = true; }
    }
    // Active Clouds DefensiveBlocks also spawn Ledges on their top-left & top-right corners (DefensiveBlock_Other_10 L7-L8)
    if (env.map_id == MAP_CLOUDS && env.dyn.def_on_mask != 0) {
        for (int i = 0; i < rm.num_def_blocks; ++i) {
            if (!(env.dyn.def_on_mask & (uint8_t)(1u << i))) continue;
            const RectF& db = rm.def_blocks[i];
            float cxs[2] = {db.x0, db.x1};
            for (int c = 0; c < 2; ++c) {
                float dx = cxs[c] - p.x;
                float dy = db.y0 - p.y;
                float d2 = dx * dx + dy * dy;
                if (d2 < best_d2) { best_d2 = d2; best_lx = cxs[c]; best_ly = db.y0; found = true; }
            }
        }
    }
    if (!found) return false;
    int btn = (best_lx > p.x) ? BTN_RIGHT : BTN_LEFT;
    if (!btn_down(p, btn)) return false;
    float mh = (float)nh_sprite(SPR_sManMask).h; // 26
    float dx = best_lx - p.x;
    float dy = best_ly - (p.y - mh * 0.5f);
    if (sqrtf(dx * dx + dy * dy) < 7.0f) {
        set_next_state(p, ST_HANG_EDGE);
        return true;
    }
    return false;
}

NH_HD inline void grab_ledge_or_fall(const SimEnvState& env, PlayerData& p) {
    if (!try_to_grab_ledge(env, p)) {
        set_next_state(p, ST_FALL_OVER_FWD); // 27
    }
}

NH_HD inline bool land_sliding_or_crawling(PlayerData& p) {
    if (btn_down(p, BTN_DOWN)) {
        if (fabsf(p.hspd) > 0.1f && btn_down(p, BTN_FORWARD)) {
            if (st_is_run(p.state) || p.state == ST_RUN_COCKED) set_next_state(p, ST_SLIDE_INTRO); // 61
            else                                                set_next_state(p, ST_SLIDE);       // 58
        } else {
            set_next_state(p, ST_CRAWL); // 9
        }
        return true;
    }
    return false;
}

NH_HD inline bool past_lowest_platform(const SimEnvState& env, const PlayerData& p) {
    return p.y > room_lowest_platform_y(env) + 16.0f;
}

// -----------------------------------------------------------------------------
// Exact manCollideX / manCollideY
// -----------------------------------------------------------------------------
NH_HD inline void man_collide_y(SimEnvState& env, int pi) {
    PlayerData& p = env.p[pi];
    if (p.state == ST_WARP || p.state == ST_ENTRANCE_RUN) return;
    p.vspd = 0.0f;
    p.hspd *= 0.5f;
}

NH_HD inline void man_collide_x(SimEnvState& env, int pi) {
    PlayerData& p = env.p[pi];
    if (p.state == ST_WARP || p.state == ST_ENTRANCE_RUN) return;

    bool wall_elig = st_is_run(p.state) || p.state == ST_RUN_COCKED || p.state == ST_SLIDE ||
                     p.state == ST_JUMP || p.state == ST_JUMP_COCKED || p.state == ST_FALL || p.state == ST_FALL_COCKED;
    if (fabsf(p.hspd) > 0.0f && btn_down(p, BTN_FORWARD) && wall_elig) {
        if (p.hspd > 0.0f) p.facing_x_scale = 1;
        else if (p.hspd < 0.0f) p.facing_x_scale = -1;

        if (p.vspd <= 0.0f && fabsf(p.hspd) > 1.0f) {
            set_next_state(p, ST_RUN_UP_WALL); // 53
        } else if (p.vspd > 0.0f && !p.on_ground &&
                   position_meeting_block(env, p.x + (float)p.facing_x_scale * 4.0f, p.y)) {
            set_next_state(p, ST_SLIDE_DOWN_WALL); // 62
        }
    } else if ((p.state == ST_FALL_OVER_FWD || p.state == ST_CROUCH_FALL || p.state == ST_FALL) && !p.on_ground) {
        try_to_grab_ledge(env, p);
    }
    p.hspd = 0.0f;
}

// -----------------------------------------------------------------------------
// Exact Weapon Spawning / Pickup / Dropping / Throwing (Bitmask + Cold EnvWeapons)
// -----------------------------------------------------------------------------
NH_HD NH_NOINLINE int spawn_dropped_weapon(
    SimEnvState& env, EnvWeapons& weap, float px, float py, float phspd, float pvspd, int8_t pxscale
) {
    uint32_t free_m = (~(uint32_t)env.drop_mask) & ((1u << MAX_DROPPED) - 1u);
    int slot = free_m ? nh_ctz32(free_m) : 0; // recycle oldest slot if full
    DroppedWeaponData& d = weap.dropped[slot];
    d.active = 1;
    env.drop_mask |= (uint8_t)(1u << slot);
    d.weap_type = WEAP_SWORD;
    d.xscale = (pxscale >= 0) ? 1 : -1;
    d.on_ground = 0;
    d.x = d.previous_x = px;
    d.y = d.previous_y = py;
    d.hspd = phspd;
    d.vspd = pvspd;
    d.h_counter = d.v_counter = 0.0f;
    d.angle = 0.0f;
    d.prev_angle = -1.0f;
    return slot;
}

NH_HD inline int spawn_pickup(SimEnvState& env, EnvWeapons& weap, float px, float py, int8_t pxscale) {
    uint32_t free_m = (~(uint32_t)env.pk_mask) & ((1u << MAX_PICKUPS) - 1u);
    int slot = free_m ? nh_ctz32(free_m) : 0;
    PickupData& pk = weap.pickups[slot];
    pk.active = 1;
    env.pk_mask |= (uint8_t)(1u << slot);
    pk.weap_type = WEAP_SWORD;
    pk.xscale = (pxscale >= 0) ? 1 : -1;
    pk.x = px;
    pk.y = py;
    return slot;
}

NH_HD inline int drop_weapon(SimEnvState& env, EnvWeapons& weap, int pi) {
    PlayerData& p = env.p[pi];
    if (!p.alive || p.weap_type == WEAP_UNARMED) return -1;
    int slot = spawn_dropped_weapon(env, weap, p.weap_x, p.weap_y, p.hspd, p.vspd - 2.0f, p.weap_xscale);
    p.weap_type = WEAP_UNARMED;
    p.weap_visible = 0;
    return slot;
}

NH_HD NH_NOINLINE void throw_sword(SimEnvState& env, EnvWeapons& weap, int pi) {
    PlayerData& p = env.p[pi];
    if (p.weap_type != WEAP_SWORD) return;
    p.weap_type = WEAP_UNARMED;
    p.weap_visible = 0;
    face_opponent(env, pi);

    float fhspd = (float)p.facing_x_scale * 4.0f + p.hspd * 0.25f;
    uint32_t free_m = (~(uint32_t)env.fly_mask) & ((1u << MAX_FLYING) - 1u);
    int slot = free_m ? nh_ctz32(free_m) : 0;
    FlyingWeaponData& fw = weap.flying[slot];
    fw.active = 1;
    env.fly_mask |= (uint8_t)(1u << slot);
    fw.owner_idx = p.player_index;
    fw.weap_type = WEAP_SWORD;
    fw.xscale = p.facing_x_scale;
    fw.x = lookup_weapon_x_pos(p);
    fw.y = p.y - 25.0f;
    fw.hspd = fhspd;
    fw.vspd = 0.0f;
    if (position_meeting_block(env, fw.x, fw.y)) {
        fw.x -= fw.hspd; // pull back if spawned inside wall
    }
    fw.previous_x = fw.x;
    fw.previous_y = fw.y;
    fw.h_counter = fw.v_counter = 0.0f;
    fw.angle = (p.facing_x_scale >= 0) ? 0.0f : 180.0f;
    fw.prev_angle = -1.0f;
    fw.bottom_x1 = fw.bottom_x2 = fw.x;
    fw.bottom_y = fw.y;
    fw.timer = 360;
    fw.counter = 0;

    // Throw recoil (1.5 px/frame opposite facing)
    p.hspd -= (float)p.facing_x_scale * 1.5f;
}

NH_HD inline bool try_to_pickup(SimEnvState& env, EnvWeapons& weap, int pi) {
    PlayerData& p = env.p[pi];
    if (p.weap_type != WEAP_UNARMED || env.pk_mask == 0) return false;
    int frame_i = (int)gm_round(p.frame);
    uint32_t m = env.pk_mask;
    while (m) {
        int i = nh_ctz32(m);
        m &= m - 1u;
        const PickupData& pk = weap.pickups[i];
        float x1 = pk.x;
        float x2 = pk.x + 18.0f * (float)pk.xscale;
        float py = pk.y - 3.0f;
        if (collision_line_sprite(x1, py, x2, py, p.flesh_sprite, p.x, p.y, (float)p.facing_x_scale, 1.0f, frame_i)) {
            p.weap_type = pk.weap_type;
            p.stance = STANCE_LOW; // ground pickup starts in LOW stance!
            weap.pickups[i].active = 0;
            env.pk_mask &= (uint8_t)(~(1u << i));
            return true;
        }
    }
    return false;
}

// -----------------------------------------------------------------------------
// Exact processNextState(pi) — prologue guards + ON_ENTER switch (cold noinline)
// -----------------------------------------------------------------------------
NH_HD NH_NOINLINE void process_next_state_impl(SimEnvState& env, EnvWeapons& weap, int pi) {
    PlayerData& p = env.p[pi];

    // Verified prologue transition guards
    if (p.state == ST_STOMPED && p.next_state != ST_EVAPORATE) { p.next_state = ST_NONE; return; }
    if (p.state == ST_CAUGHT_FALLING && p.next_state != ST_DEAD_FALL) { p.next_state = ST_NONE; return; }
    if (p.state == ST_ENTRANCE_RUN && p.next_state == ST_FALL_OVER_FWD) { p.next_state = ST_NONE; return; }

    p.prev_state = p.state;
    p.state = p.next_state;
    p.next_state = ST_NONE;

    if (p.hit_flag) {
        p.hit_flag = 0;
        p.knock_downs += 1;
    }
    p.frame = 0.0f;
    p.button_held_counter = 0;
    p.state_counter = 0;
    p.weap_visible = 0;

    // Verified StandNStab override: standing up from crouched into overlapping opponent!
    if (st_is_fencing(p.state) && p.last_crouched && p.weap_type == WEAP_SWORD) {
        const PlayerData& op = env.p[1 - pi];
        if (op.alive && !p_is_stabbed(op) && !p_is_collapsing(op) &&
            !st_is_knocked_down(op.state) && op.state != ST_STOMPED) {
            // Compute temporary standing weapon position to check overlap
            PlayerData tmp = p;
            tmp.weap_visible = 1;
            tmp.weap_x = lookup_weapon_x_pos(tmp);
            tmp.weap_y = lookup_weapon_y_pos(tmp);
            tmp.weap_xscale = tmp.facing_x_scale;
            if (check_held_weapon_overlap_flesh(tmp, op)) {
                p.state = ST_STAND_N_STAB; // 67
            }
        }
    }

    PlayerData& op = env.p[1 - pi];
    const MapRoomDef& rm = nh_room_ex(env.map_id, env.room_idx);

    switch (p.state) {
    case ST_FENCE_STAND: // 29
        p.vspd = 0.0f;
        p.weap_visible = (p.weap_type == WEAP_SWORD) ? 1 : 0;
        if (p.prev_state == ST_RUN_COCKED) p.stance = STANCE_HIGH;
        if (p.prev_state == ST_CRAWL || p.prev_state == ST_SLIDE) p.stance = STANCE_LOW;
        p.turn_around_timer = 0;
        p.turn_around_flag = 0;
        face_opponent(env, pi);
        break;

    case ST_LUNGE: // 48
        p.vspd = 0.0f;
        p.weap_visible = (p.weap_type == WEAP_SWORD) ? 1 : 0;
        face_opponent(env, pi);
        apply_h_friction(p, 1.0f);
        p.hspd += (float)p.facing_x_scale * 1.0f;
        break;

    case ST_SWORD_COCKED: // 32
        p.weap_visible = (p.weap_type == WEAP_SWORD) ? 1 : 0;
        face_opponent(env, pi);
        break;

    case ST_STAND_N_STAB: // 67
        p.hspd = 0.0f;
        p.vspd = 0.0f;
        p.weap_visible = (p.weap_type == WEAP_SWORD) ? 1 : 0;
        face_opponent(env, pi);
        break;

    case ST_RUN: // 52
        p.vspd = 0.0f;
        break;

    case ST_SLIDE: // 58
        p.hspd = nh_clamp(p.hspd, -2.75f, 2.75f);
        break;

    case ST_ROLL: // 59
        p.hspd = (float)p.facing_x_scale * 2.0f;
        p.button_held_counter = 0;
        break;

    case ST_JUMP: // 43
    case ST_JUMP_COCKED: // 44
        p.stance = STANCE_HIGH;
        p.vspd = -5.4f;
        if (fabsf(p.hspd) > 2.3f) p.vspd -= 0.54f;
        break;

    case ST_CROUCH_JUMP: // 11
        p.stance = STANCE_HIGH;
        p.vspd = -3.4f;
        if (fabsf(p.hspd) > 2.3f) p.vspd -= 0.54f;
        break;

    case ST_FALL: // 18
    case ST_FALL_COCKED: // 19
        p.stance = STANCE_HIGH;
        break;

    case ST_DIVE_KICK: // 14
        if (btn_down(p, BTN_LEFT))       p.facing_x_scale = -1;
        else if (btn_down(p, BTN_RIGHT)) p.facing_x_scale =  1;
        p.hspd = (float)p.facing_x_scale * 3.96f;
        p.vspd = 0.75f;
        break;

    case ST_DIVE_KICK_OVER: // 15
        p.vspd = -2.3f;
        p.hspd *= 0.25f;
        break;

    case ST_THROW_STAND: // 72
    case ST_THROW_MIDAIR: // 73
        face_opponent(env, pi);
        break;

    case ST_PUNCH: // 49
    case ST_PUNCH_FOLLOWUP: // 55
    case ST_HI_KICK: // 45
        face_opponent(env, pi);
        p.hspd += (float)p.facing_x_scale * 1.0f;
        break;

    case ST_SWEEP: // 70
        face_opponent(env, pi);
        p.hspd += (float)p.facing_x_scale * 0.25f;
        break;

    case ST_STOMPING: // 69
        p.hspd = 0.0f;
        p.vspd = 0.0f;
        break;

    case ST_STOMPED: // 68
        p.hspd = 0.0f;
        p.vspd = 0.0f;
        op.kills += 1;
        env.ev_killed_opp[1 - pi] = 1;
        break;

    case ST_CRANE_ATTACK: // 8
        p.hspd = (float)p.facing_x_scale * 2.0f;
        p.vspd = -0.75f;
        break;

    case ST_GROUND_POUND: // 35
        p.hspd = nh_clamp(p.hspd * 0.7f, -2.0f, 2.0f);
        p.vspd = 2.0f;
        break;

    case ST_HANG_EDGE: { // 36
        p.hspd = 0.0f;
        p.vspd = 0.0f;
        if (rm.num_ledges > 0) {
            float best_d2 = 1e9f;
            int bi = 0;
            for (int i = 0; i < rm.num_ledges; ++i) {
                float dx = rm.ledges[i].x - p.x;
                float dy = rm.ledges[i].y - p.y;
                if (dx*dx + dy*dy < best_d2) { best_d2 = dx*dx + dy*dy; bi = i; }
            }
            float sgn = nh_clamp((rm.ledges[bi].x - p.x) * 1000.0f, -1.0f, 1.0f);
            if (sgn != 0.0f) p.facing_x_scale = (sgn > 0.0f) ? 1 : -1;
            p.x = rm.ledges[bi].x - (float)p.facing_x_scale * 2.0f;
            p.y = rm.ledges[bi].y + 20.0f;
            set_flesh_sprite(p, p.prev_state == ST_RUN_UP_WALL ? SPR_sManHangOnEdgeFromRunUpWall : SPR_sManHangOnEdgeFromMisJump);
        }
        break;
    }

    case ST_EDGE_JUMP: // 22
        p.stance = STANCE_HIGH;
        p.vspd = -3.8f;
        p.hspd = (float)p.facing_x_scale * 1.0f;
        break;

    case ST_BACKFLIP: // 1
        p.stance = STANCE_HIGH;
        p.vspd = -3.0f;
        p.hspd = (float)p.facing_x_scale * -3.0f;
        break;

    case ST_RUN_UP_WALL: // 53
        p.stance = STANCE_LOW;
        p.hspd = 0.0f;
        break;

    case ST_SLIDE_DOWN_WALL: // 62
        p.hspd = 0.0f;
        p.vspd = 0.0f;
        break;

    case ST_PUSHOFF: // 50
        p.stance = STANCE_HIGH;
        p.vspd = -1.25f;
        p.hspd = (float)p.facing_x_scale * -1.75f;
        break;

    case ST_DISARMED: // 13
        p.hspd = 0.0f;
        p.vspd = 0.0f;
        break;

    case ST_LIE_WIGGLE: // 47
        p.facing_x_scale = (int8_t)(-p.facing_x_scale);
        p.hspd = 0.0f;
        p.vspd = 0.0f;
        set_flesh_sprite(p, SPR_sManLieOnBack);
        break;

    case ST_GET_UP: // 33
        p.recovery_timer = 10;
        break;

    case ST_FALL_OVER_FWD: // 27
    case ST_FALL_OVER_STUN: // 28
        if (p.hspd > 0.0f) p.facing_x_scale = 1;
        else if (p.hspd < 0.0f) p.facing_x_scale = -1;
        break;

    case ST_TRIP_BACKWARDS: // 76
        drop_weapon(env, weap, pi);
        p.hspd *= 1.25f;
        break;

    case ST_TRIP_FORWARD: // 77
        drop_weapon(env, weap, pi);
        if (p.hspd > 0.0f) p.facing_x_scale = 1;
        else if (p.hspd < 0.0f) p.facing_x_scale = -1;
        p.hspd *= 1.25f;
        break;

    case ST_BOUNCE_GROUND: // 3
        p.hspd *= 0.7f;
        p.vspd = -1.5f;
        break;

    case ST_PUNCHED_STAND: // 38
        drop_weapon(env, weap, pi);
        face_opponent(env, pi);
        p.hspd = -(float)p.facing_x_scale * 0.8f;
        break;

    case ST_PUNCHED_AIR: // 41
        drop_weapon(env, weap, pi);
        face_opponent(env, pi);
        p.vspd = -4.0f;
        p.hspd = -(float)p.facing_x_scale * 2.0f;
        break;

    case ST_HIT_SPINNING: // 40
        p.vspd = -2.5f;
        p.hspd = (float)p.facing_x_scale * -1.75f;
        drop_weapon(env, weap, pi);
        break;

    case ST_CATCH_FALLING: // 4
        p.hspd = 0.0f;
        p.vspd = 0.0f;
        face_opponent(env, pi);
        break;

    case ST_CAUGHT_FALLING: // 5
        p.hspd = 0.0f;
        p.vspd = 0.0f;
        op.kills += 1;
        env.ev_killed_opp[1 - pi] = 1;
        face_opponent(env, pi);
        {
            int dw = drop_weapon(env, weap, pi);
            if (dw >= 0) weap.dropped[dw].y += 1.0f;
        }
        if (op.alive) {
            p.x = op.x - (float)p.facing_x_scale * 16.0f;
            p.y = op.y;
        }
        break;

    case ST_STABBED_STAND: // 65
        p.hspd = nh_clamp(p.hspd, -2.0f, 2.0f);
        drop_weapon(env, weap, pi);
        p.stab_counter = 0;
        p.sword_x = op.weap_x;
        p.sword_y = op.weap_y;
        p.sword_x_scale = op.facing_x_scale;
        op.kills += 1;
        env.ev_killed_opp[1 - pi] = 1;
        break;

    case ST_STABBED_CRAWL: // 63
        drop_weapon(env, weap, pi);
        p.stab_counter = 0;
        p.sword_x = op.weap_x;
        p.sword_y = op.weap_y;
        p.sword_x_scale = op.facing_x_scale;
        op.kills += 1;
        env.ev_killed_opp[1 - pi] = 1;
        break;

    case ST_MIDAIR_COLLAPSE: // 64
        p.hspd = 0.0f;
        p.vspd = 0.0f;
        op.kills += 1;
        env.ev_killed_opp[1 - pi] = 1;
        break;

    case ST_COLLAPSE_STAND: { // 66
        static constexpr int16_t CSPR[4] = {
            SPR_sManCollapse, SPR_sManCollapse2, SPR_sManCollapse3, SPR_sManCollapse4
        };
        p.collapse_sprite = CSPR[(env.frame_count + p.player_index) & 3];
        p.hspd = 0.0f;
        p.vspd = 0.0f;
        break;
    }

    case ST_HIT_BY_FLYING: // 39
    case ST_MIDAIR_HIT_FLY: // 37
        face_opponent(env, pi);
        p.hspd = 0.0f;
        p.vspd = 0.0f;
        op.kills += 1;
        env.ev_killed_opp[1 - pi] = 1;
        break;

    case ST_DEAD_FALL: // 26
        p.hspd = 0.0f;
        if (p.vspd < 0.0f) p.vspd = 0.0f;
        break;

    case ST_EVAPORATE: // 24
        p.hspd = 0.0f;
        break;

    case ST_WARP: // 79
        p.vspd = -3.0f;
        p.hspd = (float)p.facing_x_scale * 2.0f;
        break;

    case ST_MASK_RECOVER: // 17
        drop_weapon(env, weap, pi);
        p.recovery_timer = 10;
        break;

    default:
        break;
    }
}

NH_HD inline void process_next_state(SimEnvState& env, EnvWeapons& weap, int pi) {
    if (env.p[pi].next_state != ST_NONE) process_next_state_impl(env, weap, pi);
}

// -----------------------------------------------------------------------------
// Exact stateBehavior(pi) — complete Castle state machine per-tick execution
// -----------------------------------------------------------------------------
NH_HD inline void state_behavior(SimEnvState& env, EnvWeapons& weap, int pi) {
    PlayerData& p  = env.p[pi];
    PlayerData& op = env.p[1 - pi];
    const MapRoomDef& rm = nh_room_ex(env.map_id, env.room_idx);
    bool inc_counter = true;

    switch (p.state) {
    case ST_FENCE_STAND: { // 29
        p.weap_visible = (p.weap_type == WEAP_SWORD) ? 1 : 0;
        if (p.hspd == 0.0f) {
            frame_speed_loop(p, 0.4f, true);
            int16_t sp = (p.stance == STANCE_HIGH) ? SPR_sManSwordStandHi
                       : (p.stance == STANCE_LOW)  ? SPR_sManSwordStandLo
                                                   : SPR_sManSwordStandMed;
            set_flesh_sprite(p, sp);
        } else {
            bool pushed_back = (nh_clamp(p.hspd * (float)p.facing_x_scale, -1.0f, 1.0f) < 0.0f);
            if (pushed_back) {
                frame_speed_loop(p, fabsf(p.hspd) * 0.5f, true);
            } else {
                p.frame = (fabsf(p.hspd) / 3.0f) * (float)nh_sprite(SPR_sManSwordForwardMed).frames;
            }
            int16_t sp;
            if (p.stance == STANCE_HIGH)      sp = pushed_back ? SPR_sManPushedBackHi  : SPR_sManSwordForwardHi;
            else if (p.stance == STANCE_LOW)  sp = pushed_back ? SPR_sManPushedBackLo  : SPR_sManSwordForwardLo;
            else                              sp = pushed_back ? SPR_sManPushedBackMid : SPR_sManSwordForwardMed;
            set_flesh_sprite(p, sp);
        }
        if (!p.on_ground) { grab_ledge_or_fall(env, p); break; }
        p.hspd = p.sword_collision ? nh_clamp(p.hspd, -1.0f, 1.0f) : nh_clamp(p.hspd, -3.0f, 3.0f);
        update_turn_around_timer(p);
        if (btn_combo_throw(p)) { set_next_state(p, ST_THROW_STAND); break; }

        if (btn_down(p, BTN_UP)) {
            p.button_held_counter++;
            if (p.button_held_counter > 9) set_next_state(p, ST_RUN_COCKED);
        } else if (btn_down(p, BTN_DOWN)) {
            p.button_held_counter++;
            if (p.button_held_counter > 9 && land_sliding_or_crawling(p)) break;
        } else {
            p.button_held_counter = 0;
        }

        if (btn_pressed(p, BTN_UP)) {
            if (p.stance == STANCE_HIGH) { set_next_state(p, ST_SWORD_COCKED); break; }
            else { shift_weapon_stance(p, BTN_UP); break; }
        } else if (btn_pressed(p, BTN_DOWN)) {
            p.button_held_counter++;
            if (p.button_held_counter > 9 || p.stance == STANCE_LOW) { set_next_state(p, ST_CRAWL); break; }
            else { shift_weapon_stance(p, BTN_DOWN); }
        }

        float prev_hspd = p.hspd;
        step_lr_accel_fric(p, 2.0f, 0.1f);
        if (prev_hspd == 0.0f && p.hspd != 0.0f) p.frame = 0.0f;

        if (btn_down(p, BTN_LEFT))       { p.turn_around_flag = 1; p.run_button_held_counter++; }
        else if (btn_down(p, BTN_RIGHT)) { p.turn_around_flag = 1; p.run_button_held_counter++; }
        else                             { p.run_button_held_counter = 0; }
        if (p.run_button_held_counter > 10) { set_next_state(p, ST_RUN); break; }

        if (btn_pressed(p, BTN_JUMP)) set_next_state(p, ST_JUMP);
        if (btn_pressed(p, BTN_ATTACK)) {
            if (!try_to_stomp(env, pi)) { set_next_state(p, lunge_or_sword_butt(env, pi)); break; }
        }
        break;
    }

    case ST_LUNGE: { // 48
        p.weap_visible = (p.weap_type == WEAP_SWORD) ? 1 : 0;
        int16_t sp = (p.stance == STANCE_HIGH) ? SPR_sManSwordAttackHi
                   : (p.stance == STANCE_LOW)  ? SPR_sManSwordAttackLo
                                               : SPR_sManSwordAttackMed;
        set_flesh_sprite(p, sp);
        try_to_stomp(env, pi);
        if (!p.on_ground) grab_ledge_or_fall(env, p);
        if (btn_combo_throw(p)) { set_next_state(p, ST_THROW_STAND); break; }
        float mult = p.sword_collision ? 0.25f : 1.0f;
        if (frame_speed_loop(p, mult * 0.7f, false)) {
            set_next_state(p, p.weap_type == WEAP_UNARMED ? ST_UNARMED_STAND : ST_FENCE_STAND);
            break;
        }
        break;
    }

    case ST_SWORD_COCKED: { // 32
        p.weap_visible = (p.weap_type == WEAP_SWORD) ? 1 : 0;
        frame_speed_loop(p, 0.4f, true);
        if (fabsf(p.hspd) > 0.0f) set_flesh_sprite(p, SPR_sManWeaponCockedForward);
        else { p.frame = 0.0f; set_flesh_sprite(p, SPR_sManStandBlockDive); }
        if (!p.on_ground) { grab_ledge_or_fall(env, p); break; }
        p.hspd = nh_clamp(p.hspd, -2.0f, 2.0f);
        update_turn_around_timer(p);
        if (!btn_down(p, BTN_UP)) { set_next_state(p, ST_FENCE_STAND); break; }
        step_lr_accel_fric(p, 2.0f, 0.1f);
        if (btn_down(p, BTN_LEFT) || btn_down(p, BTN_RIGHT)) {
            p.turn_around_flag = 1;
            p.run_button_held_counter++;
        } else {
            p.run_button_held_counter = 0;
        }
        if (p.run_button_held_counter > 10) { set_next_state(p, ST_RUN_COCKED); break; }
        if (btn_pressed(p, BTN_JUMP)) set_next_state(p, ST_JUMP_COCKED);
        if (btn_pressed(p, BTN_ATTACK)) { set_next_state(p, ST_THROW_STAND); break; }
        break;
    }

    case ST_STAND_N_STAB: // 67
        p.weap_visible = (p.weap_type == WEAP_SWORD) ? 1 : 0;
        set_flesh_sprite(p, SPR_sManStandNStab);
        if (op.alive) tween_min_dist_pct(env, pi, 1 - pi, 7.0f, 1.0f);
        if (frame_speed_loop(p, 0.6f, false)) {
            p.stance = STANCE_LOW;
            set_next_state(p, ST_FENCE_STAND);
            break;
        }
        break;

    case ST_RUN: { // 52
        float ah = fabsf(p.hspd);
        float skid_frame = (ah / 2.5f) * (float)nh_sprite(SPR_sManSkid).frames;
        int16_t sp = (ah > 2.25f) ? SPR_sManRun
                   : (ah > 1.25f) ? SPR_sManRunHunched
                   : (ah > 0.1f)  ? SPR_sManStartRunning
                                  : SPR_sManStandResting;
        set_flesh_sprite(p, sp);
        if (sp != SPR_sManStandResting) frame_speed_loop(p, ah * 0.3f, true);
        else p.frame = (ah / 2.5f) * (float)nh_sprite(SPR_sManStandResting).frames;

        if ((p.hspd > 0.0f && btn_down(p, BTN_LEFT)) || (p.hspd < 0.0f && btn_down(p, BTN_RIGHT))) {
            p.frame = skid_frame;
            set_flesh_sprite(p, SPR_sManSkid);
        }
        if (p.weap_type != WEAP_UNARMED && btn_combo_throw(p)) { set_next_state(p, ST_THROW_STAND); break; }
        if (!p.on_ground) { grab_ledge_or_fall(env, p); break; }
        move_lr_accel_fric(p, 0.2f, 0.2f);
        if (land_sliding_or_crawling(p)) break;
        if (btn_pressed(p, BTN_JUMP)) { set_next_state(p, ST_JUMP); break; }
        if (!btn_down(p, BTN_LEFT) && !btn_down(p, BTN_RIGHT)) {
            apply_h_friction(p, 0.2f);
            if (fabsf(p.hspd) < 4.0f) {
                set_next_state(p, p.weap_type == WEAP_UNARMED ? ST_UNARMED_STAND : ST_FENCE_STAND);
                break;
            }
        }
        if (btn_down(p, BTN_UP) && p.weap_type != WEAP_UNARMED) { set_next_state(p, ST_RUN_COCKED); break; }
        if (btn_pressed(p, BTN_ATTACK)) {
            if (!try_to_stomp(env, pi)) {
                set_next_state(p, p.weap_type == WEAP_UNARMED ? ST_PUNCH : lunge_or_sword_butt(env, pi));
            }
            break;
        }
        break;
    }

    case ST_RUN_COCKED: { // 54
        float ah = fabsf(p.hspd);
        frame_speed_loop(p, ah * 0.25f, true);
        float skid_frame = (ah / 2.25f) * (float)nh_sprite(SPR_sManSkid).frames;
        set_flesh_sprite(p, SPR_sManRunCocked);
        if ((p.hspd > 0.0f && btn_down(p, BTN_LEFT)) || (p.hspd < 0.0f && btn_down(p, BTN_RIGHT))) {
            p.frame = skid_frame;
            set_flesh_sprite(p, SPR_sManSkid);
        }
        if (!p.on_ground) { grab_ledge_or_fall(env, p); break; }
        move_lr_accel_fric(p, 0.2f, 0.2f);
        if (!btn_down(p, BTN_LEFT) && !btn_down(p, BTN_RIGHT)) apply_h_friction(p, 0.1f);
        if (!btn_down(p, BTN_UP)) { set_next_state(p, ST_RUN); break; }
        if (btn_pressed(p, BTN_ATTACK)) { if (!try_to_stomp(env, pi)) { set_next_state(p, ST_THROW_STAND); break; } }
        if (btn_pressed(p, BTN_JUMP)) { set_next_state(p, ST_JUMP_COCKED); break; }
        if (!btn_down(p, BTN_LEFT) && !btn_down(p, BTN_RIGHT)) {
            apply_h_friction(p, 0.2f);
            if (fabsf(p.hspd) < 4.0f) { set_next_state(p, ST_SWORD_COCKED); break; }
        }
        break;
    }

    case ST_CRAWL: // 9
        set_flesh_sprite(p, SPR_sManCrawl);
        frame_speed_loop(p, fabsf(p.hspd) * 0.36f, true);
        if (!p.on_ground) { grab_ledge_or_fall(env, p); break; }
        if (!btn_down(p, BTN_DOWN)) {
            set_next_state(p, p.weap_type == WEAP_UNARMED ? ST_UNARMED_STAND : ST_FENCE_STAND);
            break;
        }
        move_lr_accel_fric(p, 0.25f, 0.1f);
        if (fabsf(p.hspd) < 0.2f) p.button_held_counter++;
        else p.button_held_counter = 0;
        if (btn_pressed(p, BTN_LEFT))  p.facing_x_scale = -1;
        if (btn_pressed(p, BTN_RIGHT)) p.facing_x_scale =  1;
        if (!btn_down(p, BTN_LEFT) && !btn_down(p, BTN_RIGHT)) {
            apply_h_friction(p, 0.1f);
            face_opponent(env, pi);
        }
        if (btn_pressed(p, BTN_JUMP)) { set_next_state(p, ST_CROUCH_JUMP); break; }
        if (btn_pressed(p, BTN_ATTACK)) {
            if (!try_to_stomp(env, pi)) set_next_state(p, ST_SWEEP);
            break;
        }
        if (p.weap_type == WEAP_UNARMED && btn_down(p, BTN_DOWN)) try_to_pickup(env, weap, pi);
        break;

    case ST_SLIDE_INTRO: // 61
        set_flesh_sprite(p, SPR_sManSlideIntro);
        if (!p.on_ground) { grab_ledge_or_fall(env, p); break; }
        if (frame_speed_loop(p, 0.6f, false)) set_next_state(p, ST_SLIDE);
        if (!btn_down(p, BTN_DOWN)) set_next_state(p, ST_ROLL); // release DOWN -> Roll!
        if (p.weap_type == WEAP_UNARMED) try_to_pickup(env, weap, pi);
        if (btn_pressed(p, BTN_ATTACK)) {
            if (!try_to_stomp(env, pi)) { set_next_state(p, ST_SWEEP); break; }
        }
        break;

    case ST_SLIDE: // 58
        set_flesh_sprite(p, SPR_sManSlide);
        frame_speed_loop(p, fabsf(p.hspd) * 0.3f, true);
        if (!p.on_ground) { grab_ledge_or_fall(env, p); break; }
        if (!btn_down(p, BTN_DOWN)) {
            set_next_state(p, p.weap_type == WEAP_UNARMED ? ST_UNARMED_STAND : ST_FENCE_STAND);
            break;
        }
        if ((p.hspd > 0.0f && btn_down(p, BTN_LEFT)) ||
            (p.hspd < 0.0f && btn_down(p, BTN_RIGHT)) ||
            fabsf(p.hspd) < 0.55f) {
            set_next_state(p, ST_CRAWL);
            break;
        }
        if (!btn_down(p, BTN_LEFT) && !btn_down(p, BTN_RIGHT)) apply_h_friction(p, 0.03f);
        if (btn_pressed(p, BTN_JUMP))   { set_next_state(p, ST_CROUCH_JUMP); break; }
        if (btn_pressed(p, BTN_ATTACK)) { set_next_state(p, ST_SWEEP); break; }
        if (p.weap_type == WEAP_UNARMED && btn_down(p, BTN_DOWN)) try_to_pickup(env, weap, pi);
        break;

    case ST_ROLL: // 59
        // Exact stateBehavior STATES=[59] (0x14092832a: lea r8d, [r15+0x3] -> facing * 3.0f; verified 339/339 live frames!)
        p.hspd = (float)p.facing_x_scale * 3.0f;
        set_flesh_sprite(p, SPR_sManSlideCancel);
        if (!p.on_ground) { grab_ledge_or_fall(env, p); break; }
        if (btn_pressed(p, BTN_FORWARD) || btn_pressed(p, BTN_DOWN)) p.button_held_counter = 1;
        if (frame_speed_loop(p, 0.6f, false)) {
            p.hspd *= 0.5f;
            if (p.button_held_counter && !btn_down(p, BTN_DOWN)) {
                p.button_held_counter = 0;
                p.frame = 0.0f;
                break;
            } else {
                set_next_state(p, ST_RUN);
                break;
            }
        }
        if (btn_pressed(p, BTN_JUMP)) set_next_state(p, ST_JUMP);
        if (p.weap_type == WEAP_UNARMED) try_to_pickup(env, weap, pi);
        if (btn_down(p, BTN_BACKWARD)) { set_next_state(p, ST_RUN); break; }
        if (btn_pressed(p, BTN_ATTACK)) {
            set_next_state(p, p.weap_type == WEAP_UNARMED ? ST_PUNCH : lunge_or_sword_butt(env, pi));
            break;
        }
        break;

    case ST_ROLL_LAND_STICK: // 51
        set_flesh_sprite(p, SPR_sManRollLandStick);
        if (frame_speed_loop(p, 0.6f, false)) { set_next_state(p, ST_RUN); break; }
        if (btn_down(p, BTN_DOWN)) { set_next_state(p, ST_SLIDE_INTRO); break; }
        if (!p.on_ground) { grab_ledge_or_fall(env, p); break; }
        break;

    case ST_JUMP: { // 43
        float ah = fabsf(p.hspd);
        if (ah < 1.0f) {
            set_flesh_sprite(p, SPR_sManJumpUp);
            frame_speed_loop(p, 1.0f, false);
        } else if (ah > 2.0f) {
            if (fabsf(p.vspd) < 4.0f) {
                set_flesh_sprite(p, SPR_sManJumpRoll);
                frame_speed_loop(p, 0.8f, true);
            } else {
                set_flesh_sprite(p, SPR_sManJumpForward);
                frame_speed_loop(p, 0.6f, false);
            }
        } else {
            set_flesh_sprite(p, SPR_sManJump);
        }
        if (p.weap_type != WEAP_UNARMED && btn_combo_throw(p)) { set_next_state(p, ST_THROW_MIDAIR); break; }
        if (!btn_down(p, BTN_JUMP)) p.vspd *= 0.96f;
        if (p.vspd > 0.0f || (p.on_ground && p.vspd >= 0.0f)) { set_next_state(p, ST_FALL); break; }
        if (p.weap_type != WEAP_UNARMED && btn_down(p, BTN_UP)) { set_next_state(p, ST_FALL_COCKED); break; }
        if (btn_pressed(p, BTN_ATTACK)) { set_next_state(p, ST_DIVE_KICK); break; }
        move_lr_accel_fric(p, 0.25f, 0.1f);
        break;
    }

    case ST_FALL: // 18
        set_flesh_sprite(p, SPR_sManFall);
        if (past_lowest_platform(env, p)) { set_next_state(p, ST_FALL_OVER_FWD); break; }
        if (p.weap_type != WEAP_UNARMED && btn_combo_throw(p)) { set_next_state(p, ST_THROW_MIDAIR); break; }
        frame_speed_loop(p, 0.4f, true);
        if (p.on_ground) {
            if (land_sliding_or_crawling(p)) break;
            set_next_state(p, ST_DIVE_KICK_SKID);
            break;
        }
        if (p.weap_type != WEAP_UNARMED && btn_down(p, BTN_UP)) { set_next_state(p, ST_FALL_COCKED); break; }
        if (btn_pressed(p, BTN_ATTACK)) { set_next_state(p, ST_DIVE_KICK); break; }
        move_lr_accel_fric(p, 0.25f, 0.1f);
        break;

    case ST_CROUCH_JUMP: // 11
        set_flesh_sprite(p, SPR_sManCrouchJump);
        frame_speed_loop(p, 0.4f, true);
        if (btn_down(p, BTN_UP) && p.weap_type == WEAP_SWORD) { set_next_state(p, ST_FALL_COCKED); break; }
        if (p.vspd > 0.0f || (p.on_ground && p.vspd >= 0.0f)) { set_next_state(p, ST_CROUCH_FALL); break; }
        move_lr_accel_fric(p, 0.25f, 0.1f);
        break;

    case ST_CROUCH_FALL: // 10
        set_flesh_sprite(p, SPR_sManCrouchFall);
        if (past_lowest_platform(env, p)) { set_next_state(p, ST_FALL_OVER_FWD); break; }
        if (btn_down(p, BTN_UP) && p.weap_type == WEAP_SWORD) { set_next_state(p, ST_FALL_COCKED); break; }
        frame_speed_loop(p, 0.4f, true);
        if (p.on_ground) {
            if (land_sliding_or_crawling(p)) break;
            set_next_state(p, ST_CRAWL);
            break;
        }
        move_lr_accel_fric(p, 0.25f, 0.1f);
        break;

    case ST_DIVE_KICK: // 14
        p.button_held_counter++;
        set_flesh_sprite(p, SPR_sManDiveKick);
        if (p.weap_type != WEAP_UNARMED && btn_combo_throw(p)) { set_next_state(p, ST_THROW_MIDAIR); break; }
        frame_speed_loop(p, 0.4f, false);
        if (p.on_ground) { set_next_state(p, btn_down(p, BTN_DOWN) ? ST_SLIDE_INTRO : ST_DIVE_KICK_SKID); break; }
        if (fabsf(p.hspd) == 0.0f) { set_next_state(p, ST_SLIDE_DOWN_WALL); break; }
        break;

    case ST_DIVE_KICK_OVER: // 15
        set_flesh_sprite(p, SPR_sManDiveKickOver);
        if (p.on_ground) { set_next_state(p, ST_RUN); break; }
        if (frame_speed_loop(p, 0.6f, false)) { set_next_state(p, ST_FALL); break; }
        break;

    case ST_DIVE_KICK_SKID: // 16
        set_flesh_sprite(p, SPR_sManDiveKickSkid);
        if (btn_pressed(p, BTN_ATTACK) && try_to_stomp(env, pi)) break;
        if (frame_speed_loop(p, 0.6f, false)) { set_next_state(p, ST_RUN); break; }
        if (btn_down(p, BTN_DOWN)) { set_next_state(p, ST_SLIDE_INTRO); break; }
        if (btn_pressed(p, BTN_JUMP)) { set_next_state(p, ST_JUMP); break; }
        if (btn_pressed(p, BTN_ATTACK)) {
            set_next_state(p, p.weap_type == WEAP_UNARMED ? ST_PUNCH : lunge_or_sword_butt(env, pi));
        }
        if (!p.on_ground) { grab_ledge_or_fall(env, p); break; }
        break;

    case ST_THROW_STAND: // 72
        set_flesh_sprite(p, SPR_sManThrowStanding);
        if (!p.on_ground) { grab_ledge_or_fall(env, p); break; }
        if (frame_speed_loop(p, 0.7f, false)) { set_next_state(p, ST_RUN); break; }
        if (p.frame > 3.0f && p.weap_type != WEAP_UNARMED) throw_sword(env, weap, pi);
        break;

    case ST_THROW_MIDAIR: // 73
        set_flesh_sprite(p, SPR_sManThrowMidAir);
        if (p.on_ground) { set_next_state(p, ST_GET_UP); break; }
        if (frame_speed_loop(p, 0.7f, false)) { set_next_state(p, ST_FALL_OVER_FWD); break; }
        if (p.frame > 3.0f && p.weap_type != WEAP_UNARMED) throw_sword(env, weap, pi);
        move_lr_accel_fric(p, 0.25f, 0.1f);
        break;

    case ST_JUMP_COCKED: // 44
        set_flesh_sprite(p, SPR_sManThrowMidAir);
        p.frame = 0.0f;
        if (p.vspd > 0.0f || (p.on_ground && p.vspd >= 0.0f)) { set_next_state(p, ST_FALL_COCKED); break; }
        if (!btn_down(p, BTN_UP)) { set_next_state(p, ST_FALL); break; }
        if (btn_pressed(p, BTN_ATTACK)) { set_next_state(p, ST_THROW_MIDAIR); break; }
        move_lr_accel_fric(p, 0.25f, 0.1f);
        face_opponent(env, pi);
        break;

    case ST_FALL_COCKED: // 19
        set_flesh_sprite(p, SPR_sManThrowMidAir);
        p.frame = 0.0f;
        if (p.on_ground) { set_next_state(p, ST_RUN_COCKED); break; }
        if (!btn_down(p, BTN_UP)) { set_next_state(p, ST_FALL); break; }
        if (btn_pressed(p, BTN_ATTACK)) { set_next_state(p, ST_THROW_MIDAIR); break; }
        move_lr_accel_fric(p, 0.25f, 0.1f);
        face_opponent(env, pi);
        break;

    case ST_UNARMED_STAND: // 78
        if (!p.on_ground) { grab_ledge_or_fall(env, p); break; }
        frame_speed_loop(p, 0.4f, true);
        set_flesh_sprite(p, p.hspd != 0.0f ? SPR_sManNoWeaponForward : SPR_sManNoWeaponStand);
        update_turn_around_timer(p);
        if (btn_down(p, BTN_DOWN)) { set_next_state(p, ST_CRAWL); break; }
        step_lr_accel_fric(p, 4.0f, 0.035f);
        if (btn_down(p, BTN_LEFT) || btn_down(p, BTN_RIGHT)) {
            p.turn_around_flag = 1;
            p.run_button_held_counter++;
        } else {
            p.run_button_held_counter = 0;
        }
        if (p.run_button_held_counter > 7) { set_next_state(p, ST_RUN); break; }
        if (btn_pressed(p, BTN_JUMP)) { set_next_state(p, ST_JUMP); break; }
        if (btn_pressed(p, BTN_ATTACK)) {
            if (!try_to_stomp(env, pi)) { set_next_state(p, ST_PUNCH); break; }
        }
        break;

    case ST_PUNCH: // 49
        try_to_punch_tween(env, pi);
        set_flesh_sprite(p, SPR_sManNoWeaponAttackPunch);
        if (!p.on_ground) { grab_ledge_or_fall(env, p); break; }
        if (frame_speed_loop(p, 1.0f, false)) {
            set_next_state(p, p.weap_type == WEAP_UNARMED ? ST_UNARMED_STAND : ST_FENCE_STAND);
            break;
        }
        if (p.frame > 4.0f && p.weap_type == WEAP_UNARMED) {
            try_to_stomp(env, pi);
            if (btn_pressed(p, BTN_ATTACK)) { set_next_state(p, ST_PUNCH_FOLLOWUP); break; }
        }
        break;

    case ST_PUNCH_FOLLOWUP: // 55
        try_to_punch_tween(env, pi);
        set_flesh_sprite(p, SPR_sManNoWeaponAttackPunchFollowup);
        if (!p.on_ground) { grab_ledge_or_fall(env, p); break; }
        if (frame_speed_loop(p, 1.0f, false)) { set_next_state(p, ST_UNARMED_STAND); break; }
        break;

    case ST_HI_KICK: // 45
        set_flesh_sprite(p, SPR_sManHiKick);
        if (!p.on_ground) { grab_ledge_or_fall(env, p); break; }
        if (frame_speed_loop(p, 1.0f, false)) { set_next_state(p, ST_UNARMED_STAND); break; }
        apply_h_friction(p, 0.1f);
        break;

    case ST_SWEEP: // 70
        set_flesh_sprite(p, SPR_sManSweepTheLeg);
        if ((int)gm_round(p.frame) == 5 && op.alive && op.state == ST_HANG_EDGE &&
            fabsf(p.x - op.x) < 18.0f && fabsf(p.y - op.y) < 32.0f && op.y > p.y) {
            set_next_state(op, ST_FALL); // ledge kick!
        }
        if (!p.on_ground) { grab_ledge_or_fall(env, p); break; }
        if (frame_speed_loop(p, 0.7f, false)) { set_next_state(p, ST_CRAWL); break; }
        break;

    case ST_STOMPING: // 69
        set_flesh_sprite(p, SPR_sManStomping);
        if (op.alive && fabsf(p.y - op.y) < 32.0f) {
            tween_dist_pct(env, pi, 1 - pi, 0.0f, 0.2f);
            if (!p_is_collapsing(op) && !p_is_stabbed(op)) set_next_state(op, ST_STOMPED);
            p.facing_x_scale = (int8_t)(-op.facing_x_scale);
        }
        if (frame_speed_loop(p, 0.3f, false)) { set_next_state(p, ST_CRAWL); break; }
        break;

    case ST_STOMPED: // 68
        set_flesh_sprite(p, SPR_sManStomped);
        if (frame_speed_loop(p, 0.6f, false)) {
            p.facing_x_scale = (int8_t)(-p.facing_x_scale);
            set_next_state(p, ST_EVAPORATE);
            break;
        }
        break;

    case ST_CRANE_IDLE: // 7
        p.frame = 0.0f;
        set_flesh_sprite(p, SPR_sManNoWeaponCraneKick);
        if (!p.on_ground) { set_next_state(p, ST_FALL_OVER_FWD); break; }
        if (!btn_down(p, BTN_UP)) { set_next_state(p, ST_UNARMED_STAND); break; }
        if (btn_pressed(p, BTN_ATTACK)) { set_next_state(p, ST_CRANE_ATTACK); break; }
        if (btn_down(p, BTN_JUMP)) { set_next_state(p, ST_JUMP); break; }
        break;

    case ST_CRANE_ATTACK: // 8
        set_flesh_sprite(p, SPR_sManNoWeaponCraneKick);
        if (frame_speed_loop(p, 1.0f, false)) {
            set_next_state(p, p.on_ground ? ST_UNARMED_STAND : ST_FALL_OVER_FWD);
            break;
        }
        break;

    case ST_GROUND_POUND: // 35
        set_flesh_sprite(p, SPR_sManGroundPound);
        if (p.on_ground) set_next_state(p, ST_BOUNCE_GROUND);
        apply_gravity(p, 0.33f);
        break;

    case ST_HANG_EDGE: // 36
        if (frame_speed_loop(p, 0.6f, false)) { p.frame = 0.0f; set_flesh_sprite(p, SPR_sManHangOnEdgeIdle); }
        if (btn_down(p, BTN_BACKWARD)) {
            if (p.flesh_sprite == SPR_sManHangOnEdgeIdle || p.flesh_sprite == SPR_sManHangOnEdgeLookUp)
                set_flesh_sprite(p, SPR_sManHangOnEdgePreBackflip);
        } else if (btn_down(p, BTN_UP)) {
            if (p.flesh_sprite == SPR_sManHangOnEdgeIdle || p.flesh_sprite == SPR_sManHangOnEdgePreBackflip)
                set_flesh_sprite(p, SPR_sManHangOnEdgeLookUp);
        }
        if (btn_pressed(p, BTN_DOWN)) { set_next_state(p, ST_SLIDE_DOWN_WALL); break; }
        if (btn_pressed(p, BTN_JUMP)) { set_next_state(p, btn_down(p, BTN_BACKWARD) ? ST_BACKFLIP : ST_EDGE_JUMP); break; }
        break;

    case ST_EDGE_JUMP: // 22
        set_flesh_sprite(p, SPR_sManEdgeJump);
        frame_speed_loop(p, 0.4f, true);
        if (btn_down(p, BTN_UP) && p.weap_type == WEAP_SWORD) { set_next_state(p, ST_FALL_COCKED); break; }
        if (p.vspd > 0.0f || (p.on_ground && p.vspd >= 0.0f)) { set_next_state(p, ST_CROUCH_FALL); break; }
        move_lr_accel_fric(p, 0.25f, 0.1f);
        break;

    case ST_BACKFLIP: // 1
        apply_gravity(p, 0.33f);
        set_flesh_sprite(p, SPR_sManBackflip);
        if (frame_speed_loop(p, 0.6f, false)) { set_next_state(p, ST_FALL); break; }
        break;

    case ST_RUN_UP_WALL: // 53
        set_flesh_sprite(p, SPR_sManRunUpWall);
        if (try_to_grab_ledge(env, p)) break;
        if (!position_meeting_block(env, p.x + (float)p.facing_x_scale * 4.0f, p.y - 10.0f)) {
            if (!try_to_grab_ledge(env, p)) {
                set_next_state(p, ST_CROUCH_FALL);
                break;
            } else {
                p.hspd = (float)p.facing_x_scale * 0.75f;
                p.vspd = 0.0f;
                break;
            }
        }
        p.vspd = -2.0f;
        if (btn_down(p, BTN_DOWN)) { set_next_state(p, ST_SLIDE_DOWN_WALL); break; }
        if (btn_pressed(p, BTN_JUMP)) { set_next_state(p, ST_BACKFLIP); break; }
        if (!btn_down(p, BTN_FORWARD)) {
            p.vspd *= 0.5f;
            p.hspd = (float)p.facing_x_scale * -2.0f;
            set_next_state(p, ST_FALL);
            break;
        }
        if (frame_speed_loop(p, 0.6f, false)) {
            p.vspd *= 0.5f;
            set_next_state(p, ST_SLIDE_DOWN_WALL);
            break;
        }
        break;

    case ST_SLIDE_DOWN_WALL: // 62
        set_flesh_sprite(p, SPR_sManSlideDownWall);
        apply_gravity(p, 0.02475f);
        if (p.vspd > 2.0f) p.vspd = 2.0f;
        if (p.on_ground) { set_next_state(p, ST_RUN); break; }
        if (!position_meeting_block(env, p.x + (float)p.facing_x_scale * 4.0f, p.y) || !btn_down(p, BTN_FORWARD)) {
            p.hspd = (float)p.facing_x_scale * -1.0f;
            set_next_state(p, ST_FALL);
            break;
        }
        if (btn_pressed(p, BTN_JUMP)) { set_next_state(p, ST_BACKFLIP); break; }
        break;

    case ST_PUSHOFF: // 50
        set_flesh_sprite(p, SPR_sManPushoff);
        if (frame_speed_loop(p, 0.6f, false)) { set_next_state(p, ST_FALL_OVER_FWD); break; }
        break;

    case ST_DISARMED: // 13
        set_flesh_sprite(p, SPR_sManDisarmedUpAndBackward);
        p.hspd = -(float)p.facing_x_scale * 1.0f;
        if (!p.on_ground) { grab_ledge_or_fall(env, p); break; }
        if (frame_speed_loop(p, 0.6f, false)) {
            set_next_state(p, p.weap_type == WEAP_UNARMED ? ST_UNARMED_STAND : ST_FENCE_STAND);
            break;
        }
        break;

    case ST_LIE_WIGGLE: // 47
        apply_gravity(p, 0.33f);
        if (p.weap_type == WEAP_UNARMED && btn_down(p, BTN_DOWN)) try_to_pickup(env, weap, pi);
        if (frame_speed_loop(p, 0.6f, true)) set_flesh_sprite(p, SPR_sManLieWiggle);
        if (p.flesh_sprite == SPR_sManLieWiggle) {
            if (btn_pressed(p, BTN_FORWARD)) { set_next_state(p, ST_ROLL); break; }
            else if (btn_pressed(p, BTN_BACKWARD)) { p.facing_x_scale = (int8_t)(-p.facing_x_scale); set_next_state(p, ST_ROLL); break; }
            else if (btn_pressed(p, BTN_JUMP) || btn_down(p, BTN_UP)) { set_next_state(p, ST_BATMAN); break; }
            else if (btn_pressed(p, BTN_DOWN)) { set_next_state(p, ST_CRAWL); break; }
        }
        break;

    case ST_BATMAN: // 2
        set_flesh_sprite(p, SPR_sManBatman);
        if (frame_speed_loop(p, 0.6f, false)) { set_next_state(p, ST_DIVE_KICK_SKID); break; }
        break;

    case ST_GET_UP: // 33
        set_flesh_sprite(p, SPR_sManGetUp);
        if (frame_speed_loop(p, 0.7f, false)) { set_next_state(p, ST_CRAWL); break; }
        if (!p.on_ground) { grab_ledge_or_fall(env, p); break; }
        p.hspd = 0.0f;
        break;

    case ST_FALL_OVER_FWD: // 27
        set_flesh_sprite(p, SPR_sManFallOverForward);
        try_to_grab_ledge(env, p);
        if (p.on_ground) { set_next_state(p, btn_down(p, BTN_DOWN) ? ST_SLIDE : ST_GET_UP); break; }
        frame_speed_loop(p, 0.7f, false);
        break;

    case ST_FALL_OVER_STUN: // 28
        set_flesh_sprite(p, SPR_sManFallOverForward);
        if (p.on_ground) { set_next_state(p, ST_LIE_WIGGLE); break; }
        frame_speed_loop(p, 0.7f, false);
        break;

    case ST_TRIP_BACKWARDS: // 76
        set_flesh_sprite(p, SPR_sManTripBackwards);
        if (frame_speed_loop(p, 0.7f, false)) {
            if (p.on_ground) set_next_state(p, ST_LIE_WIGGLE);
            else grab_ledge_or_fall(env, p);
            break;
        }
        if (!p.on_ground) { grab_ledge_or_fall(env, p); break; }
        break;

    case ST_TRIP_FORWARD: // 77
        set_flesh_sprite(p, SPR_sManFallOverForward);
        if (frame_speed_loop(p, 0.7f, false)) { set_next_state(p, ST_GET_UP); break; }
        if (!p.on_ground) { grab_ledge_or_fall(env, p); break; }
        break;

    case ST_BOUNCE_GROUND: // 3
        set_flesh_sprite(p, SPR_sManBounceOffGround);
        if (p.vspd >= 0.0f) { set_next_state(p, ST_FALL_OVER_STUN); break; }
        apply_gravity(p, 0.33f);
        break;

    case ST_PUNCHED_STAND: // 38
        set_flesh_sprite(p, SPR_sManNoWeaponStandPunchedHi);
        if (!p.on_ground) { grab_ledge_or_fall(env, p); break; }
        if (frame_speed_loop(p, 0.4f, false)) { set_next_state(p, ST_UNARMED_STAND); break; }
        break;

    case ST_PUNCHED_AIR: // 41
        set_flesh_sprite(p, SPR_sManPunchedIntoAir);
        frame_speed_loop(p, 0.4f, true);
        if (p.vspd > 0.0f || (p.on_ground && p.vspd >= 0.0f)) {
            p.facing_x_scale = (int8_t)(-p.facing_x_scale);
            set_next_state(p, ST_FALL_OVER_STUN);
            break;
        } else {
            p.frame += 0.7f;
        }
        break;

    case ST_HIT_SPINNING: // 40
        set_flesh_sprite(p, SPR_sManHitSpinning);
        apply_gravity(p, 0.33f);
        if (frame_speed_loop(p, 0.6f, false) && p.on_ground) { set_next_state(p, ST_LIE_WIGGLE); break; }
        break;

    case ST_CATCH_FALLING: // 4
        set_flesh_sprite(p, SPR_sManCatchFalling);
        if (frame_speed_loop(p, 0.3f, false)) { set_next_state(p, ST_FENCE_STAND); break; }
        break;

    case ST_CAUGHT_FALLING: // 5
        set_flesh_sprite(p, SPR_sManCaughtFalling);
        if (frame_speed_loop(p, 0.3f, false)) {
            set_next_state(p, ST_DEAD_FALL);
            p.facing_x_scale = (int8_t)(-p.facing_x_scale);
            break;
        }
        break;

    case ST_STABBED_STAND: { // 65
        int16_t sp = (p.stance == STANCE_LOW) ? SPR_sManHitLo
                   : (p.stance == STANCE_HIGH) ? SPR_sManHitHi
                                               : SPR_sManHitMed;
        set_flesh_sprite(p, sp);
        if (!p.on_ground) { set_next_state(p, ST_DEAD_FALL); break; }
        if (op.alive && op.sword_collision) p.stab_counter = 0;
        else {
            p.stab_counter++;
            if (p.stab_counter > 6) { set_next_state(p, ST_COLLAPSE_STAND); break; }
        }
        if (p.state_counter > 600) { set_next_state(p, ST_COLLAPSE_STAND); break; }
        if (!op.alive || p_is_collapsing(op) || p_is_stabbed(op)) { set_next_state(p, ST_COLLAPSE_STAND); break; }
        get_pushed_by_sword(env, pi);
        break;
    }

    case ST_STABBED_CRAWL: // 63
        set_flesh_sprite(p, SPR_sManHitCrawl);
        if (!p.on_ground) { set_next_state(p, ST_DEAD_FALL); break; }
        if (op.alive && op.sword_collision) p.stab_counter = 0;
        else {
            p.stab_counter++;
            if (p.stab_counter > 6) { set_next_state(p, ST_COLLAPSE_CRAWL); break; }
        }
        if (!op.alive) { inc_counter = false; break; }
        get_pushed_by_sword(env, pi);
        break;

    case ST_MIDAIR_COLLAPSE: // 64
        set_flesh_sprite(p, SPR_sManMidAirCollapse);
        if (p.on_ground) { set_next_state(p, ST_STABBED_STAND); break; }
        if (op.alive && op.sword_collision) p.stab_counter = 0;
        else {
            p.stab_counter++;
            if (p.stab_counter > 6) { set_next_state(p, p.on_ground ? ST_COLLAPSE_STAND : ST_DEAD_FALL); break; }
        }
        if (frame_speed_loop(p, 0.6f, false)) { set_next_state(p, p.on_ground ? ST_COLLAPSE_STAND : ST_DEAD_FALL); break; }
        break;

    case ST_COLLAPSE_STAND: // 66
        set_flesh_sprite(p, p.collapse_sprite >= 0 ? p.collapse_sprite : SPR_sManCollapse);
        p.hspd = 0.0f;
        if (!p.on_ground) { set_next_state(p, ST_DEAD_FALL); break; }
        if (frame_speed_loop(p, 0.6f, false)) { set_next_state(p, ST_EVAPORATE); break; }
        break;

    case ST_COLLAPSE_CRAWL: // 20
        p.hspd = 0.0f;
        set_flesh_sprite(p, SPR_sManCollapseCrawl);
        if (!p.on_ground) { set_next_state(p, ST_DEAD_FALL); break; }
        if (frame_speed_loop(p, 0.6f, false)) { set_next_state(p, ST_EVAPORATE); break; }
        break;

    case ST_HIT_BY_FLYING: // 39
        set_flesh_sprite(p, SPR_sManHitByFlying);
        p.hspd = (float)p.facing_x_scale * -1.6f;
        if (!p.on_ground) {
            spawn_dropped_weapon(env, weap, p.x, p.y, 0.0f, 0.0f, p.facing_x_scale);
            set_next_state(p, ST_DEAD_FALL);
            break;
        }
        if (frame_speed_loop(p, 0.6f, false)) {
            spawn_dropped_weapon(env, weap, p.x, p.y, 0.0f, 0.0f, p.facing_x_scale);
            p.facing_x_scale = (int8_t)(-p.facing_x_scale);
            set_next_state(p, ST_EVAPORATE);
            break;
        }
        break;

    case ST_MIDAIR_HIT_FLY: // 37
        set_flesh_sprite(p, SPR_sManMidairHitByFlying);
        p.hspd = (float)p.facing_x_scale * -1.6f;
        if (p.on_ground) {
            p.facing_x_scale = (int8_t)(-p.facing_x_scale);
            set_next_state(p, ST_EVAPORATE);
            break;
        }
        if (frame_speed_loop(p, 0.6f, false)) {
            spawn_dropped_weapon(env, weap, p.x, p.y, 0.0f, 0.0f, p.facing_x_scale);
            if (!p.on_ground) set_next_state(p, ST_DEAD_FALL);
            else { p.facing_x_scale = (int8_t)(-p.facing_x_scale); set_next_state(p, ST_EVAPORATE); }
            break;
        }
        break;

    case ST_DEAD_FALL: // 26
        set_flesh_sprite(p, SPR_sManDeadFall);
        frame_speed_loop(p, 0.6f, false);
        if (p.on_ground) { set_next_state(p, ST_EVAPORATE); break; }
        break;

    case ST_EVAPORATE: // 24
        set_flesh_sprite(p, SPR_sManEvaporate);
        if (frame_speed_loop(p, 0.4f, false)) {
            p.alive = 0; // kill(id)
            break;
        }
        break;

    case ST_WARP: // 79
        set_flesh_sprite(p, SPR_sManWarp);
        apply_gravity(p, 0.33f);
        if (frame_speed_loop(p, 0.3f, false)) { set_next_state(p, ST_FALL); break; }
        break;

    case ST_SPAWN_RUN_IN: { // 93
        set_flesh_sprite(p, fabsf(p.hspd) > 2.25f ? SPR_sManRun : SPR_sManRunHunched);
        frame_speed_loop(p, 0.75f, true);
        float dx = p.spawn_target_x - p.x;
        if (dx != 0.0f) p.facing_x_scale = (dx > 0.0f) ? 1 : -1;
        float max_spd = (p.weap_type == WEAP_UNARMED) ? 2.9f : 2.5f;
        p.hspd = nh_clamp(fabsf(dx) / 10.0f, 1.5f, max_spd) * nh_sign(dx);
        p.vspd = 0.0f;
        p.y = p.spawn_target_y;
        if (fabsf(dx) > fabsf(p.hspd) && p.state_counter < 180) {
            p.x += p.hspd;
            break;
        }
        p.x = p.spawn_target_x;
        p.hspd = 0.0f;
        float cam_l = env.cam_x;
        float cam_r = env.cam_x + VIEW_W;
        float cam_cx = env.cam_x + VIEW_W * 0.5f;
        if (p.x < cam_l + 8.0f || p.x > cam_r - 8.0f) {
            set_next_state(p, ST_ENTRANCE_RUN);
            break;
        }
        if (p.x > cam_cx) p.facing_x_scale = -1;
        else if (p.x < cam_cx) p.facing_x_scale = 1;
        set_next_state(p, btn_down(p, BTN_DOWN) ? ST_CRAWL : (p.weap_type == WEAP_UNARMED ? ST_UNARMED_STAND : ST_FENCE_STAND));
        break;
    }

    case ST_ENTRANCE_RUN: { // 23
        set_flesh_sprite(p, fabsf(p.hspd) > 2.25f ? SPR_sManRun : SPR_sManRunHunched);
        frame_speed_loop(p, 0.75f, true);
        float cam_l = env.cam_x;
        float cam_r = env.cam_x + VIEW_W;
        float cam_cx = env.cam_x + VIEW_W * 0.5f;
        float sgn = nh_clamp(cam_cx - p.x, -1.0f, 1.0f);
        if (sgn != 0.0f) p.facing_x_scale = (sgn > 0.0f) ? 1 : -1;
        if (p.x >= cam_l + 12.0f && p.x <= cam_r - 12.0f && check_below(env, p.mask_sprite, p.x, p.y, 0.0f, 64.0f)) {
            set_next_state(p, btn_down(p, BTN_DOWN) ? ST_CRAWL : (p.weap_type == WEAP_UNARMED ? ST_UNARMED_STAND : ST_FENCE_STAND));
            break;
        } else {
            if (p.x > cam_cx) p.facing_x_scale = -1;
            else if (p.x < cam_cx) p.facing_x_scale = 1;
            p.hspd += (float)p.facing_x_scale * 0.4f;
        }
        break;
    }

    case ST_MASK_RECOVER: // 17
        set_flesh_sprite(p, SPR_sManMask);
        if (!p.on_ground) { grab_ledge_or_fall(env, p); break; }
        if (frame_speed_loop(p, 0.4f, false)) { set_next_state(p, ST_UNARMED_STAND); break; }
        break;

    case ST_SPLITS: // 90
        p.x = gm_round(p.x);
        if (!position_meeting_block(env, p.x - 16.0f, p.y - 12.0f) ||
            !position_meeting_block(env, p.x + 16.0f, p.y - 12.0f)) {
            set_next_state(p, ST_FALL);
            break;
        }
        p.vspd = 0.0f; p.hspd = 0.0f;
        set_flesh_sprite(p, SPR_sManSplits);
        if (!btn_down(p, BTN_JUMP)) set_next_state(p, ST_FALL);
        break;

    default:
        break;
    }

    if (inc_counter) p.state_counter++;
}

// -----------------------------------------------------------------------------
// Exact stateFriction(p) — verified 1-to-1 against all 44 blocks of E_stateFriction
// -----------------------------------------------------------------------------
NH_HD inline void state_friction(PlayerData& p) {
    switch (p.state) {
    case ST_EVAPORATE:      // 24
    case ST_GET_UP:         // 33
    case ST_COLLAPSE_STAND: // 66
    case ST_COLLAPSE_CRAWL: // 20
        p.hspd = 0.0f;
        break;
    case ST_ENTRANCE_RUN:   // 23
    case ST_RUN:            // 52
    case ST_RUN_COCKED:     // 54
        clamp_horiz_run_based_on_weapon(p);
        break;
    case ST_CRAWL:          // 9
        p.hspd = nh_clamp(p.hspd, -1.0f, 1.0f);
        break;
    case ST_SLIDE:          // 58
        apply_h_friction(p, 0.03f);
        p.hspd = nh_clamp(p.hspd, -3.3f, 3.3f);
        break;
    case ST_THROW_STAND:    // 72
        apply_h_friction(p, 0.3f);
        break;
    case ST_THROW_MIDAIR:   // 73
        apply_h_friction(p, 0.13f);
        clamp_horiz_run_based_on_weapon(p);
        apply_gravity(p, 0.33f);
        break;
    case ST_MASK_RECOVER:   // 17
    case ST_PUNCHED_STAND:  // 38
        apply_h_friction(p, 0.8f);
        break;
    case ST_DIVE_KICK_SKID: // 16
    case ST_ROLL_LAND_STICK:// 51
        apply_h_friction(p, 0.13f);
        break;
    case ST_JUMP:           // 43
    case ST_CROUCH_JUMP:    // 11
    case ST_EDGE_JUMP:      // 22
    case ST_FALL:           // 18
    case ST_CROUCH_FALL:    // 10
    case ST_JUMP_COCKED:    // 44
    case ST_FALL_COCKED:    // 19
        clamp_horiz_run_based_on_weapon(p);
        apply_gravity(p, 0.33f);
        apply_h_friction(p, 0.02f);
        break;
    case ST_DIVE_KICK:      // 14
    case ST_DEAD_FALL:      // 26
        apply_gravity(p, 0.33f);
        break;
    case ST_DIVE_KICK_OVER: // 15
        apply_gravity(p, 0.33f);
        apply_h_friction(p, 0.8f);
        break;
    case ST_PUNCHED_AIR:    // 41
    case ST_FALL_OVER_FWD:  // 27
    case ST_FALL_OVER_STUN: // 28
        apply_gravity(p, 0.33f);
        apply_h_friction(p, 0.02f);
        break;
    case ST_FENCE_STAND:    // 29
    case ST_STAIR_FENCE_A:  // 30
    case ST_STAIR_FENCE_B:  // 31
        p.hspd = p.sword_collision ? nh_clamp(p.hspd, -1.0f, 1.0f) : nh_clamp(p.hspd, -3.0f, 3.0f);
        apply_h_friction(p, 0.1f);
        break;
    case ST_SWORD_COCKED:   // 32
        p.hspd = nh_clamp(p.hspd, -3.0f, 3.0f);
        apply_h_friction(p, 0.1f);
        break;
    case ST_UNARMED_STAND:  // 78
        p.hspd = nh_clamp(p.hspd, -2.0f, 2.0f);
        apply_h_friction(p, 0.1f);
        break;
    case ST_LUNGE:          // 48
        apply_h_friction(p, 0.1f);
        break;
    case ST_PUNCH:          // 49
    case ST_HI_KICK:        // 45
    case ST_PUNCH_FOLLOWUP: // 55
    case ST_SWEEP:          // 70
    case ST_CRANE_IDLE:     // 7
        apply_h_friction(p, 0.2f);
        break;
    case ST_CRANE_ATTACK:   // 8
        apply_gravity(p, 0.33f);
        apply_h_friction(p, 0.1f);
        break;
    case ST_MIDAIR_COLLAPSE:// 64
        apply_gravity(p, 0.0825f);
        break;
    case ST_STABBED_STAND:  // 65
    case ST_STABBED_CRAWL:  // 63
        p.hspd = nh_clamp(p.hspd, -3.0f, 3.0f);
        apply_h_friction(p, 0.2f);
        break;
    default:
        break;
    }
}

// -----------------------------------------------------------------------------
// Exact Man_Other_12(env, weap, pi) — full per-tick execution order (noinline -> 56 regs & max SM occupancy!)
// -----------------------------------------------------------------------------
NH_HD NH_NOINLINE void man_tick(SimEnvState& env, EnvWeapons& weap, int pi) {
    PlayerData& p = env.p[pi];
    if (!p.alive) return;

    // 1. Track lastCrouched (used by StandNStab!)
    p.last_crouched = st_is_ducking(p.state) ? 1 : 0;

    // 2. Collision mask switch (sManMask 4x26 vs sManMaskDucking 4x12) + stand-up push-down
    bool short_mask = (p.state == ST_CRAWL || p.state == ST_SLIDE ||
                       p.state == ST_CROUCH_FALL || p.state == ST_CROUCH_JUMP) ||
                      p_is_collapsing(p) || p_is_stabbed(p);
    if (short_mask) {
        p.mask_sprite = SPR_sManMaskDucking;
    } else if (p.mask_sprite != SPR_sManMask) {
        p.mask_sprite = SPR_sManMask;
        for (int i = 0; i < 16; ++i) {
            if (!place_meeting_block(env, p.mask_sprite, p.x, p.y)) break;
            p.y = floorf(p.y + 1.0f);
        }
    }

    // 3. EntranceRun timeout (180 frames -> ST_RUN)
    if (p.state == ST_ENTRANCE_RUN) {
        p.time_entering_screen -= 1;
        if (p.time_entering_screen <= 0) set_next_state(p, ST_RUN);
    }

    // 4. Begin physics step (checks onGround)
    grandma_physics_begin_step_player(env, p);

    // 5. Process state transitions, behavior, friction
    process_next_state(env, weap, pi);
    state_behavior(env, weap, pi);
    if (!p.alive) return; // evaporated!
    state_friction(p);

    // 6. End physics step (integrate hspd/vspd with slope + wall + floor resolution)
    if (p.state == ST_SPAWN_RUN_IN) {
        p.previous_x = p.x;
    } else {
        grandma_physics_end_step_player(env, pi);
    }

    // 7. Sync HeldWeapon position & wall pushback
    p.weap_x = lookup_weapon_x_pos(p);
    p.weapon_y_rel_prev = p.weapon_y_rel;
    p.weap_y = lookup_weapon_y_pos(p);
    p.weapon_y_rel = gm_round(p.weap_y - p.y);
    p.weap_xscale = p.facing_x_scale;
    if (p.weap_visible && p.weap_type == WEAP_SWORD) {
        float sw_w = 18.0f * (float)p.weap_xscale;
        if (position_meeting_block(env, p.weap_x + sw_w * 0.9f, p.weap_y)) {
            force_shift_player_horizontal(env, pi, -(float)p.facing_x_scale * 2.0f);
        }
    }

    if (p.state == ST_WARP) return;

    // 8. Stuck-in-wall force_out safety timer
    p.force_out_timer -= 1;
    if (p.force_out_timer <= 0) {
        p.force_out_timer = 1;
        if (p.state != ST_ENTRANCE_RUN && p.state != ST_SPAWN_RUN_IN &&
            place_meeting_block(env, p.mask_sprite, p.x, p.y)) {
            force_out_player(env, p);
            set_next_state(p, ST_FALL);
        }
    }
}

} // namespace nh
