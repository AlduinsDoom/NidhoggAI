// FastNidhoggSim - Elite Human Neuro-Motor Limits Engine & Tiled Zero-Redundancy Obs Builders.
// 100% bit-exact parity with baseline:
//   - Lossless bitpacked VisualSnapshot (hot 92 B + cold weapon tail)
//   - Fast-path motor filter when holding steady inputs
//   - Single-source chunked Actor/Critic obs builders (max chunk = 58 floats -> 12 warps/SM on GPU!)
#pragma once
#include "nidhogg_types.cuh"

namespace nh {

NH_HD inline bool st_is_fencing(int16_t st) {
    return st == ST_FENCE_STAND || st == ST_STAIR_FENCE_A || st == ST_STAIR_FENCE_B;
}
NH_HD inline bool st_is_run(int16_t st) {
    return st == ST_RUN;
}
NH_HD inline bool st_is_ducking(int16_t st) {
    return st == ST_CRAWL || st == ST_SLIDE;
}
NH_HD inline bool st_is_crouched(int16_t st) {
    return st == ST_CRAWL || st == ST_GET_UP || st == ST_LIE_WIGGLE ||
           st == ST_SLIDE || st == ST_SLIDE_INTRO || st == ST_SWEEP;
}
NH_HD inline bool st_is_knocked_down(int16_t st) {
    return st == ST_LIE_WIGGLE;
}
NH_HD inline bool st_is_collapsing_id(int16_t st) {
    return st == ST_COLLAPSE_CRAWL || st == ST_EVAPORATE || st == ST_DEAD_FALL ||
           st == ST_HIT_BY_FLYING || st == ST_COLLAPSE_STAND;
}
NH_HD inline bool st_is_stabbed_id(int16_t st) {
    return st == ST_CAUGHT_FALLING || st == ST_MIDAIR_HIT_FLY || st == ST_HIT_BY_FLYING ||
           st == ST_STABBED_CRAWL || st == ST_MIDAIR_COLLAPSE || st == ST_STABBED_STAND;
}
NH_HD inline bool p_is_collapsing(const PlayerData& p) {
    return st_is_collapsing_id(p.state) || st_is_collapsing_id(p.next_state);
}
NH_HD inline bool p_is_stabbed(const PlayerData& p) {
    return st_is_stabbed_id(p.state) || st_is_stabbed_id(p.next_state);
}

NH_HD inline void reset_human_motor(SimEnvState& env, int pi, const HumanLimitsConfig& cfg) {
    HumanMotorState& m = env.motor[pi];
    m.actual_mask = 0;
    m.prev_desired_mask = 0;
    m.jitter_pending_mask = 0;
    m.jitter_target_mask = 0;
    for (int b = 0; b < NUM_BUTTONS; ++b) {
        m.hold_timer[b] = 0;
        m.release_timer[b] = 30;
    }
    if (cfg.enabled && cfg.vis_delay_max > cfg.vis_delay_min) {
        int span = (int)(cfg.vis_delay_max - cfg.vis_delay_min) + 1;
        m.current_vis_delay = (int8_t)(cfg.vis_delay_min + (int)(nh_rand_u32(env.rng) % (uint32_t)span));
    } else {
        m.current_vis_delay = cfg.enabled ? cfg.vis_delay_min : 0;
    }
    for (int i = 0; i < VIS_RING_LEN; ++i) m.efference_ring[i] = 0;
    m.eff_head = 0;
}

NH_HD inline uint8_t apply_human_motor_limits(
    SimEnvState& env, int pi, uint8_t desired_mask, const HumanLimitsConfig& cfg
) {
    desired_mask &= 0x3Fu;
    HumanMotorState& m = env.motor[pi];

    if (!cfg.enabled) {
        m.actual_mask = desired_mask;
        m.eff_head = (int8_t)((m.eff_head + 1) & (VIS_RING_LEN - 1));
        m.efference_ring[m.eff_head] = desired_mask;
        return desired_mask;
    }

    if (cfg.vis_delay_max > cfg.vis_delay_min && cfg.drift_prob > 0.0f) {
        if (nh_rand_f01(env.rng) < cfg.drift_prob) {
            int step = (nh_rand_u32(env.rng) & 1u) ? 1 : -1;
            int nd = (int)m.current_vis_delay + step;
            if (nd < cfg.vis_delay_min) nd = cfg.vis_delay_min;
            if (nd > cfg.vis_delay_max) nd = cfg.vis_delay_max;
            m.current_vis_delay = (int8_t)nd;
        }
    }

    uint8_t out_mask;
    uint8_t changed = (uint8_t)(m.actual_mask ^ desired_mask);
    if ((m.jitter_pending_mask | changed) == 0) {
        // Fast path: steady held buttons with no pending jitter -> 0 RNG calls, identical output!
        out_mask = m.actual_mask;
    } else {
        uint8_t target = desired_mask;
        uint8_t next_pending = 0;
        uint8_t next_jtarget = 0;
        for (int b = 0; b < NUM_BUTTONS; ++b) {
            uint8_t bit = (uint8_t)(1u << b);
            if (m.jitter_pending_mask & bit) {
                if (m.jitter_target_mask & bit) target |= bit;
                else                            target &= (uint8_t)(~bit);
            } else if ((changed & bit) && cfg.motor_jitter_prob > 0.0f) {
                if (nh_rand_f01(env.rng) < cfg.motor_jitter_prob) {
                    bool des_on = (desired_mask & bit) != 0;
                    next_pending |= bit;
                    if (des_on) next_jtarget |= bit;
                    if (m.actual_mask & bit) target |= bit;
                    else                     target &= (uint8_t)(~bit);
                }
            }
        }
        m.jitter_pending_mask = next_pending;
        m.jitter_target_mask  = next_jtarget;

        out_mask = 0;
        for (int b = 0; b < NUM_BUTTONS; ++b) {
            uint8_t bit = (uint8_t)(1u << b);
            bool cur_on = (m.actual_mask & bit) != 0;
            bool want_on = (target & bit) != 0;
            bool final_on = cur_on;

            if (cur_on) {
                if (!want_on && m.hold_timer[b] >= cfg.min_hold_frames) final_on = false;
            } else if (want_on) {
                bool ok = (m.release_timer[b] >= cfg.same_repress_cd);
                if (ok && cfg.opp_reversal_cd > 0 && b < 4) {
                    int opp = b ^ 1;
                    if ((m.actual_mask & (1u << opp)) || m.release_timer[opp] < cfg.opp_reversal_cd) {
                        ok = false;
                    }
                }
                if (ok) final_on = true;
            }
            if (final_on) out_mask |= bit;
        }

        if ((out_mask & (1u << BTN_LEFT)) && (out_mask & (1u << BTN_RIGHT)))
            out_mask &= (uint8_t)(~((1u << BTN_LEFT) | (1u << BTN_RIGHT)));
        if ((out_mask & (1u << BTN_UP)) && (out_mask & (1u << BTN_DOWN)))
            out_mask &= (uint8_t)(~((1u << BTN_UP) | (1u << BTN_DOWN)));
    }

    for (int b = 0; b < NUM_BUTTONS; ++b) {
        uint8_t bit = (uint8_t)(1u << b);
        if (out_mask & bit) {
            m.hold_timer[b] = (int8_t)(m.hold_timer[b] < 120 ? m.hold_timer[b] + 1 : 120);
            m.release_timer[b] = 0;
        } else {
            m.hold_timer[b] = 0;
            m.release_timer[b] = (int8_t)(m.release_timer[b] < 120 ? m.release_timer[b] + 1 : 120);
        }
    }

    m.prev_desired_mask = desired_mask;
    m.actual_mask = out_mask;
    m.eff_head = (int8_t)((m.eff_head + 1) & (VIS_RING_LEN - 1));
    m.efference_ring[m.eff_head] = out_mask;
    return out_mask;
}

// Bitpack helpers for VisualSnapshot::flags (lossless!)
// [0..1] right_of_way (0,1,2), [2] sudden_death
// [4..15] player 0 (12 bits), [16..27] player 1 (12 bits):
//   +0 alive, +1 facing>=0, +2 on_ground, +3 has_sword, +4 weap_vis,
//   +5..6 stance (1..3), +7 crouched, +8 knocked, +9 stab_or_col, +10..11 wilds_grass_hide (0=vis,1=rustle,2=hidden)
// [28..29] fly_active[0..1], [30..31] pk_active[0..1]
NH_HD inline bool nh_map_has_grass(int8_t map_id) {
    return (map_id == MAP_WILDS || map_id == MAP_CEMETERY);
}

NH_HD inline uint32_t wilds_player_hide_level(const SimEnvState& env, int pi) {
    if (!nh_map_has_grass(env.map_id)) return 0u;
    const PlayerData& p = env.p[pi];
    if (!p.alive) return 0u;
    if (!p.on_ground && !st_is_crouched(p.state)) return 0u;
    const MapRoomDef& rm = nh_room_ex(env.map_id, env.room_idx);
    int tuft_base = 0;
    for (int a = 0; a < rm.num_grass; ++a) {
        const RectF& g = rm.grass_areas[a];
        int n = (int)((g.x1 - g.x0 + 15.9f) * (1.0f / 16.0f));
        if (n < 1) n = 1;
        if (p.x >= g.x0 + 2.0f && p.x <= g.x1 - 2.0f && p.y >= g.y1 - 10.0f && p.y <= g.y1 + 4.0f) {
            int k = (int)floorf((p.x - g.x0) * (1.0f / 16.0f));
            if (k < 0) k = 0;
            if (k >= n) k = n - 1;
            int t = tuft_base + k;
            if (t < MAX_GRASS_TUFTS && ((env.dyn.grass_flat_mask >> t) & 1ULL)) return 0u;
            // Fair-human Wilds sight: standing uncrouched shows the tip of the head above tall grass (1u = partial
            // head/position cue without leaking lower-body/stance); ONLY crouching/lying still hides 100% (2u)!
            if (!st_is_crouched(p.state)) return 1u;
            return (env.dyn.grass_p_timer[pi] > 0) ? 1u : 2u;
        }
        tuft_base += n;
        if (tuft_base >= MAX_GRASS_TUFTS) break;
    }
    return 0u;
}

NH_HD inline uint8_t compute_map_hazard_cue_q(const SimEnvState& env, int pi) {
    if (env.map_id == MAP_CASTLE) return 0u;
    const PlayerData& p = env.p[pi];
    if (!p.alive) return 0u;
    const MapRoomDef& rm = nh_room_ex(env.map_id, env.room_idx);
    if (env.map_id == MAP_CLOUDS) {
        int tile_idx = 0;
        for (int a = 0; a < rm.num_cloud_areas; ++a) {
            const RectF& ca = rm.cloud_areas[a];
            int n = (int)((ca.x1 - ca.x0 + 15.9f) * (1.0f / 16.0f));
            if (p.x >= ca.x0 && p.x < ca.x1 && fabsf(p.y - ca.y0) <= 20.0f) {
                int k = (int)floorf((p.x - ca.x0) * (1.0f / 16.0f));
                if (k >= 0 && k < n && (tile_idx + k) < MAX_CLOUD_TILES) {
                    int q = (int)env.dyn.cloud_q[tile_idx + k];
                    return (uint8_t)((q * 255) / 140);
                }
            }
            tile_idx += n;
            if (tile_idx >= MAX_CLOUD_TILES) break;
        }
        return 0u;
    }
    if (env.map_id == MAP_MINES) {
        for (int i = 0; i < rm.num_smooshers; ++i) {
            const SmoosherDef& s = rm.smooshers[i];
            float scx = (s.x0 + s.x1) * 0.5f;
            if (fabsf(p.x - scx) < 40.0f && env.dyn.sm_moving[i] == 3) return 255u;
        }
        if (p.add_hspd > 0.1f)  return (pi == 0) ? 192u : 64u;
        if (p.add_hspd < -0.1f) return (pi == 0) ? 64u : 192u;
        return 0u;
    }
    if (nh_map_has_grass(env.map_id)) {
        uint32_t h = wilds_player_hide_level(env, pi);
        return (h == 2u) ? 255u : ((h == 1u) ? 128u : 0u);
    }
    return 0u;
}

NH_HD inline uint32_t vs_pack_player(const PlayerData& p) {
    uint32_t f = 0;
    if (p.alive)                                f |= (1u << 0);
    if (p.facing_x_scale >= 0)                  f |= (1u << 1);
    if (p.on_ground)                            f |= (1u << 2);
    if (p.weap_type == WEAP_SWORD)              f |= (1u << 3);
    if (p.weap_visible)                         f |= (1u << 4);
    f |= ((uint32_t)(p.stance & 3) << 5);
    if (st_is_crouched(p.state))                f |= (1u << 7);
    if (st_is_knocked_down(p.state))            f |= (1u << 8);
    if (p_is_stabbed(p) || p_is_collapsing(p))  f |= (1u << 9);
    return f;
}

// Fill a single VisualSnapshot from `env` (writes only hot 92 B on ~95% of ticks!)
NH_HD inline void fill_visual_snapshot(const SimEnvState& env, const EnvWeapons& weap, VisualSnapshot& vs) {
    vs.cam_x = env.cam_x;
    vs.cam_y = env.cam_y;
    vs.room_idx = env.room_idx;

    uint32_t flags = ((uint32_t)(env.right_of_way & 3)) | ((uint32_t)(env.sudden_death & 1) << 2);
    flags |= ((vs_pack_player(env.p[0]) | (wilds_player_hide_level(env, 0) << 10)) << 4);
    flags |= ((vs_pack_player(env.p[1]) | (wilds_player_hide_level(env, 1) << 10)) << 16);

    for (int i = 0; i < 2; ++i) {
        const PlayerData& p = env.p[i];
        vs.p_x[i]     = p.x;
        vs.p_y[i]     = p.y;
        vs.p_hspd[i]  = p.hspd;
        vs.p_vspd[i]  = p.vspd;
        vs.p_wx[i]    = p.weap_x;
        vs.p_wy[i]    = p.weap_y;
        vs.p_state[i] = p.state;
    }

    const MapRoomDef& rm = nh_room_ex(env.map_id, env.room_idx);
    for (int d = 0; d < rm.num_doors; ++d) {
        vs.door_open[d] = env.doors[d].frame * (1.0f / 12.0f);
    }

    uint8_t fly_own = 0;
    if (env.fly_mask != 0) {
        float cam_cx = env.cam_x + VIEW_W * 0.5f;
        int used0 = -1;
        for (int s = 0; s < 2; ++s) {
            float best_d = 1e9f;
            int best_i = -1;
            uint32_t fm = env.fly_mask;
            while (fm) {
                int j = nh_ctz32(fm);
                fm &= fm - 1u;
                if (j == used0) continue;
                float d = fabsf(weap.flying[j].x - cam_cx);
                if (d < best_d) { best_d = d; best_i = j; }
            }
            if (best_i >= 0) {
                if (s == 0) used0 = best_i;
                flags |= (1u << (28 + s));
                if (weap.flying[best_i].owner_idx == 2) fly_own |= (uint8_t)(1u << s);
                vs.fly_x[s]    = weap.flying[best_i].x;
                vs.fly_y[s]    = weap.flying[best_i].y;
                vs.fly_hspd[s] = weap.flying[best_i].hspd;
                vs.fly_vspd[s] = weap.flying[best_i].vspd;
            }
        }
    }

    if (env.pk_mask != 0) {
        float cam_cx = env.cam_x + VIEW_W * 0.5f;
        int used0 = -1;
        for (int s = 0; s < 2; ++s) {
            float best_d = 1e9f;
            int best_i = -1;
            uint32_t pm = env.pk_mask;
            while (pm) {
                int j = nh_ctz32(pm);
                pm &= pm - 1u;
                if (j == used0) continue;
                float d = fabsf(weap.pickups[j].x - cam_cx);
                if (d < best_d) { best_d = d; best_i = j; }
            }
            if (best_i >= 0) {
                if (s == 0) used0 = best_i;
                flags |= (1u << (30 + s));
                vs.pk_x[s] = weap.pickups[best_i].x;
                vs.pk_y[s] = weap.pickups[best_i].y;
            }
        }
    }

    vs.flags = flags;
    vs.fly_owner_bits = fly_own;
    vs.p_cue_q[0] = compute_map_hazard_cue_q(env, 0);
    vs.p_cue_q[1] = compute_map_hazard_cue_q(env, 1);
}

// -----------------------------------------------------------------------------
// Coalesced SoA VisualSnapshot Storage for GPU (32x fewer L1 cache lines per warp!)
// Layout: uint32_t vis_soa[((slot * VIS_SOA_WORDS + w) * stride) + env_idx]
// Hot words [0..22] (23 words); Cold weapon words [23..34] (12 words, skipped on ~95% of ticks!)
// -----------------------------------------------------------------------------
static constexpr int VIS_SOA_WORDS = 35;

NH_HD inline uint32_t nh_f2u(float f) {
#ifdef __CUDA_ARCH__
    return __float_as_uint(f);
#else
    union { float fv; uint32_t uv; } u; u.fv = f; return u.uv;
#endif
}

NH_HD inline float nh_u2f(uint32_t u) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    union { float fv; uint32_t uv; } x; x.uv = u; return x.fv;
#endif
}

NH_HD NH_NOINLINE void write_vis_soa(
    const SimEnvState& env, const EnvWeapons& weap,
    uint32_t* NH_RESTRICT vis_soa, int slot, int env_idx, int stride
) {
    const size_t base = (size_t)slot * (size_t)VIS_SOA_WORDS * (size_t)stride + (size_t)env_idx;
    const size_t S = (size_t)stride;
    auto stf = [&](int w, float v) { vis_soa[base + (size_t)w * S] = nh_f2u(v); };
    auto stu = [&](int w, uint32_t v) { vis_soa[base + (size_t)w * S] = v; };

    stf(0, env.cam_x);
    stf(1, env.cam_y);
    stf(2, env.p[0].x);
    stf(3, env.p[1].x);
    stf(4, env.p[0].y);
    stf(5, env.p[1].y);
    stf(6, env.p[0].hspd);
    stf(7, env.p[1].hspd);
    stf(8, env.p[0].vspd);
    stf(9, env.p[1].vspd);
    stf(10, env.p[0].weap_x);
    stf(11, env.p[1].weap_x);
    stf(12, env.p[0].weap_y);
    stf(13, env.p[1].weap_y);

    uint32_t flags = ((uint32_t)(env.right_of_way & 3)) | ((uint32_t)(env.sudden_death & 1) << 2);
    flags |= ((vs_pack_player(env.p[0]) | (wilds_player_hide_level(env, 0) << 10)) << 4);
    flags |= ((vs_pack_player(env.p[1]) | (wilds_player_hide_level(env, 1) << 10)) << 16);

    const MapRoomDef& rm = nh_room_ex(env.map_id, env.room_idx);
    for (int d = 0; d < rm.num_doors; ++d) {
        stf(14 + d, env.doors[d].frame * (1.0f / 12.0f));
    }

    uint8_t fly_own = 0;
    if ((env.fly_mask | env.pk_mask) != 0) {
        float cam_cx = env.cam_x + VIEW_W * 0.5f;
        if (env.fly_mask != 0) {
            int used0 = -1;
            for (int s = 0; s < 2; ++s) {
                float best_d = 1e9f;
                int best_i = -1;
                uint32_t fm = env.fly_mask;
                while (fm) {
                    int j = nh_ctz32(fm);
                    fm &= fm - 1u;
                    if (j == used0) continue;
                    float d = fabsf(weap.flying[j].x - cam_cx);
                    if (d < best_d) { best_d = d; best_i = j; }
                }
                if (best_i >= 0) {
                    if (s == 0) used0 = best_i;
                    flags |= (1u << (28 + s));
                    if (weap.flying[best_i].owner_idx == 2) fly_own |= (uint8_t)(1u << s);
                    stf(23 + s * 4 + 0, weap.flying[best_i].x);
                    stf(23 + s * 4 + 1, weap.flying[best_i].y);
                    stf(23 + s * 4 + 2, weap.flying[best_i].hspd);
                    stf(23 + s * 4 + 3, weap.flying[best_i].vspd);
                }
            }
        }
        if (env.pk_mask != 0) {
            int used0 = -1;
            for (int s = 0; s < 2; ++s) {
                float best_d = 1e9f;
                int best_i = -1;
                uint32_t pm = env.pk_mask;
                while (pm) {
                    int j = nh_ctz32(pm);
                    pm &= pm - 1u;
                    if (j == used0) continue;
                    float d = fabsf(weap.pickups[j].x - cam_cx);
                    if (d < best_d) { best_d = d; best_i = j; }
                }
                if (best_i >= 0) {
                    if (s == 0) used0 = best_i;
                    flags |= (1u << (30 + s));
                    stf(31 + s * 2 + 0, weap.pickups[best_i].x);
                    stf(31 + s * 2 + 1, weap.pickups[best_i].y);
                }
            }
        }
    }

    uint8_t c0 = compute_map_hazard_cue_q(env, 0);
    uint8_t c1 = compute_map_hazard_cue_q(env, 1);
    stu(20, flags);
    stu(21, ((uint32_t)(uint16_t)env.p[0].state) | (((uint32_t)(uint16_t)env.p[1].state) << 16));
    stu(22, ((uint32_t)(uint8_t)env.room_idx) | (((uint32_t)fly_own) << 8) | (((uint32_t)c0) << 16) | (((uint32_t)c1) << 24));
}

NH_HD inline void read_vis_soa(
    const uint32_t* NH_RESTRICT vis_soa, int slot, int env_idx, int stride, VisualSnapshot& vs, int8_t map_id = MAP_CASTLE
) {
    const size_t base = (size_t)slot * (size_t)VIS_SOA_WORDS * (size_t)stride + (size_t)env_idx;
    const size_t S = (size_t)stride;
    auto ldf = [&](int w) -> float { return nh_u2f(vis_soa[base + (size_t)w * S]); };
    auto ldu = [&](int w) -> uint32_t { return vis_soa[base + (size_t)w * S]; };

    vs.cam_x    = ldf(0);
    vs.cam_y    = ldf(1);
    vs.p_x[0]   = ldf(2);
    vs.p_x[1]   = ldf(3);
    vs.p_y[0]   = ldf(4);
    vs.p_y[1]   = ldf(5);
    vs.p_hspd[0]= ldf(6);
    vs.p_hspd[1]= ldf(7);
    vs.p_vspd[0]= ldf(8);
    vs.p_vspd[1]= ldf(9);
    vs.p_wx[0]  = ldf(10);
    vs.p_wx[1]  = ldf(11);
    vs.p_wy[0]  = ldf(12);
    vs.p_wy[1]  = ldf(13);

    uint32_t flags = ldu(20);
    uint32_t pst   = ldu(21);
    uint32_t meta  = ldu(22);
    vs.flags          = flags;
    vs.p_state[0]     = (int16_t)(pst & 0xFFFFu);
    vs.p_state[1]     = (int16_t)(pst >> 16);
    vs.room_idx       = (int8_t)(meta & 0xFFu);
    vs.fly_owner_bits = (uint8_t)((meta >> 8) & 0xFFu);
    vs.p_cue_q[0]     = (uint8_t)((meta >> 16) & 0xFFu);
    vs.p_cue_q[1]     = (uint8_t)((meta >> 24) & 0xFFu);

    const MapRoomDef& rm = nh_room_ex(map_id, vs.room_idx);
    for (int d = 0; d < rm.num_doors; ++d) {
        vs.door_open[d] = ldf(14 + d);
    }

    if (flags & 0x30000000u) {
        for (int s = 0; s < 2; ++s) {
            if (flags & (1u << (28 + s))) {
                vs.fly_x[s]    = ldf(23 + s * 4 + 0);
                vs.fly_y[s]    = ldf(23 + s * 4 + 1);
                vs.fly_hspd[s] = ldf(23 + s * 4 + 2);
                vs.fly_vspd[s] = ldf(23 + s * 4 + 3);
            }
        }
    }
    if (flags & 0xC0000000u) {
        for (int s = 0; s < 2; ++s) {
            if (flags & (1u << (30 + s))) {
                vs.pk_x[s] = ldf(31 + s * 2 + 0);
                vs.pk_y[s] = ldf(31 + s * 2 + 1);
            }
        }
    }
}

NH_HD inline void copy_vis_soa_slot0_to_all(
    uint32_t* NH_RESTRICT vis_soa, int env_idx, int stride, bool has_fly, bool has_pk, int num_doors
) {
    const size_t S = (size_t)stride;
    // Copy hot words 0..13, 20..22 + active doors (slot 0 -> slots 1..15)
    for (int w = 0; w < 14; ++w) {
        uint32_t val = vis_soa[(size_t)w * S + (size_t)env_idx];
        for (int k = 1; k < VIS_RING_LEN; ++k)
            vis_soa[((size_t)k * VIS_SOA_WORDS + (size_t)w) * S + (size_t)env_idx] = val;
    }
    for (int d = 0; d < num_doors; ++d) {
        uint32_t val = vis_soa[(size_t)(14 + d) * S + (size_t)env_idx];
        for (int k = 1; k < VIS_RING_LEN; ++k)
            vis_soa[((size_t)k * VIS_SOA_WORDS + (size_t)(14 + d)) * S + (size_t)env_idx] = val;
    }
    for (int w = 20; w <= 22; ++w) {
        uint32_t val = vis_soa[(size_t)w * S + (size_t)env_idx];
        for (int k = 1; k < VIS_RING_LEN; ++k)
            vis_soa[((size_t)k * VIS_SOA_WORDS + (size_t)w) * S + (size_t)env_idx] = val;
    }
    if (has_fly) {
        for (int w = 23; w < 31; ++w) {
            uint32_t val = vis_soa[(size_t)w * S + (size_t)env_idx];
            for (int k = 1; k < VIS_RING_LEN; ++k)
                vis_soa[((size_t)k * VIS_SOA_WORDS + (size_t)w) * S + (size_t)env_idx] = val;
        }
    }
    if (has_pk) {
        for (int w = 31; w < 35; ++w) {
            uint32_t val = vis_soa[(size_t)w * S + (size_t)env_idx];
            for (int k = 1; k < VIS_RING_LEN; ++k)
                vis_soa[((size_t)k * VIS_SOA_WORDS + (size_t)w) * S + (size_t)env_idx] = val;
        }
    }
}

NH_HD inline void capture_visual_snapshot(
    SimEnvState& env, const EnvWeapons& weap, void* vis_buf, int env_idx, int stride, bool write_snap = true
) {
    env.vis_head = (int8_t)((env.vis_head + 1) & (VIS_RING_LEN - 1));
    if (env.vis_filled < VIS_RING_LEN) env.vis_filled++;
    if (write_snap && vis_buf) {
#ifdef __CUDA_ARCH__
        write_vis_soa(env, weap, (uint32_t*)vis_buf, env.vis_head, env_idx, stride);
#else
        VisualSnapshot* vis_rings = (VisualSnapshot*)vis_buf;
        fill_visual_snapshot(env, weap, vis_rings[(size_t)env.vis_head * (size_t)stride + (size_t)env_idx]);
#endif
    }
}

NH_HD inline float obs_noise(uint32_t frame, int pi, int slot, float std) {
    if (std <= 0.0f) return 0.0f;
    uint32_t s = frame * 2654435761u ^ ((uint32_t)(pi + 1) * 2246822519u) ^ ((uint32_t)(slot + 7) * 3266489917u);
    return nh_rand_norm(s) * std;
}

NH_HD inline int visible_state_bucket(int16_t st) {
    if (st == ST_FENCE_STAND || st == ST_STAIR_FENCE_A || st == ST_STAIR_FENCE_B || st == ST_UNARMED_STAND) return 0;
    if (st == ST_LUNGE || st == ST_STAND_N_STAB) return 1;
    if (st == ST_SWORD_COCKED || st == ST_RUN_COCKED || st == ST_JUMP_COCKED || st == ST_FALL_COCKED) return 2;
    if (st == ST_THROW_STAND || st == ST_THROW_MIDAIR) return 3;
    if (st == ST_RUN || st == ST_ENTRANCE_RUN || st == ST_SPAWN_RUN_IN) return 4;
    if (st == ST_JUMP || st == ST_FALL || st == ST_CROUCH_JUMP || st == ST_CROUCH_FALL || st == ST_EDGE_JUMP || st == ST_BACKFLIP) return 5;
    if (st == ST_DIVE_KICK || st == ST_DIVE_KICK_OVER || st == ST_GROUND_POUND) return 6;
    if (st == ST_CRAWL || st == ST_SLIDE || st == ST_SLIDE_INTRO || st == ST_ROLL || st == ST_SWEEP) return 7;
    if (st == ST_PUNCH || st == ST_PUNCH_FOLLOWUP || st == ST_HI_KICK || st == ST_CRANE_IDLE || st == ST_CRANE_ATTACK || st == ST_STOMPING) return 8;
    if (st == ST_HANG_EDGE || st == ST_RUN_UP_WALL || st == ST_SLIDE_DOWN_WALL) return 9;
    if (st == ST_DISARMED || st == ST_PUNCHED_STAND || st == ST_PUNCHED_AIR || st == ST_TRIP_BACKWARDS ||
        st == ST_TRIP_FORWARD || st == ST_LIE_WIGGLE || st == ST_HIT_SPINNING || st == ST_DIVE_KICK_SKID || st == ST_GET_UP) return 10;
    return 11;
}

NH_HD inline bool in_viewport(float px, float py, float cam_x, float cam_y) {
    return (px >= cam_x - 16.0f && px <= cam_x + VIEW_W + 16.0f &&
            py >= cam_y - 24.0f && py <= cam_y + VIEW_H + 24.0f);
}

// -----------------------------------------------------------------------------
// Single-Source Chunked Actor Obs Helpers (max chunk = 56 floats -> 12 warps/SM on GPU!)
//   Chunk 0: [0..43]   (44 floats: room + global + self)
//   Chunk 1: [44..99]  (56 floats: opp + rel + fly + pk + geom)
//   Chunk 2: [100..141](42 floats: efference t=0..6)
//   Chunk 3: [142..183](42 floats: efference t=7..13)
// -----------------------------------------------------------------------------
NH_HD inline void encode_actor_player_vis(
    const VisualSnapshot& vs, uint32_t frame_count, int pi, int who,
    bool is_vis, float px, float py, float inv_rw, float goal_dir,
    const HumanLimitsConfig& cfg, int noise_slot_base, float* NH_RESTRICT dst
) {
    int k = 0;
    if (!is_vis) {
        for (int z = 0; z < 28; ++z) dst[k++] = 0.0f;
        return;
    }
    uint32_t pf = (vs.flags >> (who == 0 ? 4 : 16)) & 0xFFFu;
    float vx = vs.p_hspd[who] + (cfg.enabled ? obs_noise(frame_count, pi, noise_slot_base + 0, cfg.vel_noise_std) : 0.0f);
    float vy = vs.p_vspd[who] + (cfg.enabled ? obs_noise(frame_count, pi, noise_slot_base + 1, cfg.vel_noise_std) : 0.0f);
    int stance = (int)((pf >> 5) & 3u);
    dst[k++] = 1.0f;
    dst[k++] = ((px - vs.cam_x) * (2.0f / VIEW_W)) - 1.0f;
    dst[k++] = ((py - vs.cam_y) * (2.0f / VIEW_H)) - 1.0f;
    dst[k++] = (px * inv_rw) * goal_dir;
    dst[k++] = (vx * goal_dir) * 0.25f;
    dst[k++] = vy * 0.125f;
    dst[k++] = ((pf & (1u << 1)) ? 1.0f : -1.0f) * goal_dir;
    dst[k++] = (pf & (1u << 2)) ? 1.0f : 0.0f;
    dst[k++] = (pf & (1u << 3)) ? 1.0f : 0.0f;
    dst[k++] = (pf & (1u << 4)) ? 1.0f : 0.0f;
    dst[k++] = (stance == STANCE_HIGH) ? 1.0f : 0.0f;
    dst[k++] = (stance == STANCE_MID)  ? 1.0f : 0.0f;
    dst[k++] = (stance == STANCE_LOW)  ? 1.0f : 0.0f;
    dst[k++] = (pf & (1u << 7)) ? 1.0f : 0.0f;
    dst[k++] = (pf & (1u << 8)) ? 1.0f : 0.0f;
    dst[k++] = (pf & (1u << 9)) ? 1.0f : 0.0f;
    int bkt = visible_state_bucket(vs.p_state[who]);
    for (int b = 0; b < 12; ++b) dst[k++] = (b == bkt) ? 1.0f : 0.0f;
}

NH_HD inline int get_actor_vis_delay(const SimEnvState& env, int pi, const HumanLimitsConfig& cfg) {
    int delay = cfg.enabled ? (int)env.motor[pi].current_vis_delay : 0;
    if (delay >= env.vis_filled) delay = env.vis_filled > 0 ? (env.vis_filled - 1) : 0;
    return delay;
}

// -----------------------------------------------------------------------------
// Single-Source 2-Half Actor Obs Helpers (96 + 88 = 184 floats -> 0 waste, 8 warps/SM!)
//   Half 0: [0..95]   (96 floats = 3x32 exact: room + global + self + opp + rel + fly + pk)
//   Half 1: [96..183] (88 floats: local geometry + 14x6 efference copy)
// -----------------------------------------------------------------------------
NH_HD inline void encode_rustled_opp_obs(
    float cam_x, float cam_y, float op_x, float op_y,
    uint32_t frame_count, int pi, float inv_rw, float goal_dir,
    float* NH_RESTRICT dst, float& out_rx, float& out_ry
) {
    // Fair-human Wilds tall-grass rustle cue: rough swaying-grass location ONLY (no exact stance/velocity/weapon!)
    float rx = op_x + obs_noise(frame_count, pi, 15, 4.0f);
    float ry = op_y + obs_noise(frame_count, pi, 16, 2.0f);
    out_rx = rx; out_ry = ry;
    dst[0] = 0.5f;
    dst[1] = ((rx - cam_x) * (2.0f / VIEW_W)) - 1.0f;
    dst[2] = ((ry - cam_y) * (2.0f / VIEW_H)) - 1.0f;
    dst[3] = (rx * inv_rw) * goal_dir;
    for (int z = 4; z < 28; ++z) dst[z] = 0.0f;
}

NH_HD inline void build_actor_obs_half0(
    const SimEnvState& env, const VisualSnapshot& vs, int delay, int pi,
    const HumanLimitsConfig& cfg, float* NH_RESTRICT out96
) {
    const MapRoomDef& rm = nh_room_ex(env.map_id, vs.room_idx);
    float inv_rw = 1.0f / (float)rm.w;
    float inv_rh = 1.0f / (float)rm.h;
    float goal_dir = (pi == 0) ? 1.0f : -1.0f;
    int me = pi, op = 1 - pi;
    int row = (int)(vs.flags & 3u);
    int go_arrow = (row == 1) ? 1 : ((row == 2) ? -1 : 0);
    int sd = (int)((vs.flags >> 2) & 1u);
    int r_bkt = nh_room_obs_bucket(env.map_id, vs.room_idx);

    int k = 0;
    for (int r = 0; r < 8; ++r) out96[k++] = (r_bkt == r) ? 1.0f : 0.0f;
    out96[k++] = (row == (pi + 1)) ? 1.0f : ((row == 0) ? 0.0f : -1.0f);
    out96[k++] = (float)go_arrow * goal_dir;
    out96[k++] = (float)sd;
    out96[k++] = (vs.cam_x + VIEW_W * 0.5f) * inv_rw;
    out96[k++] = (vs.cam_y + VIEW_H * 0.5f) * inv_rh;
    out96[k++] = nh_room_progress(env.map_id, vs.room_idx) * goal_dir;
    out96[k++] = goal_dir;
    out96[k++] = (float)delay * (1.0f / 16.0f);

    bool do_q = (cfg.enabled && cfg.quantize_pixels);
    float me_x = do_q ? floorf(vs.p_x[me]) : vs.p_x[me];
    float me_y = do_q ? floorf(vs.p_y[me]) : vs.p_y[me];
    float op_x = do_q ? floorf(vs.p_x[op]) : vs.p_x[op];
    float op_y = do_q ? floorf(vs.p_y[op]) : vs.p_y[op];
    uint32_t me_pf = (vs.flags >> (me == 0 ? 4 : 16)) & 0xFFFu;
    uint32_t op_pf = (vs.flags >> (op == 0 ? 4 : 16)) & 0xFFFu;
    bool me_vis = ((me_pf & 1u) != 0) && (!cfg.enabled || !cfg.viewport_only || in_viewport(me_x, me_y, vs.cam_x, vs.cam_y));
    bool op_in_view = ((op_pf & 1u) != 0) && (!cfg.enabled || !cfg.viewport_only || in_viewport(op_x, op_y, vs.cam_x, vs.cam_y));
    uint32_t op_hide = (nh_map_has_grass(env.map_id) && cfg.enabled && cfg.viewport_only) ? ((op_pf >> 10) & 3u) : 0u;
    bool op_vis = op_in_view && (op_hide == 0u);
    bool op_rustle = op_in_view && (op_hide == 1u);

    encode_actor_player_vis(vs, env.frame_count, pi, me, me_vis, me_x, me_y, inv_rw, goal_dir, cfg, 0, out96 + 16);
    float rx = op_x, ry = op_y;
    if (op_rustle) {
        encode_rustled_opp_obs(vs.cam_x, vs.cam_y, op_x, op_y, env.frame_count, pi, inv_rw, goal_dir, out96 + 44, rx, ry);
    } else {
        encode_actor_player_vis(vs, env.frame_count, pi, op, op_vis, op_x, op_y, inv_rw, goal_dir, cfg, 10, out96 + 44);
    }
    k = 72;

    if (me_vis && op_vis) {
        float me_wx = do_q ? floorf(vs.p_wx[me]) : vs.p_wx[me];
        float me_wy = do_q ? floorf(vs.p_wy[me]) : vs.p_wy[me];
        float op_wx = do_q ? floorf(vs.p_wx[op]) : vs.p_wx[op];
        float op_wy = do_q ? floorf(vs.p_wy[op]) : vs.p_wy[op];
        out96[k++] = nh_clamp(((op_x - me_x) * goal_dir) * (1.0f / 160.0f), -2.0f, 2.0f);
        out96[k++] = nh_clamp((op_y - me_y) * 0.01f, -2.0f, 2.0f);
        out96[k++] = nh_clamp(((op_wx - me_wx) * goal_dir) * (1.0f / 80.0f), -2.0f, 2.0f);
        out96[k++] = nh_clamp((op_wy - me_wy) * 0.025f, -2.0f, 2.0f);
        out96[k++] = (fabsf(op_x - me_x) < 42.0f && fabsf(op_y - me_y) < 32.0f) ? 1.0f : 0.0f;
        out96[k++] = (fabsf(op_x - me_x) < 18.0f && fabsf(op_y - me_y) < 28.0f) ? 1.0f : 0.0f;
    } else if (me_vis && op_rustle) {
        out96[k++] = nh_clamp(((rx - me_x) * goal_dir) * (1.0f / 160.0f), -2.0f, 2.0f);
        out96[k++] = nh_clamp((ry - me_y) * 0.01f, -2.0f, 2.0f);
        for (int z = 0; z < 4; ++z) out96[k++] = 0.0f;
    } else {
        for (int z = 0; z < 6; ++z) out96[k++] = 0.0f;
    }

    for (int s = 0; s < 2; ++s) {
        if (vs.flags & (1u << (28 + s))) {
            float fx = do_q ? floorf(vs.fly_x[s]) : vs.fly_x[s];
            float fy = do_q ? floorf(vs.fly_y[s]) : vs.fly_y[s];
            if (!cfg.enabled || !cfg.viewport_only || in_viewport(fx, fy, vs.cam_x, vs.cam_y)) {
                int own = (vs.fly_owner_bits & (1u << s)) ? 2 : 1;
                out96[k++] = 1.0f;
                out96[k++] = nh_clamp(((fx - me_x) * goal_dir) * (1.0f / 160.0f), -2.0f, 2.0f);
                out96[k++] = nh_clamp((fy - me_y) * 0.01f, -2.0f, 2.0f);
                out96[k++] = (vs.fly_hspd[s] * goal_dir) * (1.0f / 6.0f);
                out96[k++] = vs.fly_vspd[s] * (1.0f / 6.0f);
                out96[k++] = (own == (pi + 1)) ? 1.0f : -1.0f;
                continue;
            }
        }
        for (int z = 0; z < 6; ++z) out96[k++] = 0.0f;
    }

    for (int s = 0; s < 2; ++s) {
        if (vs.flags & (1u << (30 + s))) {
            float px = do_q ? floorf(vs.pk_x[s]) : vs.pk_x[s];
            float py = do_q ? floorf(vs.pk_y[s]) : vs.pk_y[s];
            if (!cfg.enabled || !cfg.viewport_only || in_viewport(px, py, vs.cam_x, vs.cam_y)) {
                out96[k++] = 1.0f;
                out96[k++] = nh_clamp(((px - me_x) * goal_dir) * (1.0f / 160.0f), -2.0f, 2.0f);
                out96[k++] = nh_clamp((py - me_y) * 0.01f, -2.0f, 2.0f);
                continue;
            }
        }
        out96[k++] = 0.0f; out96[k++] = 0.0f; out96[k++] = 0.0f;
    }
}

NH_HD inline bool vis_solid_at_map(const SimEnvState& env, int8_t room_idx, float px, float py, bool include_clouds) {
    const MapRoomDef& rm = nh_room_ex(env.map_id, room_idx);
    const RoomSpatialGrid& gr = nh_grid_ex(env.map_id, room_idx);
    int col = spatial_col_for_x(px);
    uint32_t bm = (uint32_t)gr.block_mask[col];
    while (bm) {
        int bi = nh_ctz32(bm);
        bm &= bm - 1u;
        const RectF& b = rm.blocks[bi];
        if (px >= b.x0 && px < b.x1 && py >= b.y0 && py < b.y1) return true;
    }
    uint32_t sm = (uint32_t)gr.slope_mask[col];
    while (sm) {
        int si = nh_ctz32(sm);
        sm &= sm - 1u;
        const SlopeDef& sl = rm.slopes[si];
        if (px >= sl.x && px < sl.x + 32.0f && py >= sl.y && py < sl.y + 16.0f) return true;
    }
    if (env.map_id == MAP_MINES) {
        for (int i = 0; i < rm.num_conveyors; ++i) {
            const ConveyorDef& c = rm.conveyors[i];
            if (px >= c.x0 && px < c.x1 && py >= c.y0 && py < c.y1) return true;
        }
        for (int i = 0; i < rm.num_smooshers; ++i) {
            const SmoosherDef& s = rm.smooshers[i];
            float sy = env.dyn.sm_y[i];
            if (px >= s.x0 && px < s.x1 && py >= (sy - 200.0f) && py < sy) return true;
        }
    } else if (env.map_id == MAP_CLOUDS) {
        for (int i = 0; i < rm.num_def_blocks; ++i) {
            if (!(env.dyn.def_on_mask & (uint8_t)(1u << i))) continue;
            const RectF& db = rm.def_blocks[i];
            if (px >= db.x0 && px < db.x1 && py >= db.y0 && py < db.y1) return true;
        }
        if (include_clouds && env.dyn.cloud_solid_mask != 0u) {
            int tile_idx = 0;
            for (int a = 0; a < rm.num_cloud_areas; ++a) {
                const RectF& ca = rm.cloud_areas[a];
                int n = (int)((ca.x1 - ca.x0 + 15.9f) * (1.0f / 16.0f));
                if (px >= ca.x0 && px < ca.x1 && py >= ca.y0 && py < ca.y0 + 32.0f) {
                    int k = (int)floorf((px - ca.x0) * (1.0f / 16.0f));
                    if (k >= 0 && k < n && (tile_idx + k) < MAX_CLOUD_TILES) {
                        if ((env.dyn.cloud_solid_mask >> (tile_idx + k)) & 1u) return true;
                    }
                }
                tile_idx += n;
                if (tile_idx >= MAX_CLOUD_TILES) break;
            }
        }
    }
    return false;
}

NH_HD inline void build_actor_obs_half1(
    const SimEnvState& env, const VisualSnapshot& vs, int pi,
    const HumanLimitsConfig& cfg, float* NH_RESTRICT out88
) {
    const MapRoomDef& rm = nh_room_ex(env.map_id, vs.room_idx);
    float goal_dir = (pi == 0) ? 1.0f : -1.0f;
    bool do_q = (cfg.enabled && cfg.quantize_pixels);
    float me_x = do_q ? floorf(vs.p_x[pi]) : vs.p_x[pi];
    float me_y = do_q ? floorf(vs.p_y[pi]) : vs.p_y[pi];

    int k = 0;
    float ahead_x = me_x + goal_dir * 20.0f;
    float behind_x = me_x - goal_dir * 20.0f;
    out88[k++] = vis_solid_at_map(env, vs.room_idx, ahead_x, me_y - 12.0f, false) ? 1.0f : 0.0f;
    out88[k++] = vis_solid_at_map(env, vs.room_idx, ahead_x, me_y + 10.0f, true)  ? 1.0f : 0.0f;
    out88[k++] = vis_solid_at_map(env, vs.room_idx, behind_x, me_y + 10.0f, true) ? 1.0f : 0.0f;
    float nearest_door = 0.0f;
    bool found_door = false;
    for (int d = 0; d < rm.num_doors; ++d) {
        if (fabsf(rm.doors[d].x - me_x) < 48.0f) {
            nearest_door = vs.door_open[d];
            found_door = true;
            break;
        }
    }
    if (!found_door && env.map_id != MAP_CASTLE) {
        nearest_door = (float)vs.p_cue_q[pi] * (1.0f / 255.0f);
    }
    out88[k++] = nearest_door;

    const HumanMotorState& m = env.motor[pi];
    for (int t = 0; t < 14; ++t) {
        uint8_t mask = m.efference_ring[(m.eff_head - t) & (VIS_RING_LEN - 1)];
        float b_left  = (mask & (1u << BTN_LEFT))   ? 1.0f : 0.0f;
        float b_right = (mask & (1u << BTN_RIGHT))  ? 1.0f : 0.0f;
        out88[k++] = (pi == 0) ? b_left  : b_right;
        out88[k++] = (pi == 0) ? b_right : b_left;
        out88[k++] = (mask & (1u << BTN_UP))     ? 1.0f : 0.0f;
        out88[k++] = (mask & (1u << BTN_DOWN))   ? 1.0f : 0.0f;
        out88[k++] = (mask & (1u << BTN_JUMP))   ? 1.0f : 0.0f;
        out88[k++] = (mask & (1u << BTN_ATTACK)) ? 1.0f : 0.0f;
    }
}

// Direct Register-Only SoA Actor Obs Builders (0 bytes local stack frame, lazy door & weapon loads!)
NH_HD inline void encode_actor_player_scalars(
    uint32_t pf, int16_t p_state, float cam_x, float cam_y,
    float px, float py, float hspd, float vspd,
    uint32_t frame_count, int pi, bool is_vis, float inv_rw, float goal_dir,
    const HumanLimitsConfig& cfg, int noise_slot_base, float* NH_RESTRICT dst
) {
    int k = 0;
    if (!is_vis) {
        for (int z = 0; z < 28; ++z) dst[k++] = 0.0f;
        return;
    }
    float vx = hspd + (cfg.enabled ? obs_noise(frame_count, pi, noise_slot_base + 0, cfg.vel_noise_std) : 0.0f);
    float vy = vspd + (cfg.enabled ? obs_noise(frame_count, pi, noise_slot_base + 1, cfg.vel_noise_std) : 0.0f);
    int stance = (int)((pf >> 5) & 3u);
    dst[k++] = 1.0f;
    dst[k++] = ((px - cam_x) * (2.0f / VIEW_W)) - 1.0f;
    dst[k++] = ((py - cam_y) * (2.0f / VIEW_H)) - 1.0f;
    dst[k++] = (px * inv_rw) * goal_dir;
    dst[k++] = (vx * goal_dir) * 0.25f;
    dst[k++] = vy * 0.125f;
    dst[k++] = ((pf & (1u << 1)) ? 1.0f : -1.0f) * goal_dir;
    dst[k++] = (pf & (1u << 2)) ? 1.0f : 0.0f;
    dst[k++] = (pf & (1u << 3)) ? 1.0f : 0.0f;
    dst[k++] = (pf & (1u << 4)) ? 1.0f : 0.0f;
    dst[k++] = (stance == STANCE_HIGH) ? 1.0f : 0.0f;
    dst[k++] = (stance == STANCE_MID)  ? 1.0f : 0.0f;
    dst[k++] = (stance == STANCE_LOW)  ? 1.0f : 0.0f;
    dst[k++] = (pf & (1u << 7)) ? 1.0f : 0.0f;
    dst[k++] = (pf & (1u << 8)) ? 1.0f : 0.0f;
    dst[k++] = (pf & (1u << 9)) ? 1.0f : 0.0f;
    int bkt = visible_state_bucket(p_state);
    for (int b = 0; b < 12; ++b) dst[k++] = (b == bkt) ? 1.0f : 0.0f;
}

NH_HD inline void build_actor_obs_v2_terrain(
    const SimEnvState& env, int8_t room_idx, float cam_x, float cam_y,
    float me_x, float me_y, bool op_vis, float op_x, float op_y,
    int pi, float* NH_RESTRICT out32
) {
    // Strictly fair-human delayed visual terrain/pit/ledge/ceiling scanner (32 floats at obs[184..215]).
    // Uses ONLY delayed VisualSnapshot coords + static/visible geometry inside the human viewport!
    const MapRoomDef& rm = nh_room_ex(env.map_id, room_idx);
    const float goal_dir = (pi == 0) ? 1.0f : -1.0f;
    int k = 0;

    // 1. Forward multi-distance terrain profile: +16, +32, +48, +68, +92, +120 px (6 x 3 = 18 floats)
    //    For d >= 2 (spacing >= 16px), check an 8px swept span so narrow 16px Wilds/Castle crevices can NEVER slip between rays!
    const float FX[6] = {16.0f, 32.0f, 48.0f, 68.0f, 92.0f, 120.0f};
    for (int d = 0; d < 6; ++d) {
        float qx = me_x + goal_dir * FX[d];
        bool f_same = vis_solid_at_map(env, room_idx, qx, me_y + 10.0f, true);
        if (f_same && d >= 2) {
            f_same = vis_solid_at_map(env, room_idx, qx - goal_dir * 8.0f, me_y + 10.0f, true);
        }
        bool f_low  = !f_same && vis_solid_at_map(env, room_idx, qx, me_y + 42.0f, true) &&
                      (d < 2 || vis_solid_at_map(env, room_idx, qx - goal_dir * 8.0f, me_y + 42.0f, true));
        bool f_high = vis_solid_at_map(env, room_idx, qx, me_y - 22.0f, true);
        bool w_mid  = vis_solid_at_map(env, room_idx, qx, me_y - 12.0f, false);
        bool w_high = w_mid && vis_solid_at_map(env, room_idx, qx, me_y - 44.0f, false);

        out32[k++] = (f_same || f_low || f_high) ? 1.0f : 0.0f;            // 0.0 = fatal pit/gap!
        out32[k++] = w_mid ? (w_high ? -1.0f : 1.0f) : 0.0f;               // +1 = climbable 32px ledge, -1 = tall wall
        out32[k++] = (w_mid && !w_high) ? 1.0f : (f_same ? 0.0f : (f_low ? -0.5f : -1.0f)); // elevation delta
    }

    // 2. Backward terrain profile: -16, -36, -64 px (3 x 2 = 6 floats)
    const float BX[3] = {16.0f, 36.0f, 64.0f};
    for (int d = 0; d < 3; ++d) {
        float qx = me_x - goal_dir * BX[d];
        bool f_any = vis_solid_at_map(env, room_idx, qx, me_y + 10.0f, true) ||
                     vis_solid_at_map(env, room_idx, qx, me_y + 42.0f, true) ||
                     vis_solid_at_map(env, room_idx, qx, me_y - 22.0f, true);
        bool w_mid = vis_solid_at_map(env, room_idx, qx, me_y - 12.0f, false);
        bool w_hi  = w_mid && vis_solid_at_map(env, room_idx, qx, me_y - 44.0f, false);
        out32[k++] = f_any ? 1.0f : 0.0f;
        out32[k++] = w_mid ? (w_hi ? -1.0f : 1.0f) : 0.0f;
    }

    // 3. Nearest visible Ledge in viewport (4 floats)
    float best_d2 = 1e9f;
    float best_lx = 0.0f, best_ly = 0.0f;
    bool has_ledge = false;
    for (int i = 0; i < rm.num_ledges; ++i) {
        float lx = rm.ledges[i].x, ly = rm.ledges[i].y;
        if (!in_viewport(lx, ly, cam_x, cam_y)) continue;
        float dx = lx - me_x, dy = ly - me_y;
        float d2 = dx * dx + dy * dy;
        if (d2 < best_d2) { best_d2 = d2; best_lx = lx; best_ly = ly; has_ledge = true; }
    }
    if (env.map_id == MAP_CLOUDS && env.dyn.def_on_mask != 0) {
        for (int i = 0; i < rm.num_def_blocks; ++i) {
            if (!(env.dyn.def_on_mask & (uint8_t)(1u << i))) continue;
            const RectF& db = rm.def_blocks[i];
            float cxs[2] = {db.x0, db.x1};
            for (int c = 0; c < 2; ++c) {
                float lx = cxs[c], ly = db.y0;
                if (!in_viewport(lx, ly, cam_x, cam_y)) continue;
                float dx = lx - me_x, dy = ly - me_y;
                float d2 = dx * dx + dy * dy;
                if (d2 < best_d2) { best_d2 = d2; best_lx = lx; best_ly = ly; has_ledge = true; }
            }
        }
    }
    if (has_ledge) {
        out32[k++] = 1.0f;
        out32[k++] = nh_clamp(((best_lx - me_x) * goal_dir) * (1.0f / 120.0f), -2.0f, 2.0f);
        out32[k++] = nh_clamp((best_ly - me_y) * (1.0f / 80.0f), -2.0f, 2.0f);
        out32[k++] = (best_ly < me_y - 8.0f) ? 1.0f : 0.0f;
    } else {
        out32[k++] = 0.0f; out32[k++] = 0.0f; out32[k++] = 0.0f; out32[k++] = 0.0f;
    }

    // 4. Spatial & tactical cues (4 floats): ceiling above, opp backed onto pit, fwd/bwd camera margins
    out32[k++] = vis_solid_at_map(env, room_idx, me_x, me_y - 36.0f, false) ? 1.0f : 0.0f;
    bool opp_pit = false;
    if (op_vis) {
        float oqx = op_x + goal_dir * 20.0f;
        opp_pit = !vis_solid_at_map(env, room_idx, oqx, op_y + 10.0f, true) &&
                  !vis_solid_at_map(env, room_idx, oqx, op_y + 42.0f, true);
    }
    out32[k++] = opp_pit ? 1.0f : 0.0f;
    float cam_fwd = (goal_dir > 0.0f) ? ((cam_x + VIEW_W) - me_x) : (me_x - cam_x);
    float cam_bwd = (goal_dir > 0.0f) ? (me_x - cam_x) : ((cam_x + VIEW_W) - me_x);
    out32[k++] = nh_clamp(cam_fwd * (1.0f / VIEW_W), 0.0f, 1.0f);
    out32[k++] = nh_clamp(cam_bwd * (1.0f / VIEW_W), 0.0f, 1.0f);
}

NH_HD inline void build_actor_obs_half0_soa(
    const SimEnvState& env, const uint32_t* NH_RESTRICT vis_soa, int slot, int env_idx, int stride,
    int delay, int pi, const HumanLimitsConfig& cfg,
    float* NH_RESTRICT out96, int8_t& out_room_idx, float& out_cam_x, float& out_cam_y,
    float& out_me_x, float& out_me_y, bool& out_op_vis, float& out_op_x, float& out_op_y
) {
    const size_t base = (size_t)slot * (size_t)VIS_SOA_WORDS * (size_t)stride + (size_t)env_idx;
    const size_t S = (size_t)stride;
    auto ldf = [&](int w) -> float { return nh_u2f(vis_soa[base + (size_t)w * S]); };
    auto ldu = [&](int w) -> uint32_t { return vis_soa[base + (size_t)w * S]; };

    uint32_t flags = ldu(20);
    uint32_t pst   = ldu(21);
    uint32_t meta  = ldu(22);
    int8_t room_idx = (int8_t)(meta & 0xFFu);
    uint8_t fly_own = (uint8_t)((meta >> 8) & 0xFFu);
    out_room_idx = room_idx;

    float cam_x = ldf(0);
    float cam_y = ldf(1);
    out_cam_x = cam_x;
    out_cam_y = cam_y;
    const MapRoomDef& rm = nh_room_ex(env.map_id, room_idx);
    float inv_rw = 1.0f / (float)rm.w;
    float inv_rh = 1.0f / (float)rm.h;
    float goal_dir = (pi == 0) ? 1.0f : -1.0f;
    int me = pi, op = 1 - pi;
    int row = (int)(flags & 3u);
    int go_arrow = (row == 1) ? 1 : ((row == 2) ? -1 : 0);
    int sd = (int)((flags >> 2) & 1u);
    int r_bkt = nh_room_obs_bucket(env.map_id, room_idx);

    int k = 0;
    for (int r = 0; r < 8; ++r) out96[k++] = (r_bkt == r) ? 1.0f : 0.0f;
    out96[k++] = (row == (pi + 1)) ? 1.0f : ((row == 0) ? 0.0f : -1.0f);
    out96[k++] = (float)go_arrow * goal_dir;
    out96[k++] = (float)sd;
    out96[k++] = (cam_x + VIEW_W * 0.5f) * inv_rw;
    out96[k++] = (cam_y + VIEW_H * 0.5f) * inv_rh;
    out96[k++] = nh_room_progress(env.map_id, room_idx) * goal_dir;
    out96[k++] = goal_dir;
    out96[k++] = (float)delay * (1.0f / 16.0f);

    bool do_q = (cfg.enabled && cfg.quantize_pixels);
    float raw_me_x = ldf(2 + me), raw_me_y = ldf(4 + me);
    float raw_op_x = ldf(2 + op), raw_op_y = ldf(4 + op);
    float me_x = do_q ? floorf(raw_me_x) : raw_me_x;
    float me_y = do_q ? floorf(raw_me_y) : raw_me_y;
    float op_x = do_q ? floorf(raw_op_x) : raw_op_x;
    float op_y = do_q ? floorf(raw_op_y) : raw_op_y;
    out_me_x = me_x;
    out_me_y = me_y;

    uint32_t me_pf = (flags >> (me == 0 ? 4 : 16)) & 0xFFFu;
    uint32_t op_pf = (flags >> (op == 0 ? 4 : 16)) & 0xFFFu;
    bool me_vis = (me_pf & 1u) && (!cfg.enabled || !cfg.viewport_only || in_viewport(me_x, me_y, cam_x, cam_y));
    bool op_in_view = (op_pf & 1u) && (!cfg.enabled || !cfg.viewport_only || in_viewport(op_x, op_y, cam_x, cam_y));
    uint32_t op_hide = (nh_map_has_grass(env.map_id) && cfg.enabled && cfg.viewport_only) ? ((op_pf >> 10) & 3u) : 0u;
    bool op_vis = op_in_view && (op_hide == 0u);
    bool op_rustle = op_in_view && (op_hide == 1u);
    out_op_vis = op_vis;
    out_op_x = op_x;
    out_op_y = op_y;

    int16_t me_st = (int16_t)(me == 0 ? (pst & 0xFFFFu) : (pst >> 16));
    int16_t op_st = (int16_t)(op == 0 ? (pst & 0xFFFFu) : (pst >> 16));

    encode_actor_player_scalars(me_pf, me_st, cam_x, cam_y, me_x, me_y, ldf(6 + me), ldf(8 + me),
                                env.frame_count, pi, me_vis, inv_rw, goal_dir, cfg, 0, out96 + 16);
    float rx = op_x, ry = op_y;
    if (op_rustle) {
        encode_rustled_opp_obs(cam_x, cam_y, op_x, op_y, env.frame_count, pi, inv_rw, goal_dir, out96 + 44, rx, ry);
    } else {
        encode_actor_player_scalars(op_pf, op_st, cam_x, cam_y, op_x, op_y, ldf(6 + op), ldf(8 + op),
                                    env.frame_count, pi, op_vis, inv_rw, goal_dir, cfg, 10, out96 + 44);
    }
    k = 72;

    if (me_vis && op_vis) {
        float me_wx = ldf(10 + me), me_wy = ldf(12 + me);
        float op_wx = ldf(10 + op), op_wy = ldf(12 + op);
        if (do_q) { me_wx = floorf(me_wx); me_wy = floorf(me_wy); op_wx = floorf(op_wx); op_wy = floorf(op_wy); }
        out96[k++] = nh_clamp(((op_x - me_x) * goal_dir) * (1.0f / 160.0f), -2.0f, 2.0f);
        out96[k++] = nh_clamp((op_y - me_y) * 0.01f, -2.0f, 2.0f);
        out96[k++] = nh_clamp(((op_wx - me_wx) * goal_dir) * (1.0f / 80.0f), -2.0f, 2.0f);
        out96[k++] = nh_clamp((op_wy - me_wy) * 0.025f, -2.0f, 2.0f);
        out96[k++] = (fabsf(op_x - me_x) < 42.0f && fabsf(op_y - me_y) < 32.0f) ? 1.0f : 0.0f;
        out96[k++] = (fabsf(op_x - me_x) < 18.0f && fabsf(op_y - me_y) < 28.0f) ? 1.0f : 0.0f;
    } else if (me_vis && op_rustle) {
        out96[k++] = nh_clamp(((rx - me_x) * goal_dir) * (1.0f / 160.0f), -2.0f, 2.0f);
        out96[k++] = nh_clamp((ry - me_y) * 0.01f, -2.0f, 2.0f);
        for (int z = 0; z < 4; ++z) out96[k++] = 0.0f;
    } else {
        for (int z = 0; z < 6; ++z) out96[k++] = 0.0f;
    }

    if ((flags & 0x30000000u) == 0) {
        for (int z = 0; z < 12; ++z) out96[k++] = 0.0f;
    } else {
        for (int s = 0; s < 2; ++s) {
            if (flags & (1u << (28 + s))) {
                float fx = ldf(23 + s * 4 + 0), fy = ldf(23 + s * 4 + 1);
                if (do_q) { fx = floorf(fx); fy = floorf(fy); }
                if (!cfg.enabled || !cfg.viewport_only || in_viewport(fx, fy, cam_x, cam_y)) {
                    int own = (fly_own & (1u << s)) ? 2 : 1;
                    out96[k++] = 1.0f;
                    out96[k++] = nh_clamp(((fx - me_x) * goal_dir) * (1.0f / 160.0f), -2.0f, 2.0f);
                    out96[k++] = nh_clamp((fy - me_y) * 0.01f, -2.0f, 2.0f);
                    out96[k++] = (ldf(23 + s * 4 + 2) * goal_dir) * (1.0f / 6.0f);
                    out96[k++] = ldf(23 + s * 4 + 3) * (1.0f / 6.0f);
                    out96[k++] = (own == (pi + 1)) ? 1.0f : -1.0f;
                    continue;
                }
            }
            for (int z = 0; z < 6; ++z) out96[k++] = 0.0f;
        }
    }

    if ((flags & 0xC0000000u) == 0) {
        for (int z = 0; z < 6; ++z) out96[k++] = 0.0f;
    } else {
        for (int s = 0; s < 2; ++s) {
            if (flags & (1u << (30 + s))) {
                float px = ldf(31 + s * 2 + 0), py = ldf(31 + s * 2 + 1);
                if (do_q) { px = floorf(px); py = floorf(py); }
                if (!cfg.enabled || !cfg.viewport_only || in_viewport(px, py, cam_x, cam_y)) {
                    out96[k++] = 1.0f;
                    out96[k++] = nh_clamp(((px - me_x) * goal_dir) * (1.0f / 160.0f), -2.0f, 2.0f);
                    out96[k++] = nh_clamp((py - me_y) * 0.01f, -2.0f, 2.0f);
                    continue;
                }
            }
            out96[k++] = 0.0f; out96[k++] = 0.0f; out96[k++] = 0.0f;
        }
    }
}

NH_HD inline void build_actor_obs_half1_soa(
    const SimEnvState& env, const uint32_t* NH_RESTRICT vis_soa, int slot, int env_idx, int stride,
    int8_t room_idx, float me_x, float me_y, int pi, float* NH_RESTRICT out88
) {
    const MapRoomDef& rm = nh_room_ex(env.map_id, room_idx);
    float goal_dir = (pi == 0) ? 1.0f : -1.0f;
    int k = 0;
    float ahead_x = me_x + goal_dir * 20.0f;
    float behind_x = me_x - goal_dir * 20.0f;
    out88[k++] = vis_solid_at_map(env, room_idx, ahead_x, me_y - 12.0f, false) ? 1.0f : 0.0f;
    out88[k++] = vis_solid_at_map(env, room_idx, ahead_x, me_y + 10.0f, true)  ? 1.0f : 0.0f;
    out88[k++] = vis_solid_at_map(env, room_idx, behind_x, me_y + 10.0f, true) ? 1.0f : 0.0f;

    // Lazy door load: check room door X first, only touch DRAM if within 48px!
    float nearest_door = 0.0f;
    bool found_door = false;
    for (int d = 0; d < rm.num_doors; ++d) {
        if (fabsf(rm.doors[d].x - me_x) < 48.0f) {
            const size_t idx = ((size_t)slot * (size_t)VIS_SOA_WORDS + (size_t)(14 + d)) * (size_t)stride + (size_t)env_idx;
            nearest_door = nh_u2f(vis_soa[idx]);
            found_door = true;
            break;
        }
    }
    if (!found_door && env.map_id != MAP_CASTLE) {
        const size_t midx = ((size_t)slot * (size_t)VIS_SOA_WORDS + 22u) * (size_t)stride + (size_t)env_idx;
        uint32_t meta = vis_soa[midx];
        uint8_t cq = (uint8_t)((meta >> (pi == 0 ? 16 : 24)) & 0xFFu);
        nearest_door = (float)cq * (1.0f / 255.0f);
    }
    out88[k++] = nearest_door;

    const HumanMotorState& m = env.motor[pi];
    for (int t = 0; t < 14; ++t) {
        uint8_t mask = m.efference_ring[(m.eff_head - t) & (VIS_RING_LEN - 1)];
        float b_left  = (mask & (1u << BTN_LEFT))   ? 1.0f : 0.0f;
        float b_right = (mask & (1u << BTN_RIGHT))  ? 1.0f : 0.0f;
        out88[k++] = (pi == 0) ? b_left  : b_right;
        out88[k++] = (pi == 0) ? b_right : b_left;
        out88[k++] = (mask & (1u << BTN_UP))     ? 1.0f : 0.0f;
        out88[k++] = (mask & (1u << BTN_DOWN))   ? 1.0f : 0.0f;
        out88[k++] = (mask & (1u << BTN_JUMP))   ? 1.0f : 0.0f;
        out88[k++] = (mask & (1u << BTN_ATTACK)) ? 1.0f : 0.0f;
    }
}

NH_HD inline void build_actor_obs(
    const SimEnvState& env, const VisualSnapshot* vis_rings, int env_idx, int stride,
    int pi, const HumanLimitsConfig& cfg, float* NH_RESTRICT out
) {
    int delay = get_actor_vis_delay(env, pi, cfg);
    int slot = (env.vis_head - delay) & (VIS_RING_LEN - 1);
    const VisualSnapshot& vs = vis_rings[(size_t)slot * (size_t)stride + (size_t)env_idx];
    build_actor_obs_half0(env, vs, delay, pi, cfg, out);
    build_actor_obs_half1(env, vs, pi, cfg, out + 96);

    bool do_q = (cfg.enabled && cfg.quantize_pixels);
    int me = pi, op = 1 - pi;
    float me_x = do_q ? floorf(vs.p_x[me]) : vs.p_x[me];
    float me_y = do_q ? floorf(vs.p_y[me]) : vs.p_y[me];
    float op_x = do_q ? floorf(vs.p_x[op]) : vs.p_x[op];
    float op_y = do_q ? floorf(vs.p_y[op]) : vs.p_y[op];
    uint32_t op_pf = (vs.flags >> (op == 0 ? 4 : 16)) & 0xFFFu;
    bool op_in_view = ((op_pf & 1u) != 0) && (!cfg.enabled || !cfg.viewport_only || in_viewport(op_x, op_y, vs.cam_x, vs.cam_y));
    uint32_t op_hide = (nh_map_has_grass(env.map_id) && cfg.enabled && cfg.viewport_only) ? ((op_pf >> 10) & 3u) : 0u;
    bool op_vis = op_in_view && (op_hide == 0u);
    build_actor_obs_v2_terrain(env, vs.room_idx, vs.cam_x, vs.cam_y, me_x, me_y, op_vis, op_x, op_y, pi, out + 184);
}

// -----------------------------------------------------------------------------
// Single-Source 2-Half Critic Obs Helpers (96 + 48 = 144 floats -> 0 waste, 8 warps/SM!)
//   Half 0: [0..95]   (96 floats = 3x32 exact: room + match + self + opp)
//   Half 1: [96..143] (48 floats: rel + fly + pk + doors + atk)
// -----------------------------------------------------------------------------
NH_HD inline void encode_critic_player(
    const PlayerData& p, float inv_rw, float inv_rh, float goal_dir, float* NH_RESTRICT dst38
) {
    int k = 0;
    dst38[k++] = (float)p.alive;
    dst38[k++] = (p.x * inv_rw) * goal_dir;
    dst38[k++] = p.y * inv_rh;
    dst38[k++] = (p.hspd * goal_dir) * 0.25f;
    dst38[k++] = p.vspd * 0.125f;
    dst38[k++] = (float)p.facing_x_scale * goal_dir;
    dst38[k++] = (float)p.on_ground;
    dst38[k++] = (p.weap_type == WEAP_SWORD) ? 1.0f : 0.0f;
    dst38[k++] = (float)p.weap_visible;
    dst38[k++] = (p.stance == STANCE_HIGH) ? 1.0f : 0.0f;
    dst38[k++] = (p.stance == STANCE_MID)  ? 1.0f : 0.0f;
    dst38[k++] = (p.stance == STANCE_LOW)  ? 1.0f : 0.0f;
    dst38[k++] = p.frame * (1.0f / 24.0f);
    dst38[k++] = (float)p.state * (1.0f / 95.0f);
    dst38[k++] = (float)p.state_counter * (1.0f / 60.0f);
    dst38[k++] = (float)p.button_held_counter * (1.0f / 15.0f);
    dst38[k++] = (float)p.run_button_held_counter * (1.0f / 15.0f);
    dst38[k++] = (float)p.knock_downs * (1.0f / 3.0f);
    dst38[k++] = (float)p.stab_counter * 0.125f;
    dst38[k++] = (float)p.sword_collision;
    dst38[k++] = (float)p.hit_flag;
    dst38[k++] = (float)p.last_crouched;
    dst38[k++] = (float)(p_is_stabbed(p) ? 1 : 0);
    dst38[k++] = (float)(p_is_collapsing(p) ? 1 : 0);
    dst38[k++] = (p.weap_x * inv_rw) * goal_dir;
    dst38[k++] = p.weap_y * inv_rh;
    int bkt = visible_state_bucket(p.state);
    for (int b = 0; b < 12; ++b) dst38[k++] = (b == bkt) ? 1.0f : 0.0f;
}

NH_HD inline void build_critic_obs_half0(const SimEnvState& env, int pi, float* NH_RESTRICT out96) {
    const MapRoomDef& rm = nh_room_ex(env.map_id, env.room_idx);
    float inv_rw = 1.0f / (float)rm.w;
    float inv_rh = 1.0f / (float)rm.h;
    float goal_dir = (pi == 0) ? 1.0f : -1.0f;
    int me = pi, op = 1 - pi;
    int r_bkt = nh_room_obs_bucket(env.map_id, env.room_idx);
    int k = 0;
    for (int r = 0; r < 8; ++r) out96[k++] = (r_bkt == r) ? 1.0f : 0.0f;
    out96[k++] = (env.right_of_way == (pi + 1)) ? 1.0f : ((env.right_of_way == 0) ? 0.0f : -1.0f);
    out96[k++] = (float)env.sudden_death;
    out96[k++] = (float)env.match_timer * (1.0f / 36000.0f);
    out96[k++] = (float)env.faceoff;
    out96[k++] = (float)env.nidhogg_awake;
    out96[k++] = (float)env.spawn_timer * (1.0f / 60.0f);
    out96[k++] = (float)env.finish_timer * (1.0f / 180.0f);
    out96[k++] = (env.cam_x + VIEW_W * 0.5f) * inv_rw;
    out96[k++] = (env.cam_y + VIEW_H * 0.5f) * inv_rh;
    out96[k++] = nh_room_progress(env.map_id, env.room_idx) * goal_dir;
    out96[k++] = (float)env.motor[me].current_vis_delay * (1.0f / 16.0f);
    out96[k++] = (float)env.motor[op].current_vis_delay * (1.0f / 16.0f);
    encode_critic_player(env.p[me], inv_rw, inv_rh, goal_dir, out96 + 20);
    encode_critic_player(env.p[op], inv_rw, inv_rh, goal_dir, out96 + 58);
}

NH_HD inline void build_critic_obs_half1(
    const SimEnvState& env, const EnvWeapons& weap, int pi, float* NH_RESTRICT out48
) {
    const MapRoomDef& rm = nh_room_ex(env.map_id, env.room_idx);
    float goal_dir = (pi == 0) ? 1.0f : -1.0f;
    int me = pi, op = 1 - pi;
    int k = 0;

    out48[k++] = nh_clamp(((env.p[op].x - env.p[me].x) * goal_dir) * (1.0f / 160.0f), -3.0f, 3.0f);
    out48[k++] = nh_clamp((env.p[op].y - env.p[me].y) * 0.01f, -3.0f, 3.0f);
    out48[k++] = nh_clamp(((env.p[op].weap_x - env.p[me].weap_x) * goal_dir) * (1.0f / 80.0f), -3.0f, 3.0f);
    out48[k++] = nh_clamp((env.p[op].weap_y - env.p[me].weap_y) * 0.025f, -3.0f, 3.0f);
    out48[k++] = ((env.p[op].hspd - env.p[me].hspd) * goal_dir) * (1.0f / 6.0f);
    out48[k++] = (env.p[op].vspd - env.p[me].vspd) * 0.125f;
    out48[k++] = (float)env.p[me].kills * 0.05f;
    out48[k++] = (float)env.p[op].kills * 0.05f;

    if (env.fly_mask == 0) {
        for (int z = 0; z < 20; ++z) out48[k++] = 0.0f;
    } else {
        for (int f = 0; f < 4; ++f) {
            if (env.fly_mask & (1u << f)) {
                out48[k++] = 1.0f;
                out48[k++] = nh_clamp(((weap.flying[f].x - env.p[me].x) * goal_dir) * (1.0f / 160.0f), -3.0f, 3.0f);
                out48[k++] = nh_clamp((weap.flying[f].y - env.p[me].y) * 0.01f, -3.0f, 3.0f);
                out48[k++] = (weap.flying[f].hspd * goal_dir) * (1.0f / 6.0f);
                out48[k++] = (weap.flying[f].owner_idx == (pi + 1)) ? 1.0f : -1.0f;
            } else {
                for (int z = 0; z < 5; ++z) out48[k++] = 0.0f;
            }
        }
    }

    if (env.pk_mask == 0) {
        for (int z = 0; z < 12; ++z) out48[k++] = 0.0f;
    } else {
        for (int p = 0; p < 4; ++p) {
            if (env.pk_mask & (1u << p)) {
                out48[k++] = 1.0f;
                out48[k++] = nh_clamp(((weap.pickups[p].x - env.p[me].x) * goal_dir) * (1.0f / 160.0f), -3.0f, 3.0f);
                out48[k++] = nh_clamp((weap.pickups[p].y - env.p[me].y) * 0.01f, -3.0f, 3.0f);
            } else {
                out48[k++] = 0.0f; out48[k++] = 0.0f; out48[k++] = 0.0f;
            }
        }
    }

    for (int d = 0; d < MAX_ROOM_DOORS; ++d) {
        out48[k++] = (d < rm.num_doors) ? (env.doors[d].frame * (1.0f / 12.0f)) : 0.0f;
    }

    out48[k++] = (env.motor[me].actual_mask & (1u << BTN_ATTACK)) ? 1.0f : 0.0f;
    out48[k++] = (env.motor[op].actual_mask & (1u << BTN_ATTACK)) ? 1.0f : 0.0f;
}

NH_HD inline void build_critic_obs(
    const SimEnvState& env, const EnvWeapons& weap, int pi, float* NH_RESTRICT out
) {
    build_critic_obs_half0(env, pi, out);
    build_critic_obs_half1(env, weap, pi, out + 96);
}

} // namespace nh
