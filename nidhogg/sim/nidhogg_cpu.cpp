// FastNidhoggSim - Native CPU C-ABI wrapper with OpenMP multi-core scaling
// (identical single-source logic & 100% bit-exact parity with CUDA).
#include "nidhogg_core.cuh"
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define NH_API extern "C" __declspec(dllexport)
#else
#define NH_API extern "C" __attribute__((visibility("default")))
#endif

using namespace nh;

struct CpuBatchHandle {
    int num_envs;
    int start_mode;
    int max_steps;
    int8_t map_id;
    float combat_shaping_scale;
    float room_shaping_scale;
    HumanLimitsConfig cfg;
    SimEnvState*    envs;
    EnvWeapons*     weapons;
    VisualSnapshot* vis_rings;
};

// Compute clean per-step shaped + terminal RL rewards for both players (zero-sum symmetric)
static inline void compute_step_rewards(
    const SimEnvState& env, int max_steps,
    float prev_prog_x,
    float combat_scale, float room_scale,
    float& r0, float& r1, uint8_t& done
) {
    r0 = 0.0f;
    r1 = 0.0f;
    done = 0;

    if (env.finished) {
        done = 1;
        if (env.winner == 1)      { r0 += 10.0f; r1 -= 10.0f; }
        else if (env.winner == 2) { r0 -= 10.0f; r1 += 10.0f; }
    } else if (max_steps > 0 && env.frame_count >= max_steps) {
        done = 1;
        if (env.room_idx != nh_map_sd_room(env.map_id)) {
            float prog = nh_room_progress(env.map_id, env.room_idx) * 1.5f;
            r0 += prog;
            r1 -= prog;
        }
    }

    if (room_scale > 0.0f && env.ev_room_delta != 0) {
        float dr = (2.0f * room_scale) * (float)env.ev_room_delta;
        r0 += dr;
        r1 -= dr;
    }

    if (combat_scale > 0.0f) {
        if (env.ev_killed_opp[0])   { float rk = 0.6f * combat_scale;  r0 += rk; r1 -= rk; }
        if (env.ev_killed_opp[1])   { float rk = 0.6f * combat_scale;  r0 -= rk; r1 += rk; }
        if (env.ev_disarmed_opp[0]) { float rd = 0.15f * combat_scale; r0 += rd; r1 -= rd; }
        if (env.ev_disarmed_opp[1]) { float rd = 0.15f * combat_scale; r0 -= rd; r1 += rd; }

        if (env.ev_room_delta == 0 && !env.finished && env.right_of_way != 0) {
            int lead_pi = env.right_of_way - 1;
            if (env.p[lead_pi].alive) {
                float dx = (env.p[lead_pi].x - prev_prog_x) * (lead_pi == 0 ? 1.0f : -1.0f);
                float dp = nh_clamp(dx, -6.0f, 6.0f) * (0.002f * combat_scale);
                if (lead_pi == 0) { r0 += dp; r1 -= dp; }
                else              { r0 -= dp; r1 += dp; }
            }
        }
    }
}

NH_API int nh_sizeof_env() { return (int)sizeof(SimEnvState); }
NH_API int nh_obs_actor_dim() { return OBS_ACTOR_DIM; }
NH_API int nh_obs_critic_dim() { return OBS_CRITIC_DIM; }

NH_API void* nh_cpu_create(int num_envs, int start_mode, int max_steps, const HumanLimitsConfig* cfg) {
    ensure_spatial_grids_built();
    CpuBatchHandle* h = new CpuBatchHandle();
    h->num_envs = num_envs;
    h->start_mode = start_mode;
    h->max_steps = max_steps;
    h->map_id = MAP_CASTLE;
    h->combat_shaping_scale = 1.0f;
    h->room_shaping_scale = 1.0f;
    h->cfg = cfg ? *cfg : default_human_limits();
    h->envs = new SimEnvState[num_envs];
    h->weapons = new EnvWeapons[num_envs];
    h->vis_rings = new VisualSnapshot[(size_t)VIS_RING_LEN * (size_t)num_envs];
    memset(h->envs, 0, sizeof(SimEnvState) * (size_t)num_envs);
    memset(h->weapons, 0, sizeof(EnvWeapons) * (size_t)num_envs);
    memset(h->vis_rings, 0, sizeof(VisualSnapshot) * (size_t)VIS_RING_LEN * (size_t)num_envs);
    return (void*)h;
}

NH_API void nh_cpu_destroy(void* handle) {
    if (!handle) return;
    CpuBatchHandle* h = (CpuBatchHandle*)handle;
    delete[] h->envs;
    delete[] h->weapons;
    delete[] h->vis_rings;
    delete h;
}

NH_API void nh_cpu_set_limits(void* handle, const HumanLimitsConfig* cfg) {
    CpuBatchHandle* h = (CpuBatchHandle*)handle;
    if (cfg) h->cfg = *cfg;
}

NH_API void nh_cpu_set_reward_scales(void* handle, float combat_scale, float room_scale) {
    CpuBatchHandle* h = (CpuBatchHandle*)handle;
    if (h) {
        h->combat_shaping_scale = combat_scale;
        h->room_shaping_scale = room_scale;
    }
}

NH_API void nh_cpu_set_map(void* handle, int map_id) {
    CpuBatchHandle* h = (CpuBatchHandle*)handle;
    if (h) {
        h->map_id = (map_id >= 0 && map_id < NUM_MAPS) ? (int8_t)map_id : MAP_CASTLE;
    }
}

NH_API void nh_cpu_reset_all(void* handle, uint32_t base_seed, float* actor_obs, float* critic_obs) {
    CpuBatchHandle* h = (CpuBatchHandle*)handle;
    const int n = h->num_envs;
    #pragma omp parallel for schedule(static) if(n >= 16)
    for (int i = 0; i < n; ++i) {
        reset_env(h->envs[i], h->weapons[i], h->vis_rings, i, n, base_seed + (uint32_t)i * 7919u + 1u, h->start_mode, h->cfg, h->map_id);
        if (actor_obs) {
            build_actor_obs(h->envs[i], h->vis_rings, i, n, 0, h->cfg, actor_obs + ((size_t)i * 2 + 0) * OBS_ACTOR_DIM);
            build_actor_obs(h->envs[i], h->vis_rings, i, n, 1, h->cfg, actor_obs + ((size_t)i * 2 + 1) * OBS_ACTOR_DIM);
        }
        if (critic_obs) {
            build_critic_obs(h->envs[i], h->weapons[i], 0, critic_obs + ((size_t)i * 2 + 0) * OBS_CRITIC_DIM);
            build_critic_obs(h->envs[i], h->weapons[i], 1, critic_obs + ((size_t)i * 2 + 1) * OBS_CRITIC_DIM);
        }
    }
}

NH_API void nh_cpu_step_batch(
    void* handle,
    const uint8_t* actions, // [num_envs, 2] raw 6-bit button masks
    int frame_skip,
    int auto_reset,
    float* actor_obs,       // [num_envs, 2, OBS_ACTOR_DIM]
    float* critic_obs,      // [num_envs, 2, OBS_CRITIC_DIM]
    float* rewards,         // [num_envs, 2]
    uint8_t* dones,         // [num_envs]
    int8_t* winners         // [num_envs] (optional)
) {
    CpuBatchHandle* h = (CpuBatchHandle*)handle;
    if (frame_skip < 1) frame_skip = 1;
    const int n = h->num_envs;
    const bool always_vis = (h->cfg.enabled != 0);
    const bool need_actor_obs = (actor_obs != nullptr);

    #pragma omp parallel for schedule(static) if(n >= 16)
    for (int i = 0; i < n; ++i) {
        SimEnvState& env = h->envs[i];
        EnvWeapons& weap = h->weapons[i];
        uint8_t a0 = actions[i * 2 + 0];
        uint8_t a1 = actions[i * 2 + 1];
        float tot_r0 = 0.0f, tot_r1 = 0.0f;
        uint8_t done = 0;
        int8_t win = 0;

        for (int s = 0; s < frame_skip; ++s) {
            float prev_x = (env.right_of_way == 1) ? env.p[0].x : ((env.right_of_way == 2) ? env.p[1].x : 0.0f);
            bool write_vis = always_vis || (need_actor_obs && s == frame_skip - 1);
            step_env(env, weap, h->vis_rings, i, n, a0, a1, h->cfg, write_vis);
            float r0, r1;
            uint8_t d;
            compute_step_rewards(env, h->max_steps, prev_x, h->combat_shaping_scale, h->room_shaping_scale, r0, r1, d);
            tot_r0 += r0;
            tot_r1 += r1;
            if (d) {
                done = 1;
                win = env.winner;
                if (auto_reset) {
                    uint32_t next_seed = nh_rand_u32(env.rng);
                    reset_env(env, weap, h->vis_rings, i, n, next_seed, h->start_mode, h->cfg, h->map_id);
                } else if (!write_vis && need_actor_obs) {
                    fill_visual_snapshot(env, weap, h->vis_rings[(size_t)env.vis_head * (size_t)n + (size_t)i]);
                }
                break;
            }
        }

        if (rewards) { rewards[i * 2 + 0] = tot_r0; rewards[i * 2 + 1] = tot_r1; }
        if (dones)   { dones[i] = done; }
        if (winners) { winners[i] = win; }
        if (actor_obs) {
            build_actor_obs(env, h->vis_rings, i, n, 0, h->cfg, actor_obs + ((size_t)i * 2 + 0) * OBS_ACTOR_DIM);
            build_actor_obs(env, h->vis_rings, i, n, 1, h->cfg, actor_obs + ((size_t)i * 2 + 1) * OBS_ACTOR_DIM);
        }
        if (critic_obs) {
            build_critic_obs(env, weap, 0, critic_obs + ((size_t)i * 2 + 0) * OBS_CRITIC_DIM);
            build_critic_obs(env, weap, 1, critic_obs + ((size_t)i * 2 + 1) * OBS_CRITIC_DIM);
        }
    }
}

// Export compact numeric snapshot [32 floats] for env `idx` (testing, parity & rendering!)
NH_API void nh_cpu_get_debug_state(void* handle, int idx, float* out32) {
    CpuBatchHandle* h = (CpuBatchHandle*)handle;
    const SimEnvState& e = h->envs[idx];
    out32[0]  = (float)e.frame_count;
    out32[1]  = (float)e.room_idx;
    out32[2]  = (float)e.right_of_way;
    out32[3]  = (float)e.winner;
    out32[4]  = e.cam_x;
    out32[5]  = e.cam_y;
    out32[6]  = (float)e.spawn_timer;
    out32[7]  = (float)e.nidhogg_awake;

    out32[8]  = (float)e.p[0].alive;
    out32[9]  = e.p[0].x;
    out32[10] = e.p[0].y;
    out32[11] = e.p[0].hspd;
    out32[12] = e.p[0].vspd;
    out32[13] = (float)e.p[0].state;
    out32[14] = (float)e.p[0].stance;
    out32[15] = (float)e.p[0].weap_type;
    out32[16] = (float)e.p[0].weap_visible;
    out32[17] = (float)e.p[0].facing_x_scale;
    out32[18] = (float)e.p[0].on_ground;
    out32[19] = e.p[0].frame;

    out32[20] = (float)e.p[1].alive;
    out32[21] = e.p[1].x;
    out32[22] = e.p[1].y;
    out32[23] = e.p[1].hspd;
    out32[24] = e.p[1].vspd;
    out32[25] = (float)e.p[1].state;
    out32[26] = (float)e.p[1].stance;
    out32[27] = (float)e.p[1].weap_type;
    out32[28] = (float)e.p[1].weap_visible;
    out32[29] = (float)e.p[1].facing_x_scale;
    out32[30] = (float)e.p[1].on_ground;
    out32[31] = e.p[1].frame;
}

// Direct raw state injection for live Nidhogg.exe parity tests!
NH_API void nh_cpu_set_player_pose(
    void* handle, int idx, int pi,
    float x, float y, float hspd, float vspd,
    int16_t state, int8_t stance, int8_t weap_type, int8_t facing, int8_t weap_vis
) {
    CpuBatchHandle* h = (CpuBatchHandle*)handle;
    PlayerData& p = h->envs[idx].p[pi];
    p.alive = 1;
    p.x = p.previous_x = p.flesh_prev_x = x;
    p.y = y;
    p.hspd = hspd;
    p.vspd = vspd;
    p.h_counter = p.v_counter = 0.0f;
    p.state = state;
    p.next_state = ST_NONE;
    p.stance = stance;
    p.weap_type = weap_type;
    p.facing_x_scale = facing;
    p.weap_xscale = p.weap_xscale_prev = facing;
    p.weap_visible = p.weap_visible_prev = weap_vis;
    p.on_ground = check_below(h->envs[idx], p.mask_sprite, p.x, p.y) ? 1 : 0;
    p.weap_x = p.weap_prev_x = lookup_weapon_x_pos(p);
    p.weap_y = p.weap_prev_y = lookup_weapon_y_pos(p);
    p.weapon_y_rel = p.weapon_y_rel_prev = gm_round(p.weap_y - p.y);
}

NH_API void nh_cpu_set_room(void* handle, int idx, int8_t room_idx, int8_t right_of_way) {
    CpuBatchHandle* h = (CpuBatchHandle*)handle;
    h->envs[idx].right_of_way = right_of_way;
    h->envs[idx].prev_right_of_way = right_of_way;
    enter_castle_room(h->envs[idx], h->weapons[idx], room_idx, false);
}

// Export active projectiles/pickups for visual replay renderer [MAX_FLYING*4 + MAX_DROPPED*3 + MAX_PICKUPS*3]
NH_API void nh_cpu_get_weapons_state(void* handle, int idx, float* out_buf) {
    CpuBatchHandle* h = (CpuBatchHandle*)handle;
    const EnvWeapons& w = h->weapons[idx];
    int k = 0;
    for (int i = 0; i < MAX_FLYING; ++i) {
        out_buf[k++] = (float)w.flying[i].active;
        out_buf[k++] = w.flying[i].x;
        out_buf[k++] = w.flying[i].y;
        out_buf[k++] = w.flying[i].angle;
    }
    for (int i = 0; i < MAX_DROPPED; ++i) {
        out_buf[k++] = (float)w.dropped[i].active;
        out_buf[k++] = w.dropped[i].x;
        out_buf[k++] = w.dropped[i].y;
    }
    for (int i = 0; i < MAX_PICKUPS; ++i) {
        out_buf[k++] = (float)w.pickups[i].active;
        out_buf[k++] = w.pickups[i].x;
        out_buf[k++] = w.pickups[i].y;
    }
}
