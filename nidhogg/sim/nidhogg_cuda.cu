// FastNidhoggSim - Ultra-Fast Batched CUDA Simulator (RocketSim-style GPU engine).
// Architecture optimizations (100% bit-exact parity):
//   1. Hot/cold state split: SimEnvState (484 B, 100% L2-resident), external cold EnvWeapons,
//      external Coalesced SoA VisualSnapshot ring (32x fewer L1 cache lines per warp!).
//   2. 16px X-strip __constant__ spatial bitmasks + 1-row bitmask horizontal collision_line.
//   3. Two-kernel split: k_step_physics (56 regs, SM-adaptive block sizing for 188-SM Blackwell,
//      native raw OR factored GPU action decode with zero Python/PyTorch kernel overhead) followed
//      by k_build_obs_coalesced (2-half 96+88 / 96+48 zero-bank-conflict warp transpose ->
//      8 warps/SM, 100% coalesced 128B DRAM stores, fp32 OR direct packed bf16x2 output!).
#include "nidhogg_core.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdio.h>

#ifdef _WIN32
#define NH_API extern "C" __declspec(dllexport)
#else
#define NH_API extern "C" __attribute__((visibility("default")))
#endif

using namespace nh;

struct CudaBatchHandle {
    int num_envs;
    int start_mode;
    int max_steps;
    int8_t map_id;
    int sm_count;
    int step_threads;
    float combat_shaping_scale;
    float room_shaping_scale;
    HumanLimitsConfig cfg;
    SimEnvState* d_envs;
    EnvWeapons*  d_weapons;
    uint32_t*    d_vis_soa; // [VIS_RING_LEN * VIS_SOA_WORDS * num_envs] coalesced SoA!
    float*       d_debug32;
};

__device__ inline void compute_step_rewards_dev(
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

__device__ __forceinline__ uint8_t decode_factored_p0(const int64_t* __restrict__ a4) {
    int64_t h = a4[0], v = a4[1], j = a4[2], a = a4[3];
    uint32_t m = 0;
    if (h == 1) m |= (1u << BTN_LEFT);
    else if (h == 2) m |= (1u << BTN_RIGHT);
    if (v == 1) m |= (1u << BTN_UP);
    else if (v == 2) m |= (1u << BTN_DOWN);
    if (j == 1) m |= (1u << BTN_JUMP);
    if (a == 1) m |= (1u << BTN_ATTACK);
    return (uint8_t)m;
}

__device__ __forceinline__ uint8_t decode_factored_p1(const int64_t* __restrict__ a4) {
    int64_t h = a4[0], v = a4[1], j = a4[2], a = a4[3];
    uint32_t m = 0;
    if (h == 1) m |= (1u << BTN_RIGHT);
    else if (h == 2) m |= (1u << BTN_LEFT);
    if (v == 1) m |= (1u << BTN_UP);
    else if (v == 2) m |= (1u << BTN_DOWN);
    if (j == 1) m |= (1u << BTN_JUMP);
    if (a == 1) m |= (1u << BTN_ATTACK);
    return (uint8_t)m;
}

// -----------------------------------------------------------------------------
// Kernel 1: Physics Reset (no obs bloat!)
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(128)
void k_reset_physics(
    SimEnvState* __restrict__ envs,
    EnvWeapons*  __restrict__ weapons,
    uint32_t*    __restrict__ vis_soa,
    int num_envs,
    uint32_t base_seed,
    int start_mode,
    int8_t map_id,
    HumanLimitsConfig cfg
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_envs) return;
    reset_env(envs[i], weapons[i], (void*)vis_soa, i, num_envs, base_seed + (uint32_t)i * 7919u + 1u, start_mode, cfg, map_id);
}

// -----------------------------------------------------------------------------
// Kernel 2: Pure Physics + Human Neuro-Motor Step (56 regs, coalesced SoA vis ring!)
// Supports both raw [N, 2] uint8 masks AND native factored [N, 2, 4] int64 RL actions!
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(128)
void k_step_physics(
    SimEnvState*   __restrict__ envs,
    EnvWeapons*    __restrict__ weapons,
    uint32_t*      __restrict__ vis_soa,
    int num_envs,
    int start_mode,
    int max_steps,
    int8_t map_id,
    HumanLimitsConfig cfg,
    const void*    __restrict__ actions_ptr,
    int actions_factored,
    int frame_skip,
    int auto_reset,
    int need_actor_obs,
    float combat_scale,
    float room_scale,
    float*         __restrict__ rewards,
    uint8_t*       __restrict__ dones,
    int8_t*        __restrict__ winners
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_envs) return;

    SimEnvState& env = envs[i];
    EnvWeapons& weap = weapons[i];
    uint8_t a0, a1;
    if (actions_factored) {
        const int64_t* fa = reinterpret_cast<const int64_t*>(actions_ptr) + (size_t)i * 8;
        a0 = decode_factored_p0(fa);
        a1 = decode_factored_p1(fa + 4);
    } else {
        uchar2 act2 = reinterpret_cast<const uchar2*>(actions_ptr)[i];
        a0 = act2.x;
        a1 = act2.y;
    }

    float tot_r0 = 0.0f, tot_r1 = 0.0f;
    uint8_t done = 0;
    int8_t win = 0;

    bool always_vis = (cfg.enabled != 0);
    for (int s = 0; s < frame_skip; ++s) {
        float prev_x = (env.right_of_way == 1) ? env.p[0].x : ((env.right_of_way == 2) ? env.p[1].x : 0.0f);
        bool write_vis = always_vis || (need_actor_obs != 0 && s == frame_skip - 1);
        step_env(env, weap, (void*)vis_soa, i, num_envs, a0, a1, cfg, write_vis);
        float r0, r1;
        uint8_t d;
        compute_step_rewards_dev(env, max_steps, prev_x, combat_scale, room_scale, r0, r1, d);
        tot_r0 += r0;
        tot_r1 += r1;
        if (d) {
            done = 1;
            win = env.winner;
            if (auto_reset) {
                uint32_t next_seed = nh_rand_u32(env.rng);
                reset_env(env, weap, (void*)vis_soa, i, num_envs, next_seed, start_mode, cfg, map_id);
            } else if (!write_vis && need_actor_obs != 0) {
                write_vis_soa(env, weap, vis_soa, env.vis_head, i, num_envs);
            }
            break;
        }
    }

    if (rewards) {
        reinterpret_cast<float2*>(rewards)[i] = make_float2(tot_r0, tot_r1);
    }
    if (dones)   { dones[i] = done; }
    if (winners) { winners[i] = win; }
}

// -----------------------------------------------------------------------------
// Kernel 3: 2-Half (96+88 / 96+48) Zero-Bank-Conflict Coalesced Warp-Transpose Obs Builder!
// Supports OutBF16=false (fp32, 100% bit-exact) AND OutBF16=true (packed bf16x2 -> 2x less DRAM!)
// -----------------------------------------------------------------------------
static constexpr int OBS_HALF_STRIDE = 97; // >= 96, odd -> gcd(97, 32) == 1 -> 0 bank conflicts!

template<bool OutBF16>
__device__ __forceinline__ void flush_obs_96(
    void* __restrict__ out_base, int dim,
    const float smem[32][OBS_HALF_STRIDE], int base_env, int n_valid, int pi, int lane
) {
    if constexpr (OutBF16) {
        __nv_bfloat162* base2 = reinterpret_cast<__nv_bfloat162*>(out_base);
        const int dim2 = dim >> 1; // 92 (actor) or 72 (critic)
        for (int e = 0; e < n_valid; ++e) {
            __nv_bfloat162* __restrict__ dst = base2 + ((size_t)(base_env + e) * 2 + (size_t)pi) * (size_t)dim2;
            const float* __restrict__ src = &smem[e][0];
            // 48 pairs = 96 bf16 values: 1 full 128B warp store (64 vals) + 1 half store (32 vals)!
            int c0 = lane * 2;
            dst[lane] = __floats2bfloat162_rn(src[c0], src[c0 + 1]);
            if (lane < 16) {
                int c1 = (lane + 32) * 2;
                dst[lane + 32] = __floats2bfloat162_rn(src[c1], src[c1 + 1]);
            }
        }
    } else {
        float* basef = reinterpret_cast<float*>(out_base);
        for (int e = 0; e < n_valid; ++e) {
            float* __restrict__ dst = basef + ((size_t)(base_env + e) * 2 + (size_t)pi) * (size_t)dim;
            const float* __restrict__ src = &smem[e][0];
            dst[lane]      = src[lane];
            dst[lane + 32] = src[lane + 32];
            dst[lane + 64] = src[lane + 64];
        }
    }
}

template<bool OutBF16>
__device__ __forceinline__ void flush_obs_tail(
    void* __restrict__ out_base, int dim, int offset, int len,
    const float smem[32][OBS_HALF_STRIDE], int base_env, int n_valid, int pi, int lane
) {
    if constexpr (OutBF16) {
        __nv_bfloat162* base2 = reinterpret_cast<__nv_bfloat162*>(out_base);
        const int dim2 = dim >> 1;
        const int off2 = offset >> 1;
        const int len2 = len >> 1; // 44 (actor) or 24 (critic)
        for (int e = 0; e < n_valid; ++e) {
            __nv_bfloat162* __restrict__ dst = base2 + ((size_t)(base_env + e) * 2 + (size_t)pi) * (size_t)dim2 + off2;
            const float* __restrict__ src = &smem[e][0];
            if (lane < len2) {
                int c0 = lane * 2;
                dst[lane] = __floats2bfloat162_rn(src[c0], src[c0 + 1]);
            }
            int p1 = lane + 32;
            if (p1 < len2) {
                int c1 = p1 * 2;
                dst[p1] = __floats2bfloat162_rn(src[c1], src[c1 + 1]);
            }
        }
    } else {
        float* basef = reinterpret_cast<float*>(out_base);
        for (int e = 0; e < n_valid; ++e) {
            float* __restrict__ dst = basef + ((size_t)(base_env + e) * 2 + (size_t)pi) * (size_t)dim + offset;
            const float* __restrict__ src = &smem[e][0];
            dst[lane] = src[lane];
            if (lane + 32 < len) dst[lane + 32] = src[lane + 32];
            if (lane + 64 < len) dst[lane + 64] = src[lane + 64];
        }
    }
}

template<bool OutBF16>
__global__ __launch_bounds__(64, 4)
void k_build_obs_coalesced(
    const SimEnvState* __restrict__ envs,
    const EnvWeapons*  __restrict__ weapons,
    const uint32_t*    __restrict__ vis_soa,
    int num_envs,
    HumanLimitsConfig cfg,
    void*              __restrict__ actor_obs,
    void*              __restrict__ critic_obs
) {
    __shared__ float smem[2][32][OBS_HALF_STRIDE];
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int base    = (blockIdx.x * 2 + warp_id) * 32;
    const int i       = base + lane;
    int n_valid       = num_envs - base;
    if (n_valid > 32) n_valid = 32;
    if (n_valid <= 0) return;

    float (*wsmem)[OBS_HALF_STRIDE] = smem[warp_id];

    if (actor_obs) {
        for (int pi = 0; pi < 2; ++pi) {
            int slot = 0;
            int8_t room_idx = 0;
            float cam_x = 0.0f, cam_y = 0.0f;
            float me_x = 0.0f, me_y = 0.0f;
            bool op_vis = false;
            float op_x = 0.0f, op_y = 0.0f;
            if (i < num_envs) {
                int delay = get_actor_vis_delay(envs[i], pi, cfg);
                slot = (envs[i].vis_head - delay) & (VIS_RING_LEN - 1);
                build_actor_obs_half0_soa(envs[i], vis_soa, slot, i, num_envs, delay, pi, cfg,
                                          &wsmem[lane][0], room_idx, cam_x, cam_y, me_x, me_y, op_vis, op_x, op_y);
            }
            __syncwarp();
            flush_obs_96<OutBF16>(actor_obs, OBS_ACTOR_DIM, wsmem, base, n_valid, pi, lane);
            __syncwarp();

            if (i < num_envs) {
                build_actor_obs_half1_soa(envs[i], vis_soa, slot, i, num_envs, room_idx, me_x, me_y, pi, &wsmem[lane][0]);
            }
            __syncwarp();
            flush_obs_tail<OutBF16>(actor_obs, OBS_ACTOR_DIM, 96, 88, wsmem, base, n_valid, pi, lane);
            __syncwarp();

            if (i < num_envs) {
                build_actor_obs_v2_terrain(envs[i], room_idx, cam_x, cam_y, me_x, me_y, op_vis, op_x, op_y, pi, &wsmem[lane][0]);
            }
            __syncwarp();
            flush_obs_tail<OutBF16>(actor_obs, OBS_ACTOR_DIM, 184, 32, wsmem, base, n_valid, pi, lane);
            __syncwarp();
        }
    }

    if (critic_obs) {
        for (int pi = 0; pi < 2; ++pi) {
            if (i < num_envs) {
                build_critic_obs_half0(envs[i], pi, &wsmem[lane][0]);
            }
            __syncwarp();
            flush_obs_96<OutBF16>(critic_obs, OBS_CRITIC_DIM, wsmem, base, n_valid, pi, lane);
            __syncwarp();

            if (i < num_envs) {
                build_critic_obs_half1(envs[i], weapons[i], pi, &wsmem[lane][0]);
            }
            __syncwarp();
            flush_obs_tail<OutBF16>(critic_obs, OBS_CRITIC_DIM, 96, 48, wsmem, base, n_valid, pi, lane);
            __syncwarp();
        }
    }
}

__global__ void k_get_debug_state(const SimEnvState* envs, int idx, float* out32) {
    if (threadIdx.x != 0) return;
    const SimEnvState& e = envs[idx];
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

static inline void launch_obs_kernel(
    CudaBatchHandle* h, uint64_t d_actor_obs_ptr, uint64_t d_critic_obs_ptr, int obs_bf16, cudaStream_t stream
) {
    if (!d_actor_obs_ptr && !d_critic_obs_ptr) return;
    int obs_blocks = (h->num_envs + 63) / 64;
    if (obs_bf16) {
        k_build_obs_coalesced<true><<<obs_blocks, 64, 0, stream>>>(
            h->d_envs, h->d_weapons, h->d_vis_soa,
            h->num_envs, h->cfg,
            (void*)d_actor_obs_ptr, (void*)d_critic_obs_ptr
        );
    } else {
        k_build_obs_coalesced<false><<<obs_blocks, 64, 0, stream>>>(
            h->d_envs, h->d_weapons, h->d_vis_soa,
            h->num_envs, h->cfg,
            (void*)d_actor_obs_ptr, (void*)d_critic_obs_ptr
        );
    }
}

NH_API int nh_cuda_sizeof_env() { return (int)sizeof(SimEnvState); }
NH_API int nh_cuda_obs_actor_dim() { return OBS_ACTOR_DIM; }
NH_API int nh_cuda_obs_critic_dim() { return OBS_CRITIC_DIM; }

NH_API void* nh_cuda_create(int num_envs, int start_mode, int max_steps, const HumanLimitsConfig* cfg) {
    cudaError_t err = upload_castle_assets_to_device();
    if (err != cudaSuccess) {
        fprintf(stderr, "[FastNidhoggSim] upload_castle_assets_to_device failed: %s\n", cudaGetErrorString(err));
        return nullptr;
    }
    err = upload_spatial_grids_to_device();
    if (err != cudaSuccess) {
        fprintf(stderr, "[FastNidhoggSim] upload_spatial_grids_to_device failed: %s\n", cudaGetErrorString(err));
        return nullptr;
    }

    cudaFuncSetAttribute(k_build_obs_coalesced<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(k_build_obs_coalesced<true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);

    int dev = 0, sm_count = 56;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);

    // SM-adaptive physics block size: ensures zero idle SMs even on 188-SM RTX PRO 6000!
    int step_threads = 128;
    if ((num_envs + 127) / 128 < sm_count * 2) {
        step_threads = ((num_envs + 63) / 64 >= sm_count) ? 64 : 32;
    }

    CudaBatchHandle* h = new CudaBatchHandle();
    h->num_envs = num_envs;
    h->start_mode = start_mode;
    h->max_steps = max_steps;
    h->map_id = MAP_CASTLE;
    h->sm_count = sm_count;
    h->step_threads = step_threads;
    h->combat_shaping_scale = 1.0f;
    h->room_shaping_scale = 1.0f;
    h->cfg = cfg ? *cfg : default_human_limits();
    h->d_envs = nullptr;
    h->d_weapons = nullptr;
    h->d_vis_soa = nullptr;
    h->d_debug32 = nullptr;

    size_t env_bytes  = sizeof(SimEnvState) * (size_t)num_envs;
    size_t weap_bytes = sizeof(EnvWeapons) * (size_t)num_envs;
    size_t vis_bytes  = sizeof(uint32_t) * (size_t)VIS_RING_LEN * (size_t)VIS_SOA_WORDS * (size_t)num_envs;

    if (cudaMalloc(&h->d_envs, env_bytes) != cudaSuccess ||
        cudaMalloc(&h->d_weapons, weap_bytes) != cudaSuccess ||
        cudaMalloc(&h->d_vis_soa, vis_bytes) != cudaSuccess ||
        cudaMalloc(&h->d_debug32, sizeof(float) * 32) != cudaSuccess) {
        fprintf(stderr, "[FastNidhoggSim] cudaMalloc failed for num_envs=%d\n", num_envs);
        if (h->d_envs) cudaFree(h->d_envs);
        if (h->d_weapons) cudaFree(h->d_weapons);
        if (h->d_vis_soa) cudaFree(h->d_vis_soa);
        if (h->d_debug32) cudaFree(h->d_debug32);
        delete h;
        return nullptr;
    }

    cudaMemset(h->d_envs, 0, env_bytes);
    cudaMemset(h->d_weapons, 0, weap_bytes);
    cudaMemset(h->d_vis_soa, 0, vis_bytes);
    return (void*)h;
}

NH_API void nh_cuda_destroy(void* handle) {
    if (!handle) return;
    CudaBatchHandle* h = (CudaBatchHandle*)handle;
    if (h->d_envs) cudaFree(h->d_envs);
    if (h->d_weapons) cudaFree(h->d_weapons);
    if (h->d_vis_soa) cudaFree(h->d_vis_soa);
    if (h->d_debug32) cudaFree(h->d_debug32);
    delete h;
}

NH_API void nh_cuda_set_limits(void* handle, const HumanLimitsConfig* cfg) {
    CudaBatchHandle* h = (CudaBatchHandle*)handle;
    if (cfg) h->cfg = *cfg;
}

NH_API void nh_cuda_set_reward_scales(void* handle, float combat_scale, float room_scale) {
    CudaBatchHandle* h = (CudaBatchHandle*)handle;
    if (h) {
        h->combat_shaping_scale = combat_scale;
        h->room_shaping_scale = room_scale;
    }
}

NH_API void nh_cuda_set_map(void* handle, int map_id) {
    CudaBatchHandle* h = (CudaBatchHandle*)handle;
    if (h) {
        h->map_id = (map_id >= 0 && map_id < NUM_MAPS) ? (int8_t)map_id : MAP_CASTLE;
    }
}

NH_API int nh_cuda_reset_all_ex(
    void* handle, uint32_t base_seed,
    uint64_t d_actor_obs_ptr, uint64_t d_critic_obs_ptr, int obs_bf16, uint64_t stream_ptr
) {
    CudaBatchHandle* h = (CudaBatchHandle*)handle;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    int threads = h->step_threads;
    int blocks = (h->num_envs + threads - 1) / threads;
    k_reset_physics<<<blocks, threads, 0, stream>>>(
        h->d_envs, h->d_weapons, h->d_vis_soa,
        h->num_envs, base_seed, h->start_mode, h->map_id, h->cfg
    );
    launch_obs_kernel(h, d_actor_obs_ptr, d_critic_obs_ptr, obs_bf16, stream);
    return (int)cudaGetLastError();
}

NH_API int nh_cuda_reset_all(
    void* handle, uint32_t base_seed,
    uint64_t d_actor_obs_ptr, uint64_t d_critic_obs_ptr
) {
    return nh_cuda_reset_all_ex(handle, base_seed, d_actor_obs_ptr, d_critic_obs_ptr, 0, 0);
}

NH_API int nh_cuda_step_batch_ex(
    void* handle,
    uint64_t d_actions_ptr,    // GPU uint8 [N, 2] (factored=0) OR int64 [N, 2, 4] (factored=1)
    int actions_factored,
    int frame_skip,
    int auto_reset,
    int obs_bf16,              // 0 = float32, 1 = direct packed bfloat16x2!
    uint64_t d_actor_obs_ptr,
    uint64_t d_critic_obs_ptr,
    uint64_t d_rewards_ptr,
    uint64_t d_dones_ptr,
    uint64_t d_winners_ptr,
    uint64_t stream_ptr
) {
    CudaBatchHandle* h = (CudaBatchHandle*)handle;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    if (frame_skip < 1) frame_skip = 1;
    int threads = h->step_threads;
    int blocks = (h->num_envs + threads - 1) / threads;
    k_step_physics<<<blocks, threads, 0, stream>>>(
        h->d_envs, h->d_weapons, h->d_vis_soa,
        h->num_envs, h->start_mode, h->max_steps, h->map_id, h->cfg,
        (const void*)d_actions_ptr, actions_factored, frame_skip, auto_reset,
        (d_actor_obs_ptr != 0) ? 1 : 0,
        h->combat_shaping_scale, h->room_shaping_scale,
        (float*)d_rewards_ptr, (uint8_t*)d_dones_ptr, (int8_t*)d_winners_ptr
    );
    launch_obs_kernel(h, d_actor_obs_ptr, d_critic_obs_ptr, obs_bf16, stream);
    return (int)cudaGetLastError();
}

NH_API int nh_cuda_step_batch(
    void* handle,
    uint64_t d_actions_ptr,
    int frame_skip,
    int auto_reset,
    uint64_t d_actor_obs_ptr,
    uint64_t d_critic_obs_ptr,
    uint64_t d_rewards_ptr,
    uint64_t d_dones_ptr,
    uint64_t d_winners_ptr
) {
    return nh_cuda_step_batch_ex(
        handle, d_actions_ptr, 0, frame_skip, auto_reset, 0,
        d_actor_obs_ptr, d_critic_obs_ptr, d_rewards_ptr, d_dones_ptr, d_winners_ptr, 0
    );
}

NH_API int nh_cuda_sync() {
    return (int)cudaDeviceSynchronize();
}

NH_API void nh_cuda_get_debug_state(void* handle, int idx, float* host_out32) {
    CudaBatchHandle* h = (CudaBatchHandle*)handle;
    k_get_debug_state<<<1, 1>>>(h->d_envs, idx, h->d_debug32);
    cudaMemcpy(host_out32, h->d_debug32, sizeof(float) * 32, cudaMemcpyDeviceToHost);
}
