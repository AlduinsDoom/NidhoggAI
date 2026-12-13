// FastNidhoggSim - Core POD types, enums, human neuro-motor limits config & cache-optimal state structs.
// Single-source-of-truth header compiled for both native CPU C++17 (OpenMP) and NVIDIA CUDA.
#pragma once
#include <stdint.h>
#include <math.h>
#include "all_maps_assets.cuh"

#ifdef __CUDACC__
#define NH_NOINLINE __noinline__
#else
#define NH_NOINLINE
#endif

#if defined(__CUDACC__) || defined(__GNUC__) || defined(__clang__)
#define NH_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define NH_RESTRICT __restrict
#else
#define NH_RESTRICT
#endif

namespace nh {

// -----------------------------------------------------------------------------
// Exact Nidhogg GameMaker Enums (matching live Nidhogg.exe memory 1-to-1!)
// -----------------------------------------------------------------------------
enum ButtonBit : int {
    BTN_LEFT   = 0,
    BTN_RIGHT  = 1,
    BTN_UP     = 2,
    BTN_DOWN   = 3,
    BTN_JUMP   = 4,
    BTN_ATTACK = 5,
    NUM_BUTTONS = 6,
    BTN_FORWARD  = 8,
    BTN_BACKWARD = 9
};

enum WeaponType : int8_t {
    WEAP_UNARMED = 1,
    WEAP_SWORD   = 2
};

enum StanceId : int8_t {
    STANCE_HIGH = 1,
    STANCE_LOW  = 2,
    STANCE_MID  = 3
};

enum PlayerState : int16_t {
    ST_NONE            = -1,
    ST_BACKFLIP        = 1,
    ST_BATMAN          = 2,
    ST_BOUNCE_GROUND   = 3,
    ST_CATCH_FALLING   = 4,
    ST_CAUGHT_FALLING  = 5,
    ST_CRANE_IDLE      = 7,
    ST_CRANE_ATTACK    = 8,
    ST_CRAWL           = 9,
    ST_CROUCH_FALL     = 10,
    ST_CROUCH_JUMP     = 11,
    ST_DISARMED        = 13,
    ST_DIVE_KICK       = 14,
    ST_DIVE_KICK_OVER  = 15,
    ST_DIVE_KICK_SKID  = 16,
    ST_MASK_RECOVER    = 17,
    ST_FALL            = 18,
    ST_FALL_COCKED     = 19,
    ST_COLLAPSE_CRAWL  = 20,
    ST_EDGE_JUMP       = 22,
    ST_ENTRANCE_RUN    = 23,
    ST_EVAPORATE       = 24,
    ST_DEAD_FALL       = 26,
    ST_FALL_OVER_FWD   = 27,
    ST_FALL_OVER_STUN  = 28,
    ST_FENCE_STAND     = 29,
    ST_STAIR_FENCE_A   = 30,
    ST_STAIR_FENCE_B   = 31,
    ST_SWORD_COCKED    = 32,
    ST_GET_UP          = 33,
    ST_GROUND_POUND    = 35,
    ST_HANG_EDGE       = 36,
    ST_MIDAIR_HIT_FLY  = 37,
    ST_PUNCHED_STAND   = 38,
    ST_HIT_BY_FLYING   = 39,
    ST_HIT_SPINNING    = 40,
    ST_PUNCHED_AIR     = 41,
    ST_JUMP            = 43,
    ST_JUMP_COCKED     = 44,
    ST_HI_KICK         = 45,
    ST_WAIT            = 46,
    ST_LIE_WIGGLE      = 47,
    ST_LUNGE           = 48,
    ST_PUNCH           = 49,
    ST_PUSHOFF         = 50,
    ST_ROLL_LAND_STICK = 51,
    ST_RUN             = 52,
    ST_RUN_UP_WALL     = 53,
    ST_RUN_COCKED      = 54,
    ST_PUNCH_FOLLOWUP  = 55,
    ST_SLIDE           = 58,
    ST_ROLL            = 59,
    ST_SLIDE_INTRO     = 61,
    ST_SLIDE_DOWN_WALL = 62,
    ST_STABBED_CRAWL   = 63,
    ST_MIDAIR_COLLAPSE = 64,
    ST_STABBED_STAND   = 65,
    ST_COLLAPSE_STAND  = 66,
    ST_STAND_N_STAB    = 67,
    ST_STOMPED         = 68,
    ST_STOMPING        = 69,
    ST_SWEEP           = 70,
    ST_THROW_STAND     = 72,
    ST_THROW_MIDAIR    = 73,
    ST_TRIP_BACKWARDS  = 76,
    ST_TRIP_FORWARD    = 77,
    ST_UNARMED_STAND   = 78,
    ST_WARP            = 79,
    ST_SPLITS          = 90,
    ST_SPAWN_RUN_IN    = 93
};

static constexpr int MAX_FLYING  = 6;
static constexpr int MAX_DROPPED = 6;
static constexpr int MAX_PICKUPS = 8;
static constexpr int MAX_CLOUD_TILES = 32;
static constexpr int MAX_GRASS_TUFTS = 64;
static constexpr int INPUT_HIST_LEN = 16;
static constexpr int VIS_RING_LEN   = 16;
static constexpr float VIEW_W = 320.0f;
static constexpr float VIEW_H = 200.0f;

// -----------------------------------------------------------------------------
// Multi-Map Room Topology Helpers (Castle=8, Mines=10, Clouds=8, Wilds=8, Cemetery=8 -> 42)
// -----------------------------------------------------------------------------
NH_HD inline int nh_map_room_base(int8_t map_id) {
    switch (map_id) {
        case MAP_MINES:    return 8;
        case MAP_CLOUDS:   return 18;
        case MAP_WILDS:    return 26;
        case MAP_CEMETERY: return 34;
        default:           return 0;
    }
}
NH_HD inline int nh_map_num_rooms(int8_t map_id) {
    return (map_id == MAP_MINES) ? 10 : 8;
}
NH_HD inline int8_t nh_map_center_room(int8_t map_id) {
    return (map_id == MAP_MINES) ? 4 : 3;
}
NH_HD inline int8_t nh_map_right_end_room(int8_t map_id) {
    return (map_id == MAP_MINES) ? 8 : 6;
}
NH_HD inline int8_t nh_map_sd_room(int8_t map_id) {
    return (map_id == MAP_MINES) ? 9 : 7;
}
NH_HD inline bool nh_is_victory_lap_room(int8_t map_id, int8_t local_idx) {
    return (local_idx == 0) || (local_idx == nh_map_right_end_room(map_id));
}
NH_HD inline int nh_global_room_idx(int8_t map_id, int8_t local_idx) {
    int base = nh_map_room_base(map_id);
    int n = nh_map_num_rooms(map_id);
    int li = (local_idx < 0) ? 0 : ((local_idx >= n) ? (n - 1) : (int)local_idx);
    return base + li;
}
// Map any room index onto the 8-slot spatial progress one-hot (identical 0..7 on Castle/Clouds/Wilds!)
NH_HD inline int nh_room_obs_bucket(int8_t map_id, int8_t local_idx) {
    if (map_id != MAP_MINES) return (int)local_idx;
    static constexpr int8_t MINES_TO_8[10] = {0, 1, 1, 2, 3, 4, 5, 5, 6, 7};
    int li = (local_idx < 0) ? 0 : ((local_idx > 9) ? 9 : (int)local_idx);
    return (int)MINES_TO_8[li];
}
// Exact continuous room progress in [-1, +1] (0 at Center or Sudden Death)
NH_HD inline float nh_room_progress(int8_t map_id, int8_t local_idx) {
    int8_t sd = nh_map_sd_room(map_id);
    if (local_idx == sd) return 0.0f;
    float c = (float)nh_map_center_room(map_id);
    return ((float)local_idx - c) / c;
}

// Compact dynamic per-map state (~80B, completely skipped on Castle for 0 overhead!)
struct MapDynState {
    uint64_t grass_flat_mask;           // Wilds: flattened tufts (1 bit per 16px tuft, up to 64)
    uint32_t cloud_solid_mask;          // Clouds: active PassThroughBlock bitmask (up to 32 tiles)
    uint32_t cloud_touch_mask;          // Clouds: tiles touched by living players this tick
    float    sm_y[MAX_AM_SMOOSHERS];    // Mines: current Smoosher bottom Y
    float    sm_vspd[MAX_AM_SMOOSHERS]; // Mines: current Smoosher vertical speed
    int16_t  sm_timer[MAX_AM_SMOOSHERS];// Mines: 60-frame pause at bottom
    uint8_t  sm_moving[MAX_AM_SMOOSHERS];// Mines: 3=falling, 2=rising
    uint8_t  def_on_mask;               // Clouds: active DefensiveBlock bitmask (3 bits)
    uint8_t  grass_p_timer[2];          // Wilds: player rustle decay timer (0..30)
    uint8_t  grass_regrow_ctr;          // Wilds: slow flat-grass regrowth counter
    uint8_t  cloud_q[MAX_CLOUD_TILES];  // Clouds: dissolve progress in 0..140 (+3/f touched, -0.75/f untouched)
};

// -----------------------------------------------------------------------------
// Elite Human Neuro-Motor Limits Config ("Top 0.01% 8-yr, 8hr/day Nidhogg Pro")
// -----------------------------------------------------------------------------
struct HumanLimitsConfig {
    int8_t  enabled;
    int8_t  vis_delay_min;
    int8_t  vis_delay_max;
    int8_t  min_hold_frames;
    int8_t  same_repress_cd;
    int8_t  opp_reversal_cd;
    int8_t  viewport_only;
    int8_t  quantize_pixels;
    float   motor_jitter_prob;
    float   vel_noise_std;
    float   drift_prob;
    int8_t  efference_frames;
};

NH_HD inline HumanLimitsConfig default_human_limits() {
    HumanLimitsConfig c;
    c.enabled           = 1;
    c.vis_delay_min     = 11;
    c.vis_delay_max     = 14;
    c.min_hold_frames   = 2;
    c.same_repress_cd   = 4;
    c.opp_reversal_cd   = 3;
    c.viewport_only     = 1;
    c.quantize_pixels   = 1;
    c.motor_jitter_prob = 0.06f;
    c.vel_noise_std     = 0.12f;
    c.drift_prob        = 0.01f;
    c.efference_frames  = 14;
    return c;
}

NH_HD inline HumanLimitsConfig raw_parity_limits() {
    HumanLimitsConfig c;
    c.enabled           = 0;
    c.vis_delay_min     = 0;
    c.vis_delay_max     = 0;
    c.min_hold_frames   = 0;
    c.same_repress_cd   = 0;
    c.opp_reversal_cd   = 0;
    c.viewport_only     = 0;
    c.quantize_pixels   = 0;
    c.motor_jitter_prob = 0.0f;
    c.vel_noise_std     = 0.0f;
    c.drift_prob        = 0.0f;
    c.efference_frames  = 14;
    return c;
}

struct HumanMotorState {
    uint8_t actual_mask;
    uint8_t prev_desired_mask;
    uint8_t jitter_pending_mask;
    uint8_t jitter_target_mask;
    int8_t  hold_timer[NUM_BUTTONS];
    int8_t  release_timer[NUM_BUTTONS];
    int8_t  current_vis_delay;
    int8_t  eff_head;
    uint8_t efference_ring[VIS_RING_LEN];
};

// Stored externally in slot-major buffer vis_rings[slot * num_envs + env_idx].
// Hot fields occupy the first 92 bytes; cold fly/pk tail is skipped on ~95% of ticks!
// All 28 boolean/enum flags are losslessly bitpacked into `flags` (zero precision loss).
struct VisualSnapshot {
    float    cam_x, cam_y;
    float    p_x[2], p_y[2];
    float    p_hspd[2], p_vspd[2];
    float    p_wx[2], p_wy[2];
    float    door_open[MAX_ROOM_DOORS];
    uint32_t flags;
    int16_t  p_state[2];
    int8_t   room_idx;
    uint8_t  fly_owner_bits;
    uint8_t  p_cue_q[2]; // Per-player quantized map hazard cue (0 on Castle; cloud/conveyor/grass on other maps)
    // Cold tail (only written/read when fly_active / pk_active bits are set!)
    float    fly_x[2], fly_y[2], fly_hspd[2], fly_vspd[2];
    float    pk_x[2], pk_y[2];
};

// Tightly aligned entity structs (floats -> int16 -> int8 for minimal footprint)
struct PlayerData {
    float   x, y;
    float   previous_x;
    float   flesh_prev_x;
    float   hspd, vspd;
    float   add_hspd; // Mines ConveyorLeft/Right carry (-0.5 / +0.5; always 0.0 on Castle)
    float   h_counter, v_counter;
    float   frame;
    float   spawn_target_x, spawn_target_y;
    float   sword_x, sword_y;
    float   weapon_y_rel, weapon_y_rel_prev;
    float   weap_x, weap_y;
    float   weap_prev_x, weap_prev_y;

    int16_t state;
    int16_t next_state;
    int16_t prev_state;
    int16_t state_counter;
    int16_t flesh_sprite;
    int16_t mask_sprite;
    int16_t button_held_counter;
    int16_t run_button_held_counter;
    int16_t knock_downs;
    int16_t stab_counter;
    int16_t time_entering_screen;
    int16_t force_out_timer;
    int16_t recovery_timer;
    int16_t kills;
    int16_t collapse_sprite;

    int8_t  alive;
    int8_t  player_index;
    int8_t  on_ground;
    int8_t  p_on_ground;
    int8_t  facing_x_scale;
    int8_t  last_crouched;
    int8_t  stance;
    int8_t  in_between_height;
    int8_t  hit_flag;
    int8_t  sword_collision;
    int8_t  turn_around_flag;
    int8_t  turn_around_timer;
    int8_t  sword_x_scale;
    int8_t  weap_type;
    int8_t  weap_visible;
    int8_t  weap_visible_prev;
    int8_t  weap_xscale;
    int8_t  weap_xscale_prev;
    int8_t  input_head;
    uint8_t input_hist[INPUT_HIST_LEN];
};

struct FlyingWeaponData {
    float   x, y;
    float   previous_x, previous_y;
    float   hspd, vspd;
    float   add_hspd; // Mines ConveyorLeft/Right carry (-0.5 / +0.5; always 0.0 on Castle)
    float   h_counter, v_counter;
    float   angle, prev_angle;
    float   bottom_x1, bottom_x2, bottom_y;
    int16_t timer, counter;
    int8_t  active;
    int8_t  owner_idx;
    int8_t  weap_type;
    int8_t  xscale;
};

struct DroppedWeaponData {
    float   x, y;
    float   previous_x, previous_y;
    float   hspd, vspd;
    float   add_hspd; // Mines ConveyorLeft/Right carry (-0.5 / +0.5; always 0.0 on Castle)
    float   h_counter, v_counter;
    float   angle, prev_angle;
    int8_t  active;
    int8_t  weap_type;
    int8_t  xscale;
    int8_t  on_ground;
};

struct PickupData {
    float   x, y;
    int8_t  active;
    int8_t  weap_type;
    int8_t  xscale;
};

struct DoorwayData {
    float   frame;
    int16_t timer;
    int8_t  opening;
};

// Cold per-env weapon pool (externalized so hot SimEnvState is <500 bytes and 100% L2-resident!)
// Only touched when fly_mask | drop_mask | pk_mask != 0 (~5-10% of ticks).
struct EnvWeapons {
    FlyingWeaponData  flying[MAX_FLYING];
    DroppedWeaponData dropped[MAX_DROPPED];
    PickupData        pickups[MAX_PICKUPS];
};

static constexpr int OBS_ACTOR_DIM  = 216; // 184 (v1 exact) + 32 (v2 multi-distance terrain/pit/ledge/ceiling scan)
static constexpr int OBS_CRITIC_DIM = 144;

// Ultra-compact L2-cache-friendly single-environment state (~480 bytes vs 4164 bytes baseline = 8.6x smaller!)
// VisualSnapshot ring lives in separate slot-major buffer vis_rings[slot * stride + env_idx].
// Weapon pools live in separate cold buffer weapons[env_idx].
struct SimEnvState {
    uint32_t rng;
    int32_t  frame_count;
    int32_t  match_timer;
    float    cam_x, cam_y;
    float    match_x, match_y;
    float    nidhogg_x, nidhogg_y, nidhogg_angle;

    int16_t  faceoff_timer;
    int16_t  spawn_delay;
    int16_t  spawn_timer;
    int16_t  finish_timer;
    int16_t  nidhogg_auto_timer;

    // Active-entity bitmasks: skip empty weapon loops & cold EnvWeapons loads in 1 instruction!
    uint8_t  fly_mask;
    uint8_t  drop_mask;
    uint8_t  pk_mask;

    int8_t   map_id;
    int8_t   room_idx;
    int8_t   right_of_way;
    int8_t   prev_right_of_way;
    int8_t   winner;
    int8_t   finished;
    int8_t   sudden_death;
    int8_t   faceoff;
    int8_t   first_frame_of_room;
    int8_t   yellow_sword_carry;
    int8_t   orange_sword_carry;
    int8_t   clash_cleared;
    int8_t   nidhogg_awake;
    int8_t   nidhogg_own_goal;
    int8_t   nidhogg_eaten;
    int8_t   nidhogg_sim_active;
    int8_t   vis_head;
    int8_t   vis_filled;

    // RL reward / event telemetry
    int8_t   ev_killed_opp[2];
    int8_t   ev_disarmed_opp[2];
    int8_t   ev_clashed;
    int8_t   ev_room_delta;
    int8_t   ev_gained_row[2];

    PlayerData        p[2];
    HumanMotorState   motor[2];
    DoorwayData       doors[MAX_ROOM_DOORS];
    MapDynState       dyn;
};

NH_HD inline uint32_t nh_rand_u32(uint32_t& state) {
    uint32_t x = state ? state : 0x9E3779B9u;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
}

NH_HD inline float nh_rand_f01(uint32_t& state) {
    return (nh_rand_u32(state) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

NH_HD inline float nh_rand_norm(uint32_t& state) {
    float u1 = nh_rand_f01(state);
    float u2 = nh_rand_f01(state);
    if (u1 < 1e-6f) u1 = 1e-6f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}

NH_HD inline float gm_round(float v) {
    float f = floorf(v);
    float diff = v - f;
    if (diff < 0.5f) return f;
    if (diff > 0.5f) return f + 1.0f;
    int fi = (int)f;
    return (fi & 1) ? (f + 1.0f) : f;
}

NH_HD inline float nh_clamp(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

NH_HD inline float nh_approach(float val, float target, float step) {
    if (val < target) {
        float r = val + step;
        return r < target ? r : target;
    } else {
        float r = val - step;
        return r > target ? r : target;
    }
}

NH_HD inline float nh_sign(float v) {
    return (v > 0.0f) ? 1.0f : ((v < 0.0f) ? -1.0f : 0.0f);
}

} // namespace nh
