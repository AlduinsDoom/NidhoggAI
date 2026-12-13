"""Vectorized GPU/CPU RL Environment wrapping FastNidhoggSim with factored human-ergonomic actions."""
from __future__ import annotations

from typing import Optional, Tuple
import torch

from nidhogg.sim.fast_sim import (
    FastNidhoggSim,
    HumanLimitsConfig,
    BUTTON_LEFT,
    BUTTON_RIGHT,
    BUTTON_UP,
    BUTTON_DOWN,
    BUTTON_JUMP,
    BUTTON_ATTACK,
)

# Factored discrete action space sizes: [horiz(3), vert(3), jump(2), attack(2)]
#   horiz:  0=neutral, 1=away_from_goal, 2=toward_goal
#   vert:   0=neutral, 1=up, 2=down
#   jump:   0=release, 1=press
#   attack: 0=release, 1=press
ACTION_DIMS = (3, 3, 2, 2)

# Precomputed [72] uint8 lookup table: [0..35] = Yellow (P0), [36..71] = Orange (P1)
_LUT_CACHE: dict[torch.device, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _build_action_lut_cpu() -> torch.Tensor:
    lut = torch.zeros(72, dtype=torch.uint8)
    for side in range(2):
        for h in range(3):
            for v in range(3):
                for j in range(2):
                    for a in range(2):
                        m = 0
                        if side == 0:
                            if h == 1: m |= (1 << BUTTON_LEFT)
                            elif h == 2: m |= (1 << BUTTON_RIGHT)
                        else:
                            if h == 1: m |= (1 << BUTTON_RIGHT)
                            elif h == 2: m |= (1 << BUTTON_LEFT)
                        if v == 1: m |= (1 << BUTTON_UP)
                        elif v == 2: m |= (1 << BUTTON_DOWN)
                        if j == 1: m |= (1 << BUTTON_JUMP)
                        if a == 1: m |= (1 << BUTTON_ATTACK)
                        lut[side * 36 + h * 12 + v * 4 + j * 2 + a] = m
    return lut


_ACTION_LUT_CPU = _build_action_lut_cpu()


def _get_lut_tensors(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    entry = _LUT_CACHE.get(device)
    if entry is None:
        lut = _ACTION_LUT_CPU.to(device=device)
        weights = torch.tensor([12, 4, 2, 1], dtype=torch.long, device=device)
        side_off = torch.tensor([[0, 36]], dtype=torch.long, device=device)
        entry = (lut, weights, side_off)
        _LUT_CACHE[device] = entry
    return entry


def factored_to_raw_masks(actions: torch.Tensor) -> torch.Tensor:
    """Convert canonical factored actions [N, 2, 4] (int64) -> raw 6-bit game button masks [N, 2] (uint8).

    Uses a 72-entry GPU/CPU LUT (3 ops instead of 22!) with 100% exact bit mapping:
      Player 0 (Yellow) goal is RIGHT (+x): away=LEFT, toward=RIGHT.
      Player 1 (Orange) goal is LEFT  (-x): away=RIGHT, toward=LEFT.
    """
    lut, weights, side_off = _get_lut_tensors(actions.device)
    idx = (actions * weights).sum(dim=-1) + side_off
    return lut[idx]


class NidhoggVecEnv:
    """Zero-copy GPU/CPU vectorized 1v1 Nidhogg RL environment (Castle, Mines, Clouds, Wilds)."""

    def __init__(
        self,
        num_envs: int = 4096,
        device: str = "cuda",
        start_mode: int = 0,
        max_steps: int = 7200,
        frame_skip: int = 2,
        limits: Optional[HumanLimitsConfig] = None,
        obs_dtype: torch.dtype = torch.float32,
        map_id: int | str = 0,
    ):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.start_mode = start_mode
        self.max_steps = max_steps
        self.frame_skip = frame_skip
        self.limits = limits if limits is not None else HumanLimitsConfig()
        self.obs_dtype = obs_dtype
        self.sim = FastNidhoggSim(
            num_envs=num_envs,
            device=device,
            start_mode=start_mode,
            max_steps=max_steps,
            limits=self.limits,
            obs_dtype=obs_dtype,
            map_id=map_id,
        )
        self.map_id = self.sim.map_id
        self.map_name = self.sim.map_name
        self.obs_actor_dim = self.sim.obs_actor_dim
        self.obs_critic_dim = self.sim.obs_critic_dim
        self.action_dims = ACTION_DIMS

    def set_reward_scales(self, combat_scale: float = 1.0, room_scale: float = 1.0) -> None:
        self.sim.set_reward_scales(combat_scale, room_scale)

    def reset(self, seed: int = 42) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.sim.reset(seed=seed)

    def step(
        self, factored_actions: torch.Tensor, auto_reset: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Step all envs with factored canonical actions [N, 2, 4]."""
        if self.sim.device_str == "cuda":
            return self.sim.step_factored(factored_actions, frame_skip=self.frame_skip, auto_reset=auto_reset)
        raw_masks = factored_to_raw_masks(factored_actions)
        return self.sim.step(raw_masks, frame_skip=self.frame_skip, auto_reset=auto_reset)

    def close(self) -> None:
        self.sim.close()
