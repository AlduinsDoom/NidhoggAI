"""Prioritized Fictitious Self-Play (PFSP) League + GPU Scripted Exploiter Archetypes.

Prevents rock-paper-scissors strategy collapse and guarantees superhuman breadth:
  - 50% envs: Latest-vs-Latest symmetric self-play
  - 35% envs: PFSP historical checkpoints sampled proportional to (1 - win_rate)^2
  - 15% envs: Fast GPU scripted archetypes (Lunger, Thrower, Divekicker, Disarmer)
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import List, Optional

import torch

from .model import NidhoggActorCritic


@dataclass
class LeagueMember:
    step_num: int
    model: NidhoggActorCritic
    games: float = 1.0
    wins_against: float = 0.5  # learner winrate vs this member

    @property
    def learner_winrate(self) -> float:
        return self.wins_against / max(self.games, 1.0)


def scripted_bot_actions(actor_obs: torch.Tensor, frame_idx: int, archetype: int = 0) -> torch.Tensor:
    """Pure-GPU fast scripted Nidhogg archetypes operating strictly on human-limited actor_obs.

    archetype:
      0 = Aggressive Fencer (runs in, lunges in range, mixes stances)
      1 = Sword Thrower (backs off slightly, cocks UP + throws sword at mid-range)
      2 = Divekick Rusher (jumps forward and divekicks)
      3 = Low/Disarm Mixup (ducks, sweeps, stance shifts up/down rapidly)
      4 = Roll/Jump-Over Rusher (chain-rolls under high/mid guards & leaps over sword to steal space)
      5 = Passive Counter-Baiter (holds space just outside sword range, baits whiffs, counter-lunges)
    """
    B = actor_obs.shape[0]
    dev = actor_obs.device
    acts = torch.zeros((B, 4), dtype=torch.long, device=dev)

    # Indices in actor_obs (canonical goal_dir coordinates):
    #   [72] = rel_x / 160  (>0 means opponent is ahead toward goal)
    #   [76] = sword_range (<42px)
    #   [77] = melee_range (<18px)
    #   [24] = self has sword
    #   [44] = opp visible
    rel_x = actor_obs[:, 72]
    in_sword = actor_obs[:, 76] > 0.5
    opp_vis = actor_obs[:, 44] > 0.5
    has_sword = actor_obs[:, 24] > 0.5

    # Default: move toward opponent if visible, else toward goal
    acts[:, 0] = torch.where(opp_vis & (rel_x < 0.0), 1, 2)

    if archetype == 0:  # Aggressive Fencer
        if (frame_idx % 8) < 2:
            acts[:, 3] = in_sword.to(torch.long)
        if (frame_idx % 23) == 0:
            acts[:, 1] = 1 if ((frame_idx // 23) % 2 == 0) else 2
    elif archetype == 1:  # Sword Thrower
        abs_rx = rel_x.abs()
        mid_range = opp_vis & (abs_rx > 0.18) & (abs_rx < 0.75) & has_sword
        acts[:, 1] = mid_range.to(torch.long)  # UP to cock
        if (frame_idx % 12) < 3:
            acts[:, 3] = mid_range.to(torch.long)  # ATTACK to throw
    elif archetype == 2:  # Divekick Rusher
        m18 = frame_idx % 18
        if m18 < 3 or (4 <= m18 < 7):
            close_air = opp_vis & (rel_x.abs() < 0.45)
            if m18 < 3:
                acts[:, 2] = close_air.to(torch.long)  # JUMP
            else:
                acts[:, 3] = close_air.to(torch.long)  # DIVEKICK
    elif archetype == 3:  # Low / Sweep / Disarm Mixup
        acts[:, 1] = torch.where(in_sword, 2 if ((frame_idx % 16) < 8) else 1, 0)
        if (frame_idx % 10) < 2:
            acts[:, 3] = in_sword.to(torch.long)
    elif archetype == 4:  # Roll / Jump-Over Rusher (human-style space thief)
        abs_rx = rel_x.abs()
        close_roll = opp_vis & (abs_rx < 0.35)
        acts[:, 0] = 2  # relentlessly push toward goal
        if (frame_idx % 20) < 10:
            acts[:, 1] = torch.where(close_roll, 2, 0)  # DOWN -> chain roll under blades!
        else:
            acts[:, 2] = (close_roll & ((frame_idx % 20) < 13)).to(torch.long)  # JUMP over sword!
            if (frame_idx % 20) in (14, 15):
                acts[:, 3] = in_sword.to(torch.long)
    else:  # archetype == 5: Passive Counter-Baiter (waits outside sword range, baits & counter-lunges)
        abs_rx = rel_x.abs()
        too_close = opp_vis & (abs_rx < 0.16)
        bait_zone = opp_vis & (abs_rx >= 0.16) & (abs_rx < 0.42)
        # Step back when opponent crowds, hold still in bait zone, advance if far
        back_dir = torch.where(rel_x >= 0.0, 1, 2)
        acts[:, 0] = torch.where(too_close, back_dir, torch.where(bait_zone, 0, acts[:, 0]))
        # Hold mid/low stance and snap crisp counter-lunge when opponent enters sword range
        if (frame_idx % 19) == 0:
            acts[:, 1] = 2 if ((frame_idx // 19) % 2 == 0) else 1
        if (frame_idx % 7) < 2:
            acts[:, 3] = in_sword.to(torch.long)

    return acts


class PFSPLeague:
    """GPU-resident Prioritized Fictitious Self-Play opponent pool."""

    def __init__(self, max_pool_size: int = 32, pfsp_power: float = 2.0):
        self.max_pool_size = max_pool_size
        self.pfsp_power = pfsp_power
        self.members: List[LeagueMember] = []

    def add_snapshot(self, model: NidhoggActorCritic, step_num: int, use_bf16: bool = False) -> None:
        device = next(model.parameters()).device
        snap = NidhoggActorCritic(
            obs_actor_dim=model.obs_actor_dim,
            obs_critic_dim=model.obs_critic_dim,
            hidden_dim=model.hidden_dim,
            action_dims=model.action_dims,
            arch_version=getattr(model, "arch_version", 1),
        ).to(device)
        snap.load_state_dict(model.state_dict())
        if use_bf16:
            snap.to(dtype=torch.bfloat16)
        snap.eval()
        for p in snap.parameters():
            p.requires_grad_(False)
        self.members.append(LeagueMember(step_num=step_num, model=snap))
        if len(self.members) > self.max_pool_size:
            # Keep first (anchor), drop oldest middle member with highest learner winrate (easiest)
            easiest_idx = max(range(1, len(self.members) - 1), key=lambda i: self.members[i].learner_winrate)
            self.members.pop(easiest_idx)

    def sample_member(self) -> Optional[LeagueMember]:
        if not self.members:
            return None
        weights = torch.tensor(
            [(1.0 - m.learner_winrate + 0.05) ** self.pfsp_power for m in self.members],
            dtype=torch.float32,
        )
        idx = int(torch.multinomial(weights, 1).item())
        return self.members[idx]

    def record_outcome(self, member: LeagueMember, learner_won: float, n_games: float) -> None:
        if n_games <= 0:
            return
        # Exponential moving average so winrates track current learner strength
        alpha = 0.05
        member.games = (1.0 - alpha) * member.games + n_games
        member.wins_against = (1.0 - alpha) * member.wins_against + learner_won
