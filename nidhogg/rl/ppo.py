"""GPU-Resident Recurrent PPO Trainer with Asymmetric Critic, bf16 AMP & PFSP Self-Play."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import NidhoggActorCritic


@dataclass
class PPOConfig:
    rollout_steps: int = 128        # T: recurrent sequence horizon per update
    minibatches: int = 8            # Split B environments across minibatches (keeps sequence structure!)
    epochs: int = 4
    lr: float = 3e-4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.015
    max_grad_norm: float = 0.5
    target_kl: Optional[float] = None
    use_bf16: bool = True


class RecurrentRolloutBuffer:
    """100% GPU-resident rollout buffer (zero CPU transfers!)."""

    def __init__(
        self,
        T: int,
        B: int,
        obs_actor_dim: int,
        obs_critic_dim: int,
        hidden_dim: int,
        device: torch.device,
        obs_dtype: torch.dtype = torch.float32,
        num_hx_layers: int = 1,
    ):
        self.T = T
        self.B = B
        self.device = device
        self.obs_dtype = obs_dtype
        self.num_hx_layers = int(num_hx_layers)
        self.actor_obs = torch.zeros((T, B, obs_actor_dim), dtype=obs_dtype, device=device)
        self.critic_obs = torch.zeros((T, B, obs_critic_dim), dtype=obs_dtype, device=device)
        self.actions = torch.zeros((T, B, 4), dtype=torch.uint8, device=device)
        self.logprobs = torch.zeros((T, B), dtype=torch.float32, device=device)
        self.rewards = torch.zeros((T, B), dtype=torch.float32, device=device)
        self.dones = torch.zeros((T, B), dtype=torch.float32, device=device)
        self.values = torch.zeros((T, B), dtype=torch.float32, device=device)
        self.init_hx = torch.zeros((self.num_hx_layers, B, hidden_dim), dtype=torch.float32, device=device)

        self.advantages = torch.zeros((T, B), dtype=torch.float32, device=device)
        self.returns = torch.zeros((T, B), dtype=torch.float32, device=device)
        self._nonterm = torch.empty((T, B), dtype=torch.float32, device=device)
        self._next_val = torch.empty((T, B), dtype=torch.float32, device=device)

    @torch.no_grad()
    def compute_gae(self, next_value: torch.Tensor, next_done: torch.Tensor, gamma: float, gae_lambda: float) -> None:
        # Vectorized delta + discount precompute outside the T-step scan (exact bit-for-bit GAE, zero alloc)
        nonterm = self._nonterm
        next_val = self._next_val
        if self.T > 1:
            torch.sub(1.0, self.dones[1:], out=nonterm[:-1])
            next_val[:-1].copy_(self.values[1:])
        torch.sub(1.0, next_done, out=nonterm[-1])
        next_val[-1].copy_(next_value)

        deltas = self.rewards + (gamma * next_val) * nonterm - self.values
        discounts = (gamma * gae_lambda) * nonterm

        last_gae = deltas[-1]
        self.advantages[-1].copy_(last_gae)
        for t in range(self.T - 2, -1, -1):
            last_gae = deltas[t] + discounts[t] * last_gae
            self.advantages[t].copy_(last_gae)
        torch.add(self.advantages, self.values, out=self.returns)


def _ppo_loss_core_plain(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    mb_adv: torch.Tensor,
    new_val: torch.Tensor,
    mb_ret: torch.Tensor,
    mb_old_v: torch.Tensor,
    entropy: torch.Tensor,
    clip_coef: float,
    vf_coef: float,
    ent_coef: float,
):
    log_ratio = (new_logp - old_logp).clamp(-10.0, 10.0)
    ratio = log_ratio.exp()
    pg_loss = torch.max(-mb_adv * ratio, -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)).mean()
    v_clipped = mb_old_v + (new_val - mb_old_v).clamp(-clip_coef, clip_coef)
    vf_loss = 0.5 * torch.max((new_val - mb_ret).pow(2), (v_clipped - mb_ret).pow(2)).mean()
    ent_loss = entropy.mean()
    loss = pg_loss + vf_coef * vf_loss - ent_coef * ent_loss
    mb_kl = ((ratio - 1.0) - log_ratio).mean()
    return loss, pg_loss, vf_loss, ent_loss, mb_kl


def _ppo_loss_core_factored_kl(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    mb_adv: torch.Tensor,
    new_val: torch.Tensor,
    mb_ret: torch.Tensor,
    mb_old_v: torch.Tensor,
    entropy: torch.Tensor,
    s_lp3: torch.Tensor,
    s_lp2: torch.Tensor,
    t_lp3: torch.Tensor,
    t_lp2: torch.Tensor,
    clip_coef: float,
    vf_coef: float,
    ent_coef: float,
    kl_anchor_coef: float,
):
    log_ratio = (new_logp - old_logp).clamp(-10.0, 10.0)
    ratio = log_ratio.exp()
    pg_loss = torch.max(-mb_adv * ratio, -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)).mean()
    v_clipped = mb_old_v + (new_val - mb_old_v).clamp(-clip_coef, clip_coef)
    vf_loss = 0.5 * torch.max((new_val - mb_ret).pow(2), (v_clipped - mb_ret).pow(2)).mean()
    ent_loss = entropy.mean()
    tl3 = t_lp3.float()
    tl2 = t_lp2.float()
    anchor_kl = (
        (tl3.exp() * (tl3 - s_lp3)).sum(dim=(-1, -2)).mean()
        + (tl2.exp() * (tl2 - s_lp2)).sum(dim=(-1, -2)).mean()
    )
    loss = pg_loss + vf_coef * vf_loss - ent_coef * ent_loss + kl_anchor_coef * anchor_kl
    mb_kl = ((ratio - 1.0) - log_ratio).mean()
    return loss, pg_loss, vf_loss, ent_loss, mb_kl


_COMPILED_LOSS_INIT = False
_LOSS_PLAIN_FN = _ppo_loss_core_plain
_LOSS_KL_FN = _ppo_loss_core_factored_kl


def _get_loss_fns(device: torch.device):
    global _COMPILED_LOSS_INIT, _LOSS_PLAIN_FN, _LOSS_KL_FN
    if not _COMPILED_LOSS_INIT:
        _COMPILED_LOSS_INIT = True
        if device.type == "cuda" and hasattr(torch, "compile"):
            try:
                import triton  # noqa: F401
                _LOSS_PLAIN_FN = torch.compile(_ppo_loss_core_plain, mode="default")
                _LOSS_KL_FN = torch.compile(_ppo_loss_core_factored_kl, mode="default")
            except Exception:
                pass
    return _LOSS_PLAIN_FN, _LOSS_KL_FN


def ppo_update(
    model: NidhoggActorCritic,
    optimizer: torch.optim.Optimizer,
    buf: RecurrentRolloutBuffer,
    cfg: PPOConfig,
    ent_coef: float,
    teacher_model: Optional[NidhoggActorCritic] = None,
    kl_anchor_coef: float = 0.0,
) -> Dict[str, float]:
    """Run recurrent chunked PPO epochs directly on GPU with bf16 AMP and zero mid-loop CPU syncs."""
    model.train()
    B = buf.B
    mb_size = max(1, B // cfg.minibatches)
    use_amp = cfg.use_bf16 and buf.device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_amp else torch.float32

    # Normalize advantages across the full rollout
    adv_flat = buf.advantages
    adv_mean = adv_flat.mean()
    adv_std = adv_flat.std().clamp_min(1e-6)
    norm_adv = (buf.advantages - adv_mean) / adv_std

    # Precompute frozen teacher log-probs ONCE per update (hoisted outside epoch loop -> zero per-epoch softmax/log_softmax!)
    do_anchor = (teacher_model is not None) and (kl_anchor_coef > 0.0)
    fast_factored_kl = do_anchor and (model.action_dims == (3, 3, 2, 2))
    teacher_logits_all: Optional[torch.Tensor] = None
    teacher_lp3_all: Optional[torch.Tensor] = None
    teacher_lp2_all: Optional[torch.Tensor] = None
    if do_anchor:
        act_dim_tot = sum(model.action_dims)
        if fast_factored_kl:
            teacher_lp3_all = torch.empty((buf.T, B, 2, 3), dtype=amp_dtype, device=buf.device)
            teacher_lp2_all = torch.empty((buf.T, B, 2, 2), dtype=amp_dtype, device=buf.device)
        else:
            teacher_logits_all = torch.empty((buf.T, B, act_dim_tot), dtype=amp_dtype, device=buf.device)
        # No-grad frozen teacher runs in 1-2 giant chunks (cuts PackedSequence syncs & cuDNN launches 4x!)
        teacher_mb = max(mb_size, (B + 1) // 2)
        with torch.no_grad():
            with torch.amp.autocast(device_type=buf.device.type, dtype=amp_dtype, enabled=use_amp):
                for start in range(0, B, teacher_mb):
                    end = min(B, start + teacher_mb)
                    t_logits = teacher_model.forward_logits_sequence(
                        buf.actor_obs[:, start:end],
                        buf.dones[:, start:end],
                        buf.init_hx[:, start:end],
                    )
                    if fast_factored_kl:
                        mb_n = end - start
                        teacher_lp3_all[:, start:end].copy_(
                            F.log_softmax(t_logits[..., :6].reshape(buf.T, mb_n, 2, 3), dim=-1).to(amp_dtype)
                        )
                        teacher_lp2_all[:, start:end].copy_(
                            F.log_softmax(t_logits[..., 6:].reshape(buf.T, mb_n, 2, 2), dim=-1).to(amp_dtype)
                        )
                    else:
                        teacher_logits_all[:, start:end].copy_(t_logits.to(amp_dtype))

    # Zero-sync GPU scalar accumulators (1 single 16B readback at end instead of 160 stalls!)
    tot_pg = torch.zeros((), dtype=torch.float32, device=buf.device)
    tot_vf = torch.zeros((), dtype=torch.float32, device=buf.device)
    tot_ent = torch.zeros((), dtype=torch.float32, device=buf.device)
    tot_kl = torch.zeros((), dtype=torch.float32, device=buf.device)
    n_updates = 0
    params = list(model.parameters())
    loss_plain_fn, loss_kl_fn = _get_loss_fns(buf.device)

    for ep in range(cfg.epochs):
        perm = torch.randperm(B, device=buf.device)
        ep_kl = torch.zeros((), dtype=torch.float32, device=buf.device)
        ep_mbs = 0
        for start in range(0, B, mb_size):
            idx = perm[start : start + mb_size]
            if idx.numel() == 0:
                continue

            with torch.amp.autocast(device_type=buf.device.type, dtype=amp_dtype, enabled=use_amp):
                if fast_factored_kl:
                    new_logp, entropy, new_val, s_lp3, s_lp2 = model.evaluate_sequence(
                        buf.actor_obs[:, idx],
                        buf.critic_obs[:, idx],
                        buf.actions[:, idx],
                        buf.dones[:, idx],
                        buf.init_hx[:, idx],
                        return_logps=True,
                    )
                elif do_anchor:
                    new_logp, entropy, new_val, s_logits = model.evaluate_sequence(
                        buf.actor_obs[:, idx],
                        buf.critic_obs[:, idx],
                        buf.actions[:, idx],
                        buf.dones[:, idx],
                        buf.init_hx[:, idx],
                        return_logits=True,
                    )
                else:
                    new_logp, entropy, new_val = model.evaluate_sequence(
                        buf.actor_obs[:, idx],
                        buf.critic_obs[:, idx],
                        buf.actions[:, idx],
                        buf.dones[:, idx],
                        buf.init_hx[:, idx],
                    )

            # Exact fp32 PPO objective (compiled fused kernel on Linux Triton; eager fallback on Windows)
            if fast_factored_kl and teacher_lp3_all is not None and teacher_lp2_all is not None:
                loss, pg_loss, vf_loss, ent_loss, mb_kl = loss_kl_fn(
                    new_logp, buf.logprobs[:, idx], norm_adv[:, idx],
                    new_val, buf.returns[:, idx], buf.values[:, idx], entropy,
                    s_lp3, s_lp2, teacher_lp3_all[:, idx], teacher_lp2_all[:, idx],
                    cfg.clip_coef, cfg.vf_coef, ent_coef, kl_anchor_coef,
                )
            else:
                loss, pg_loss, vf_loss, ent_loss, mb_kl = loss_plain_fn(
                    new_logp, buf.logprobs[:, idx], norm_adv[:, idx],
                    new_val, buf.returns[:, idx], buf.values[:, idx], entropy,
                    cfg.clip_coef, cfg.vf_coef, ent_coef,
                )
                if do_anchor and teacher_logits_all is not None:
                    t_logits = teacher_logits_all[:, idx].float()
                    anchor_kl = torch.zeros((), device=buf.device, dtype=torch.float32)
                    for sl, tl in zip(s_logits.split(model.action_dims, dim=-1), t_logits.split(model.action_dims, dim=-1)):
                        tp = F.softmax(tl, dim=-1)
                        anchor_kl = anchor_kl + (tp * (F.log_softmax(tl, dim=-1) - F.log_softmax(sl, dim=-1))).sum(dim=-1).mean()
                    loss = loss + kl_anchor_coef * anchor_kl

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, cfg.max_grad_norm, foreach=True)
            optimizer.step()

            with torch.no_grad():
                tot_pg += pg_loss.detach()
                tot_vf += vf_loss.detach()
                tot_ent += ent_loss.detach()
                tot_kl += mb_kl.detach()
                ep_kl += mb_kl.detach()
            n_updates += 1
            ep_mbs += 1

        if cfg.target_kl is not None and ep + 1 < cfg.epochs and ep_mbs > 0:
            if float((ep_kl / ep_mbs).item()) > cfg.target_kl:
                break

    d = max(1, n_updates)
    pg_v, vf_v, ent_v, kl_v = (torch.stack([tot_pg, tot_vf, tot_ent, tot_kl]) / d).tolist()
    return {
        "pg_loss": pg_v,
        "vf_loss": vf_v,
        "entropy": ent_v,
        "approx_kl": kl_v,
    }
