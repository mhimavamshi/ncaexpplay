"""Staged Trainer & Inference Engine for the Neuro-Symbolic CA Sandbox.

Stages (no LoRA):
  - Stage 1 (P + F): Train PhysicsProposer P and ForwardCA F together on
    online-generated + saved-zoo symbolic rules (rollout MSE + KL + same-rule
    embedding consistency). P_sym is NOT applied here so z organizes purely
    around forward dynamics.
  - Stage 2 (P_sym): Independently train SymbolicTranslator P_sym on frozen z
    (detach_p=True by default, acting as a diagnostic probe of z), or toggle
    joint fine-tuning (detach_p=False).
  - Stage 3 (B): Freeze P and F, train BackwardUNet B to invert a state N steps
    back: B(G_t, eps, z) -> G_{t-N}, with a 3-way loss mode toggle:
      * "cycle":      MSE(F^N(B(G_t, eps, z), z), G_t) + diversity + G_0 sparsity
      * "supervised": MSE(B(G_t, eps, z), G_{t-N})
      * "hybrid":     cycle + 0.25 * supervised
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from data import RuleZoo, SymbolicRule, rollout_rules_batch, sample_seed_grids
from models import (
    Z_DIM,
    BackwardUNet,
    ForwardCA,
    PhysicsProposer,
    SymbolicTranslator,
)

DEFAULT_CKPT_PATH = Path(__file__).resolve().parent / "checkpoints.pt"


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class SandboxTrainer:
    """Owns all 4 models, optimizers, rule zoo, training stages, and inference."""

    def __init__(
        self,
        device: Optional[torch.device] = None,
        T: int = 8,
        min_T: int = 10,
        max_T: int = 100,
        fwd_window: int = 8,
        p_max_T: int = 32,
        backward_N: int = 4,
        grid_size: int = 16,
    ):
        self.device = device or pick_device()
        self.T = T
        self.min_T = max(2, int(min_T))
        self.max_T = max(self.min_T, int(max_T))
        self.fwd_window = max(2, int(fwd_window))
        self.p_max_T = max(4, int(p_max_T))
        self.backward_N = max(1, min(self.min_T, int(backward_N)))
        self.grid_size = grid_size

        self.zoo = RuleZoo()
        self._build_models()

        self.stage1_steps = 0
        self.stage2_steps = 0
        self.stage3_steps = 0
        self.last_stage3_mode = "cycle"
        self.last_avg_trimmed_len = 0.0
        self.history: Dict[str, List[float]] = {
            "s1_mse": [],
            "s2_acc": [],
            "s3_loss": [],
        }

    # -----------------------------------------------------------------------
    # Variable-Length Sub-Window Helpers (keeps BPTT fast & VRAM bounded)
    # -----------------------------------------------------------------------
    def _slice_for_p(
        self, clips: torch.Tensor, lengths: torch.Tensor, max_frames: Optional[int] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract a random valid contiguous sub-clip per row (up to `max_frames`)."""
        B, Tp1, C, H, W = clips.shape
        cap = min(Tp1, int(max_frames or self.p_max_T))
        sub = torch.zeros(B, cap, C, H, W, dtype=clips.dtype, device=clips.device)
        sub_len = torch.minimum(lengths, torch.full_like(lengths, cap))

        for b in range(B):
            L = int(lengths[b].item())
            if L <= cap:
                sub[b, :L] = clips[b, :L]
            else:
                start = int(torch.randint(0, L - cap + 1, (1,)).item())
                sub[b] = clips[b, start:start + cap]

        t_arange = torch.arange(cap - 1, device=clips.device).unsqueeze(0)
        sub_mask = (t_arange < (sub_len - 1).unsqueeze(1)).float()  # [B, cap - 1]
        return sub, sub_mask

    def _sample_fwd_window(
        self, clips: torch.Tensor, lengths: torch.Tensor, window: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pick a random starting frame G_s anywhere along each long trajectory.

        Returns:
            win_clips: [B, window + 1, 1, H, W]
            win_mask:  [B, window, 1, 1, 1] float mask for valid future steps
        """
        B, Tp1, C, H, W = clips.shape
        W_steps = max(1, min(int(window), Tp1 - 1))
        win = torch.zeros(B, W_steps + 1, C, H, W, dtype=clips.dtype, device=clips.device)
        mask = torch.zeros(B, W_steps, 1, 1, 1, dtype=clips.dtype, device=clips.device)

        for b in range(B):
            L = int(lengths[b].item())
            valid_steps = min(W_steps, max(1, L - 1))
            max_start = max(0, (L - 1) - valid_steps)
            s = int(torch.randint(0, max_start + 1, (1,)).item()) if max_start > 0 else 0
            win[b, :valid_steps + 1] = clips[b, s:s + valid_steps + 1]
            mask[b, :valid_steps] = 1.0
        return win, mask

    def _build_models(self) -> None:
        self.P = PhysicsProposer(z_dim=Z_DIM).to(self.device)
        self.P_sym = SymbolicTranslator(z_dim=Z_DIM).to(self.device)
        self.F = ForwardCA(z_dim=Z_DIM).to(self.device)
        self.B = BackwardUNet(z_dim=Z_DIM).to(self.device)

        self.opt_s1 = torch.optim.Adam(
            list(self.P.parameters()) + list(self.F.parameters()), lr=2e-3
        )
        self.opt_s2 = torch.optim.Adam(self.P_sym.parameters(), lr=3e-3)
        self.opt_s2_joint = torch.optim.Adam(
            list(self.P.parameters()) + list(self.P_sym.parameters()), lr=1e-3
        )
        self.opt_s3 = torch.optim.Adam(self.B.parameters(), lr=2e-3)

    def reset_all(self) -> str:
        self._build_models()
        self.stage1_steps = 0
        self.stage2_steps = 0
        self.stage3_steps = 0
        self.history = {"s1_mse": [], "s2_acc": [], "s3_loss": []}
        return "Reset all 4 models and optimizers."

    def device_summary(self) -> str:
        if self.device.type == "cuda":
            name = torch.cuda.get_device_name(self.device)
            return f"CUDA ({name})"
        return self.device.type.upper()

    # -----------------------------------------------------------------------
    # Stage 1: Train P + F (Forward World Model on variable-length trajectories)
    # -----------------------------------------------------------------------
    def train_stage1(
        self,
        steps: int = 300,
        num_rules: int = 8,
        trajs_per_rule: int = 4,
        min_T: Optional[int] = None,
        max_T: Optional[int] = None,
        fwd_window: Optional[int] = None,
        kl_weight: float = 1e-3,
        cons_weight: float = 0.05,
        online_prob: float = 0.65,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> dict:
        if min_T is not None:
            self.min_T = max(2, int(min_T))
        if max_T is not None:
            self.max_T = max(self.min_T, int(max_T))
        if fwd_window is not None:
            self.fwd_window = max(2, int(fwd_window))

        self.P.train()
        self.F.train()

        mse_vals, kl_vals, cons_vals, len_vals = [], [], [], []
        for s in range(1, steps + 1):
            batch = self.zoo.sample_batch(
                num_rules=num_rules,
                trajs_per_rule=trajs_per_rule,
                grid_size=self.grid_size,
                min_T=self.min_T,
                max_T=self.max_T,
                trim_tails=True,
                split="train",
                online_prob=online_prob,
                save_online=(s % 25 == 0),
                device=self.device,
            )
            clips = batch["clips"]
            lengths = batch["lengths"]

            # P sees a masked variable-length slice (never padded/duplicate tail frames)
            p_clips, p_mask = self._slice_for_p(clips, lengths, self.p_max_T)
            # F trains on a short truncated window starting anywhere along the trajectory
            win_clips, win_mask = self._sample_fwd_window(clips, lengths, self.fwd_window)
            W_steps = win_clips.shape[1] - 1

            self.opt_s1.zero_grad(set_to_none=True)
            z, mu, log_var = self.P(p_clips, trans_mask=p_mask)
            pred_win = self.F.rollout(win_clips[:, 0], z, steps=W_steps)

            # Masked rollout MSE across the truncated window G_{s+1}..G_{s+W}
            sq_err = (pred_win[:, 1:] - win_clips[:, 1:]).pow(2) * win_mask
            denom = (win_mask.sum() * sq_err.shape[2] * sq_err.shape[3] * sq_err.shape[4]).clamp(min=1.0)
            rollout_mse = sq_err.sum() / denom

            # Gentle KL regularization toward N(0, I)
            kl = -0.5 * (1.0 + log_var - mu.pow(2) - log_var.exp()).sum(dim=-1).mean()

            # Pull latent rule embeddings of different seeds from the SAME rule together
            mu_grp = mu.view(num_rules, trajs_per_rule, -1)
            mu_mean = mu_grp.mean(dim=1, keepdim=True)
            cons = (mu_grp - mu_mean).pow(2).mean()

            loss = rollout_mse + kl_weight * kl + cons_weight * cons
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.P.parameters()) + list(self.F.parameters()), 2.0
            )
            self.opt_s1.step()

            self.stage1_steps += 1
            mse_vals.append(rollout_mse.item())
            kl_vals.append(kl.item())
            cons_vals.append(cons.item())
            len_vals.append(lengths.float().mean().item())

            if progress_cb and (s % max(1, steps // 20) == 0 or s == steps):
                progress_cb(
                    s / steps,
                    f"Stage 1 step {s}/{steps} | MSE={rollout_mse.item():.4f} | AvgLen={len_vals[-1]:.1f}",
                )

        self.zoo.save()
        avg_mse = float(np.mean(mse_vals[-40:]))
        self.last_avg_trimmed_len = float(np.mean(len_vals[-40:]))
        self.history["s1_mse"].append(avg_mse)
        return {
            "steps_done": self.stage1_steps,
            "rollout_mse": avg_mse,
            "kl": float(np.mean(kl_vals[-40:])),
            "consistency": float(np.mean(cons_vals[-40:])),
            "avg_trimmed_len": self.last_avg_trimmed_len,
        }

    # -----------------------------------------------------------------------
    # Stage 2: Train P_sym (Independent Probe or Joint Fine-Tune)
    # -----------------------------------------------------------------------
    def train_stage2(
        self,
        steps: int = 200,
        detach_p: bool = True,
        num_rules: int = 12,
        trajs_per_rule: int = 2,
        min_T: Optional[int] = None,
        max_T: Optional[int] = None,
        online_prob: float = 0.65,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> dict:
        if min_T is not None:
            self.min_T = max(2, int(min_T))
        if max_T is not None:
            self.max_T = max(self.min_T, int(max_T))

        self.P_sym.train()
        if detach_p:
            self.P.eval()
            opt = self.opt_s2
        else:
            self.P.train()
            opt = self.opt_s2_joint

        loss_vals, b_accs, s_accs, t_maes, len_vals = [], [], [], [], []
        for s in range(1, steps + 1):
            batch = self.zoo.sample_batch(
                num_rules=num_rules,
                trajs_per_rule=trajs_per_rule,
                grid_size=self.grid_size,
                min_T=self.min_T,
                max_T=self.max_T,
                trim_tails=True,
                split="train",
                online_prob=online_prob,
                save_online=False,
                device=self.device,
            )
            clips = batch["clips"]
            lengths = batch["lengths"]
            p_clips, p_mask = self._slice_for_p(clips, lengths, self.p_max_T)
            b_true = batch["birth_op"]
            s_true = batch["survive_op"]
            t_true = batch["thresholds"]

            opt.zero_grad(set_to_none=True)
            if detach_p:
                with torch.no_grad():
                    mu, _ = self.P.encode(p_clips, trans_mask=p_mask)
                z = mu
            else:
                z, mu, _ = self.P(p_clips, trans_mask=p_mask)

            b_logits, s_logits, t_pred = self.P_sym(z)
            loss_b = F.cross_entropy(b_logits, b_true)
            loss_s = F.cross_entropy(s_logits, s_true)
            loss_t = F.smooth_l1_loss(t_pred, t_true)
            loss = loss_b + loss_s + 5.0 * loss_t

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.P_sym.parameters() if detach_p
                else list(self.P.parameters()) + list(self.P_sym.parameters()),
                2.0,
            )
            opt.step()

            self.stage2_steps += 1
            loss_vals.append(loss.item())
            b_accs.append((b_logits.argmax(-1) == b_true).float().mean().item())
            s_accs.append((s_logits.argmax(-1) == s_true).float().mean().item())
            t_maes.append((t_pred - t_true).abs().mean().item())
            len_vals.append(lengths.float().mean().item())

            if progress_cb and (s % max(1, steps // 20) == 0 or s == steps):
                acc = 0.5 * (b_accs[-1] + s_accs[-1])
                progress_cb(
                    s / steps,
                    f"Stage 2 step {s}/{steps} | OpAcc={acc * 100:.1f}% | ThreshMAE={t_maes[-1]:.3f}",
                )

        avg_acc = 0.5 * (float(np.mean(b_accs[-30:])) + float(np.mean(s_accs[-30:])))
        self.last_avg_trimmed_len = float(np.mean(len_vals[-30:]))
        self.history["s2_acc"].append(avg_acc)
        return {
            "steps_done": self.stage2_steps,
            "mode": "Independent Probe (P frozen)" if detach_p else "Joint Fine-Tune (P+P_sym)",
            "loss": float(np.mean(loss_vals[-30:])),
            "birth_acc": float(np.mean(b_accs[-30:])),
            "survive_acc": float(np.mean(s_accs[-30:])),
            "thresh_mae": float(np.mean(t_maes[-30:])),
            "avg_trimmed_len": self.last_avg_trimmed_len,
        }

    # -----------------------------------------------------------------------
    # Stage 3: Train B (Fixed N-Step Backward Inverter on full trimmed horizon)
    # -----------------------------------------------------------------------
    def train_stage3(
        self,
        steps: int = 300,
        backward_N: Optional[int] = None,
        loss_mode: str = "cycle",
        num_rules: int = 8,
        trajs_per_rule: int = 4,
        min_T: Optional[int] = None,
        max_T: Optional[int] = None,
        sparsity_weight: float = 0.02,
        div_weight: float = 0.05,
        div_margin: float = 0.08,
        online_prob: float = 0.65,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> dict:
        if min_T is not None:
            self.min_T = max(2, int(min_T))
        if max_T is not None:
            self.max_T = max(self.min_T, int(max_T))
        if backward_N is not None:
            self.backward_N = max(1, min(self.max_T, int(backward_N)))
        N = self.backward_N
        self.last_stage3_mode = loss_mode

        self.P.eval()
        self.F.eval()
        self.B.train()

        tot_vals, cyc_vals, sup_vals, div_vals, len_vals = [], [], [], [], []
        for s in range(1, steps + 1):
            batch = self.zoo.sample_batch(
                num_rules=num_rules,
                trajs_per_rule=trajs_per_rule,
                grid_size=self.grid_size,
                min_T=max(self.min_T, N),
                max_T=max(self.max_T, N),
                trim_tails=True,
                split="train",
                online_prob=online_prob,
                save_online=False,
                device=self.device,
            )
            clips = batch["clips"]
            lengths = batch["lengths"]
            B_size = clips.shape[0]

            p_clips, p_mask = self._slice_for_p(clips, lengths, self.p_max_T)
            with torch.no_grad():
                z, _ = self.P.encode(p_clips, trans_mask=p_mask)

            # Pick a random valid target step t in [N, lengths[b] - 1] (late-stage patterns included!)
            t_idx = torch.zeros(B_size, dtype=torch.long, device=self.device)
            p_idx = torch.zeros(B_size, dtype=torch.long, device=self.device)
            valid_mask = torch.ones(B_size, 1, 1, 1, device=self.device)
            for b in range(B_size):
                last = int(lengths[b].item()) - 1
                if last >= N:
                    t_b = int(torch.randint(N, last + 1, (1,)).item())
                    t_idx[b] = t_b
                    p_idx[b] = t_b - N
                else:
                    # Trimmed super early (< N steps); skip from loss weighting
                    t_idx[b] = max(1, last)
                    p_idx[b] = 0
                    valid_mask[b] = 0.0

            if valid_mask.sum().item() == 0:
                continue

            row_idx = torch.arange(B_size, device=self.device)
            target = clips[row_idx, t_idx]  # [B, 1, H, W]
            true_past = clips[row_idx, p_idx]  # [B, 1, H, W]
            is_g0 = ((p_idx == 0).float().view(B_size, 1, 1, 1)) * valid_mask
            w_norm = valid_mask.sum() * target.shape[-2] * target.shape[-1]

            eps1 = torch.randn_like(target)
            pred_past1 = self.B(target, eps1, z)

            self.opt_s3.zero_grad(set_to_none=True)

            if loss_mode == "supervised":
                sup_loss = ((pred_past1 - true_past).pow(2) * valid_mask).sum() / w_norm
                cyc_loss = torch.tensor(0.0, device=self.device)
                div_loss = torch.tensor(0.0, device=self.device)
                loss = sup_loss
            else:
                # Cycle-consistency: roll F forward N steps
                replay1 = self.F.rollout(pred_past1, z, steps=N)[:, -1]
                cyc_loss = ((replay1 - target).pow(2) * valid_mask).sum() / w_norm

                # Diversity across a second eps draw (bounded hinge avoids exploding junk)
                eps2 = torch.randn_like(target)
                pred_past2 = self.B(target, eps2, z)
                pair_dist = (pred_past1 - pred_past2).abs().mean(dim=(1, 2, 3))
                div_loss = (F.relu(div_margin - pair_dist) * valid_mask.view(B_size)).sum() / valid_mask.sum()

                # Apply L1 sparsity ONLY when predicting G_0 (intermediate states aren't sparse dots)
                if is_g0.sum() > 0:
                    sparse_loss = (pred_past1.abs() * is_g0).sum() / (
                        is_g0.sum() * target.shape[-2] * target.shape[-1]
                    )
                else:
                    sparse_loss = torch.tensor(0.0, device=self.device)

                if loss_mode == "hybrid":
                    sup_loss = ((pred_past1 - true_past).pow(2) * valid_mask).sum() / w_norm
                    loss = cyc_loss + 0.25 * sup_loss + sparsity_weight * sparse_loss + div_weight * div_loss
                else:  # "cycle"
                    sup_loss = ((pred_past1.detach() - true_past).pow(2) * valid_mask).sum() / w_norm
                    loss = cyc_loss + sparsity_weight * sparse_loss + div_weight * div_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.B.parameters(), 2.0)
            self.opt_s3.step()

            self.stage3_steps += 1
            tot_vals.append(loss.item())
            cyc_vals.append(cyc_loss.item())
            sup_vals.append(sup_loss.item())
            div_vals.append(div_loss.item())
            len_vals.append(lengths.float().mean().item())

            if progress_cb and (s % max(1, steps // 20) == 0 or s == steps):
                progress_cb(
                    s / steps,
                    f"Stage 3 ({loss_mode}, N={N}) step {s}/{steps} | Loss={loss.item():.4f} | AvgLen={len_vals[-1]:.1f}",
                )

        avg_loss = float(np.mean(tot_vals[-30:])) if tot_vals else 0.0
        self.last_avg_trimmed_len = float(np.mean(len_vals[-30:])) if len_vals else 0.0
        self.history["s3_loss"].append(avg_loss)
        return {
            "steps_done": self.stage3_steps,
            "mode": loss_mode,
            "backward_N": N,
            "total_loss": avg_loss,
            "cycle_mse": float(np.mean(cyc_vals[-30:])) if cyc_vals else 0.0,
            "sup_mse": float(np.mean(sup_vals[-30:])) if sup_vals else 0.0,
            "div_loss": float(np.mean(div_vals[-30:])) if div_vals else 0.0,
            "avg_trimmed_len": self.last_avg_trimmed_len,
        }

    # -----------------------------------------------------------------------
    # Evaluation & Diagnostics
    # -----------------------------------------------------------------------
    @torch.no_grad()
    def evaluate_metrics(self, split: str = "test", num_rules: int = 12) -> dict:
        self.P.eval()
        self.P_sym.eval()
        self.F.eval()
        batch = self.zoo.sample_batch(
            num_rules=num_rules,
            trajs_per_rule=2,
            grid_size=self.grid_size,
            T=self.T,
            split=split,
            online_prob=0.0,
            save_online=False,
            device=self.device,
        )
        clips = batch["clips"]
        z, _ = self.P.encode(clips)
        pred_clips = self.F.rollout(clips[:, 0], z, steps=self.T)
        rollout_mse = F.mse_loss(pred_clips[:, 1:], clips[:, 1:]).item()

        b_logits, s_logits, t_pred = self.P_sym(z)
        b_acc = (b_logits.argmax(-1) == batch["birth_op"]).float().mean().item()
        s_acc = (s_logits.argmax(-1) == batch["survive_op"]).float().mean().item()
        t_mae = (t_pred - batch["thresholds"]).abs().mean().item()

        return {
            "split": split,
            "rollout_mse": rollout_mse,
            "birth_acc": b_acc,
            "survive_acc": s_acc,
            "thresh_mae": t_mae,
            "sample_true_rule": batch["rules"][0].to_readable(),
            "sample_pred_rule": self.P_sym.to_readable_string(z, 0),
        }

    @torch.no_grad()
    def sample_lab_visuals(self, split: str = "test", n_examples: int = 4) -> dict:
        """Sample visual strips for Tab 1 (forward replay + backward comparison)."""
        self.P.eval()
        self.P_sym.eval()
        self.F.eval()
        self.B.eval()
        N = self.backward_N

        batch = self.zoo.sample_batch(
            num_rules=n_examples,
            trajs_per_rule=1,
            grid_size=self.grid_size,
            T=self.T,
            split=split,
            online_prob=0.0,
            save_online=False,
            device=self.device,
        )
        clips = batch["clips"]  # [n, T+1, 1, H, W]
        z, _ = self.P.encode(clips)
        fwd_pred = self.F.rollout(clips[:, 0], z, steps=self.T)
        pred_rules = self.P_sym.to_readable_list(z)

        # Evaluate B jumping N steps back from G_T -> G_{T-N}
        t_target = self.T
        p_idx = t_target - N
        target = clips[:, t_target]
        true_past = clips[:, p_idx]
        eps = torch.randn_like(target)
        b_guess = self.B(target, eps, z)
        replay = self.F.rollout(b_guess, z, steps=N)[:, -1]

        examples = []
        for i in range(n_examples):
            examples.append({
                "true_past": true_past[i, 0].cpu().numpy(),
                "b_guess": b_guess[i, 0].cpu().numpy(),
                "replay": replay[i, 0].cpu().numpy(),
                "target": target[i, 0].cpu().numpy(),
                "cycle_mse": F.mse_loss(replay[i], target[i]).item(),
                "sup_mse": F.mse_loss(b_guess[i], true_past[i]).item(),
                "true_rule": batch["rules"][i].to_readable(),
                "pred_rule": pred_rules[i],
                "rule_name": batch["rules"][i].name,
                "t_target": t_target,
                "p_idx": p_idx,
            })

        return {
            "true_clip": clips[0, :, 0].cpu().numpy(),
            "pred_clip": fwd_pred[0, :, 0].cpu().numpy(),
            "examples": examples,
            "backward_N": N,
        }

    # -----------------------------------------------------------------------
    # Tab 2 Inference: Mode 1 (Known Rule via P) + Mode 2 (Scaffold)
    # -----------------------------------------------------------------------
    @torch.no_grad()
    def encode_rule_z(self, rule: SymbolicRule, n_ref: int = 8) -> torch.Tensor:
        """Estimate canonical rule vector z from reference rollouts via P."""
        self.P.eval()
        g0 = sample_seed_grids(n_ref, grid_size=self.grid_size, device=self.device)
        clips = rollout_rules_batch(g0, [rule] * n_ref, T=self.T)
        mu, _ = self.P.encode(clips)
        return mu.mean(dim=0, keepdim=True)  # [1, Z_DIM]

    @torch.no_grad()
    def run_known_rule_inversion(
        self,
        target_grid_np: np.ndarray,
        rule: SymbolicRule,
        n_candidates: int = 4,
        N: Optional[int] = None,
    ) -> dict:
        """Mode 1: Encode `rule` with P, propose diverse ancestors with B, replay F^N."""
        self.P_sym.eval()
        self.F.eval()
        self.B.eval()

        steps_back = max(1, min(self.T, int(N or self.backward_N)))
        z = self.encode_rule_z(rule, n_ref=8)  # [1, Z_DIM]
        z_rep = z.expand(n_candidates, -1)

        target = torch.tensor(
            target_grid_np, dtype=torch.float32, device=self.device
        ).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
        target_rep = target.expand(n_candidates, -1, -1, -1)

        eps = torch.randn_like(target_rep)
        guesses = self.B(target_rep, eps, z_rep)  # [K, 1, H, W]
        histories = self.F.rollout(guesses, z_rep, steps=steps_back)  # [K, N+1, 1, H, W]
        replays = histories[:, -1]

        mses = (replays - target_rep).pow(2).mean(dim=(1, 2, 3))
        order = torch.argsort(mses).tolist()

        candidates = []
        for idx in order:
            candidates.append({
                "guess": guesses[idx, 0].cpu().numpy(),
                "replay": replays[idx, 0].cpu().numpy(),
                "history": histories[idx, :, 0].cpu().numpy(),
                "mse": float(mses[idx].item()),
            })

        return {
            "mode": "Known Rule (P)",
            "true_rule": rule.to_readable(),
            "pred_rule": self.P_sym.to_readable_string(z, 0),
            "steps_back": steps_back,
            "target": target_grid_np.astype(np.float32),
            "candidates": candidates,
        }

    def infer_and_adapt_scaffold(
        self,
        target_grid_np: np.ndarray,
        steps: int = 40,
        n_candidates: int = 4,
        N: Optional[int] = None,
    ) -> dict:
        """Mode 2 Scaffold (no LoRA): optimize z directly against F^N(B(target, eps, z), z)."""
        self.P_sym.eval()
        self.F.eval()
        self.B.eval()

        steps_back = max(1, min(self.T, int(N or self.backward_N)))
        target = torch.tensor(
            target_grid_np, dtype=torch.float32, device=self.device
        ).unsqueeze(0).unsqueeze(0)
        target_rep = target.expand(n_candidates, -1, -1, -1)
        eps = torch.randn_like(target_rep)

        z_param = torch.zeros(1, Z_DIM, device=self.device, requires_grad=True)
        opt = torch.optim.Adam([z_param], lr=0.08)

        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            z_rep = z_param.expand(n_candidates, -1)
            guesses = self.B(target_rep, eps, z_rep)
            replays = self.F.rollout(guesses, z_rep, steps=steps_back)[:, -1]
            loss = F.mse_loss(replays, target_rep) + 1e-3 * z_param.pow(2).mean()
            loss.backward()
            opt.step()

        with torch.no_grad():
            z_final = z_param.detach()
            z_rep = z_final.expand(n_candidates, -1)
            guesses = self.B(target_rep, eps, z_rep)
            histories = self.F.rollout(guesses, z_rep, steps=steps_back)
            replays = histories[:, -1]
            mses = (replays - target_rep).pow(2).mean(dim=(1, 2, 3))
            order = torch.argsort(mses).tolist()

            candidates = [
                {
                    "guess": guesses[idx, 0].cpu().numpy(),
                    "replay": replays[idx, 0].cpu().numpy(),
                    "history": histories[idx, :, 0].cpu().numpy(),
                    "mse": float(mses[idx].item()),
                }
                for idx in order
            ]

        return {
            "mode": "Discover Rule (Scaffold — optimize z, no LoRA)",
            "true_rule": "(Unknown — user drawing)",
            "pred_rule": self.P_sym.to_readable_string(z_final, 0),
            "steps_back": steps_back,
            "target": target_grid_np.astype(np.float32),
            "candidates": candidates,
        }

    # -----------------------------------------------------------------------
    # Checkpointing
    # -----------------------------------------------------------------------
    def save_checkpoint(self, path: Path = DEFAULT_CKPT_PATH) -> str:
        payload = {
            "P": self.P.state_dict(),
            "P_sym": self.P_sym.state_dict(),
            "F": self.F.state_dict(),
            "B": self.B.state_dict(),
            "opt_s1": self.opt_s1.state_dict(),
            "opt_s2": self.opt_s2.state_dict(),
            "opt_s2_joint": self.opt_s2_joint.state_dict(),
            "opt_s3": self.opt_s3.state_dict(),
            "stage1_steps": self.stage1_steps,
            "stage2_steps": self.stage2_steps,
            "stage3_steps": self.stage3_steps,
            "backward_N": self.backward_N,
            "min_T": self.min_T,
            "max_T": self.max_T,
            "fwd_window": self.fwd_window,
            "last_avg_trimmed_len": self.last_avg_trimmed_len,
            "last_stage3_mode": self.last_stage3_mode,
            "history": self.history,
        }
        torch.save(payload, path)
        self.zoo.save()
        return f"Saved checkpoint to {path.name} and rule zoo ({len(self.zoo.train_rules)} train / {len(self.zoo.test_rules)} held-out)."

    def load_checkpoint(self, path: Path = DEFAULT_CKPT_PATH) -> str:
        if not Path(path).exists():
            return f"No checkpoint found at {path.name}."
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.P.load_state_dict(payload["P"])
        self.P_sym.load_state_dict(payload["P_sym"])
        self.F.load_state_dict(payload["F"])
        self.B.load_state_dict(payload["B"])
        self.opt_s1.load_state_dict(payload["opt_s1"])
        self.opt_s2.load_state_dict(payload["opt_s2"])
        self.opt_s2_joint.load_state_dict(payload["opt_s2_joint"])
        self.opt_s3.load_state_dict(payload["opt_s3"])
        self.stage1_steps = int(payload.get("stage1_steps", 0))
        self.stage2_steps = int(payload.get("stage2_steps", 0))
        self.stage3_steps = int(payload.get("stage3_steps", 0))
        self.backward_N = int(payload.get("backward_N", self.backward_N))
        self.min_T = int(payload.get("min_T", self.min_T))
        self.max_T = int(payload.get("max_T", self.max_T))
        self.fwd_window = int(payload.get("fwd_window", self.fwd_window))
        self.last_avg_trimmed_len = float(payload.get("last_avg_trimmed_len", 0.0))
        self.last_stage3_mode = str(payload.get("last_stage3_mode", "cycle"))
        self.history = payload.get("history", self.history)
        return (
            f"Loaded {path.name} — S1: {self.stage1_steps}, S2: {self.stage2_steps}, "
            f"S3: {self.stage3_steps} (T={self.min_T}..{self.max_T}, W={self.fwd_window}, N={self.backward_N}, {self.last_stage3_mode})."
        )
