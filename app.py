"""2-Tab Interactive Gradio Dashboard for the Neuro-Symbolic CA Sandbox.

Tab 1 — Training & Physics Lab:
    * Train Stage 1 (P + F), Stage 2 (P_sym independent probe or joint),
      and Stage 3 (B fixed N-step inverter with Cycle / Supervised / Hybrid toggle).
    * Inspect held-out unseen rule metrics, forward rollout strip (G_0..G_8),
      and 4-column backward comparison gallery [True Past | B Guess | F^N(B) | Target].
    * Save / load checkpoints and inspect saved online/curated rule zoo counts.

Tab 2 — Draw & Time-Reverse Sandbox:
    * Mode 1 (Active): Known Rule via P (pick train or held-out unseen rule).
    * Mode 2 (Scaffold): Discover Rule by optimizing z directly (no LoRA).
    * Crisp resolution-agnostic clickable binary grid (16x16, 32x32, 64x64)
      with Draw/Erase/Brush, Clear, Preset Shapes, and "Simulate Selected Rule".
    * 4-way diverse ancestor gallery + interactive time-step slider (t = 0..N).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Tuple

# Keep matplotlib cache writable in sandboxed / restricted environments
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_nca_cache")

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data import rollout_rules_batch, sample_seed_grids
from train import SandboxTrainer

# ---------------------------------------------------------------------------
# Global Trainer Instance
# ---------------------------------------------------------------------------

TRAINER = SandboxTrainer(T=8, backward_N=4, grid_size=16)

# Display constants for crisp pixel rendering
CANVAS_PX = 384
COLOR_BG = np.array([15, 20, 32], dtype=np.uint8)
COLOR_GRID = np.array([34, 44, 66], dtype=np.uint8)
COLOR_CELL = np.array([56, 224, 196], dtype=np.uint8)


# ---------------------------------------------------------------------------
# Rendering Helpers
# ---------------------------------------------------------------------------

def _fig_to_rgb(fig: plt.Figure) -> np.ndarray:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    rgb = buf[:, :, :3].copy()
    plt.close(fig)
    return rgb


def render_canvas(grid: np.ndarray, size_px: int = CANVAS_PX) -> np.ndarray:
    """Render a [H, W] continuous grid in [0, 1] as a crisp RGB pixel canvas."""
    H, W = grid.shape
    cell = max(1, size_px // max(H, W))
    img_h, img_w = H * cell, W * cell

    val = np.clip(grid, 0.0, 1.0)
    rgb = (
        COLOR_BG[None, None, :] * (1.0 - val[:, :, None])
        + COLOR_CELL[None, None, :] * val[:, :, None]
    ).astype(np.uint8)

    big = np.repeat(np.repeat(rgb, cell, axis=0), cell, axis=1)
    if cell >= 4:
        big[::cell, :, :] = COLOR_GRID
        big[:, ::cell, :] = COLOR_GRID
    return big


def render_backward_comparison(visuals: dict) -> np.ndarray:
    """4-column comparison: [True Past | B Guess | F^N(B) Replay | Target]."""
    examples = visuals["examples"]
    N = visuals["backward_N"]
    n_rows = len(examples)

    fig, axes = plt.subplots(
        n_rows, 4, figsize=(10.4, 2.55 * n_rows), dpi=110,
        facecolor="#0f1420",
    )
    if n_rows == 1:
        axes = axes[None, :]

    col_titles = [
        f"True Past G_{{T-{N}}}",
        "B Guess",
        f"F^{N}(B) Replay",
        "True Target G_T",
    ]
    for c, title in enumerate(col_titles):
        axes[0, c].set_title(title, color="#e6edf7", fontsize=10, pad=8)

    for r, ex in enumerate(examples):
        imgs = [ex["true_past"], ex["b_guess"], ex["replay"], ex["target"]]
        subtitles = [
            f"t={ex['p_idx']}",
            f"Sup MSE {ex['sup_mse']:.4f}",
            f"Cyc MSE {ex['cycle_mse']:.4f}",
            f"t={ex['t_target']}",
        ]
        for c, (img, sub) in enumerate(zip(imgs, subtitles)):
            ax = axes[r, c]
            ax.imshow(img, vmin=0.0, vmax=1.0, cmap="magma", interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#2c3750")
            ax.set_xlabel(sub, color="#9fb0c9", fontsize=8, labelpad=3)

        rule_tag = ex["rule_name"] or f"Rule {r + 1}"
        axes[r, 0].set_ylabel(
            f"{rule_tag}\nT: {ex['true_rule']}\nP: {ex['pred_rule']}",
            color="#cdd9ec",
            fontsize=6.5,
            rotation=0,
            ha="right",
            va="center",
            labelpad=8,
        )

    fig.subplots_adjust(left=0.31, right=0.98, top=0.91, bottom=0.06, wspace=0.14, hspace=0.34)
    return _fig_to_rgb(fig)


def render_forward_strip(true_clip: np.ndarray, pred_clip: np.ndarray) -> np.ndarray:
    """2-row strip showing ground truth G_0..G_T vs ForwardCA F rollout."""
    Tp1 = true_clip.shape[0]
    fig, axes = plt.subplots(2, Tp1, figsize=(1.25 * Tp1, 2.9), dpi=110, facecolor="#0f1420")

    for t in range(Tp1):
        axes[0, t].imshow(true_clip[t], vmin=0.0, vmax=1.0, cmap="viridis", interpolation="nearest")
        axes[1, t].imshow(pred_clip[t], vmin=0.0, vmax=1.0, cmap="viridis", interpolation="nearest")
        axes[0, t].set_title(f"t={t}", color="#e6edf7", fontsize=8, pad=3)
        for row in (0, 1):
            axes[row, t].set_xticks([])
            axes[row, t].set_yticks([])
            for spine in axes[row, t].spines.values():
                spine.set_edgecolor("#2c3750")

    axes[0, 0].set_ylabel("True CA", color="#cdd9ec", fontsize=9, labelpad=6)
    axes[1, 0].set_ylabel("F(z) Pred", color="#56e0c4", fontsize=9, labelpad=6)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.86, bottom=0.04, wspace=0.08, hspace=0.14)
    return _fig_to_rgb(fig)


def render_candidates_gallery(result: dict) -> np.ndarray:
    """4-way gallery showing each diverse ancestor guess next to its F^N replay."""
    cands = result["candidates"]
    target = result["target"]
    N = result["steps_back"]
    K = len(cands)

    fig, axes = plt.subplots(K, 3, figsize=(6.8, 2.25 * K), dpi=110, facecolor="#0f1420")
    if K == 1:
        axes = axes[None, :]

    headers = [f"Candidate Ancestor (t=-{N})", f"F^{N} Replay", "Your Target"]
    for c, h in enumerate(headers):
        axes[0, c].set_title(h, color="#e6edf7", fontsize=9.5, pad=6)

    for r, cand in enumerate(cands):
        imgs = [cand["guess"], cand["replay"], target]
        for c, img in enumerate(imgs):
            ax = axes[r, c]
            ax.imshow(img, vmin=0.0, vmax=1.0, cmap="magma", interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#2c3750")
        tag = f"#{r + 1} (WINNER)" if r == 0 else f"#{r + 1}"
        axes[r, 0].set_ylabel(
            f"{tag}\nMSE {cand['mse']:.4f}",
            color="#56e0c4" if r == 0 else "#cdd9ec",
            fontsize=8.5,
            rotation=0,
            ha="right",
            va="center",
            labelpad=8,
        )

    fig.subplots_adjust(left=0.22, right=0.98, top=0.92, bottom=0.03, wspace=0.12, hspace=0.18)
    return _fig_to_rgb(fig)


def render_single_frame(frame: np.ndarray, title: str = "") -> np.ndarray:
    fig, ax = plt.subplots(1, 1, figsize=(3.6, 3.6), dpi=110, facecolor="#0f1420")
    ax.imshow(frame, vmin=0.0, vmax=1.0, cmap="magma", interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#56e0c4")
        spine.set_linewidth(1.5)
    if title:
        ax.set_title(title, color="#e6edf7", fontsize=10, pad=6)
    fig.subplots_adjust(left=0.04, right=0.96, top=0.89, bottom=0.04)
    return _fig_to_rgb(fig)


# ---------------------------------------------------------------------------
# Status Formatting
# ---------------------------------------------------------------------------

def _status_markdown(extra: str = "") -> str:
    ev_test = TRAINER.evaluate_metrics(split="test", num_rules=8)
    lines = [
        f"**Device:** `{TRAINER.device_summary()}` &nbsp;|&nbsp; "
        f"**Zoo:** `{len(TRAINER.zoo.train_rules)}` train / `{len(TRAINER.zoo.test_rules)}` held-out unseen",
        f"**Steps:** Stage 1 (`P+F`) = `{TRAINER.stage1_steps}` &nbsp;|&nbsp; "
        f"Stage 2 (`P_sym`) = `{TRAINER.stage2_steps}` &nbsp;|&nbsp; "
        f"Stage 3 (`B`, `N={TRAINER.backward_N}`, `{TRAINER.last_stage3_mode}`) = `{TRAINER.stage3_steps}` &nbsp;|&nbsp; "
        f"**Traj:** `T={TRAINER.min_T}..{TRAINER.max_T}` (W=`{TRAINER.fwd_window}`, avg trimmed len=`{TRAINER.last_avg_trimmed_len:.1f}`)",
        f"**Held-Out Metrics:** Forward MSE = `{ev_test['rollout_mse']:.4f}` &nbsp;|&nbsp; "
        f"`P_sym` Birth Acc = `{ev_test['birth_acc'] * 100:.1f}%` &nbsp;|&nbsp; "
        f"Survive Acc = `{ev_test['survive_acc'] * 100:.1f}%` &nbsp;|&nbsp; "
        f"Thresh MAE = `{ev_test['thresh_mae']:.3f}`",
        f"**Sample Held-Out Rule:** True: `{ev_test['sample_true_rule']}` &nbsp;→&nbsp; Pred: `{ev_test['sample_pred_rule']}`",
    ]
    if extra:
        lines.insert(0, f"> {extra}")
    return "\n\n".join(lines)


def _refresh_lab(extra: str = ""):
    visuals = TRAINER.sample_lab_visuals(split="test", n_examples=4)
    b_img = render_backward_comparison(visuals)
    f_img = render_forward_strip(visuals["true_clip"], visuals["pred_clip"])
    status = _status_markdown(extra)
    choices = TRAINER.zoo.get_rule_choices()
    return status, b_img, f_img, gr.update(choices=choices)


# ---------------------------------------------------------------------------
# Tab 1 Callbacks
# ---------------------------------------------------------------------------

def cb_run_stage1(steps: int, online_prob: float, min_T: int, max_T: int, fwd_window: int, progress=gr.Progress()):
    stats = TRAINER.train_stage1(
        steps=int(steps),
        min_T=int(min_T),
        max_T=int(max_T),
        fwd_window=int(fwd_window),
        online_prob=float(online_prob),
        progress_cb=lambda frac, msg: progress(frac, desc=msg),
    )
    msg = (
        f"Stage 1 finished (+{int(steps)} steps, total {stats['steps_done']}): "
        f"MSE={stats['rollout_mse']:.4f}, KL={stats['kl']:.2f}, AvgTrimLen={stats['avg_trimmed_len']:.1f}"
    )
    return _refresh_lab(msg)


def cb_run_stage2(steps: int, detach_p: bool, online_prob: float, min_T: int, max_T: int, progress=gr.Progress()):
    stats = TRAINER.train_stage2(
        steps=int(steps),
        detach_p=bool(detach_p),
        min_T=int(min_T),
        max_T=int(max_T),
        online_prob=float(online_prob),
        progress_cb=lambda frac, msg: progress(frac, desc=msg),
    )
    msg = (
        f"Stage 2 [{stats['mode']}] finished (+{int(steps)} steps, total {stats['steps_done']}): "
        f"BirthAcc={stats['birth_acc']*100:.1f}%, SurvAcc={stats['survive_acc']*100:.1f}%, "
        f"ThreshMAE={stats['thresh_mae']:.3f}, AvgTrimLen={stats['avg_trimmed_len']:.1f}"
    )
    return _refresh_lab(msg)


def cb_run_stage3(
    steps: int,
    backward_N: int,
    loss_mode: str,
    sparsity_w: float,
    div_w: float,
    online_prob: float,
    min_T: int,
    max_T: int,
    progress=gr.Progress(),
):
    stats = TRAINER.train_stage3(
        steps=int(steps),
        backward_N=int(backward_N),
        loss_mode=str(loss_mode),
        min_T=int(min_T),
        max_T=int(max_T),
        sparsity_weight=float(sparsity_w),
        div_weight=float(div_w),
        online_prob=float(online_prob),
        progress_cb=lambda frac, msg: progress(frac, desc=msg),
    )
    msg = (
        f"Stage 3 [{stats['mode']}, N={stats['backward_N']}] finished (+{int(steps)} steps): "
        f"Loss={stats['total_loss']:.4f}, CycleMSE={stats['cycle_mse']:.4f}, "
        f"SupMSE={stats['sup_mse']:.4f}, AvgTrimLen={stats['avg_trimmed_len']:.1f}"
    )
    return _refresh_lab(msg)


def cb_eval_lab(split: str):
    visuals = TRAINER.sample_lab_visuals(split=split, n_examples=4)
    return (
        _status_markdown(f"Refreshed evaluation on `{split}` rules."),
        render_backward_comparison(visuals),
        render_forward_strip(visuals["true_clip"], visuals["pred_clip"]),
        gr.update(choices=TRAINER.zoo.get_rule_choices()),
    )


def cb_save_ckpt():
    msg = TRAINER.save_checkpoint()
    return _status_markdown(msg)


def cb_load_ckpt():
    msg = TRAINER.load_checkpoint()
    return _refresh_lab(msg)


def cb_reset_all():
    msg = TRAINER.reset_all()
    return _refresh_lab(msg)


# ---------------------------------------------------------------------------
# Tab 2 Canvas & Inference Callbacks
# ---------------------------------------------------------------------------

def _make_preset_grid(size: int, preset: str) -> np.ndarray:
    g = np.zeros((size, size), dtype=np.float32)
    c = size // 2
    if preset == "Cross":
        r = max(2, size // 6)
        g[c - r:c + r + 1, c] = 1.0
        g[c, c - r:c + r + 1] = 1.0
    elif preset == "Hollow Box":
        r = max(2, size // 5)
        g[c - r:c + r + 1, c - r] = 1.0
        g[c - r:c + r + 1, c + r] = 1.0
        g[c - r, c - r:c + r + 1] = 1.0
        g[c + r, c - r:c + r + 1] = 1.0
    elif preset == "Cluster Dots":
        for dy, dx in [(-1, 0), (0, -1), (0, 1), (1, 1)]:
            g[(c + dy) % size, (c + dx) % size] = 1.0
    elif preset == "Ring":
        yy, xx = np.ogrid[:size, :size]
        dist = np.sqrt((yy - c) ** 2 + (xx - c) ** 2)
        rad = max(2.5, size / 5.0)
        g[(dist >= rad - 0.8) & (dist <= rad + 0.8)] = 1.0
    return g


def cb_change_grid_size(size_str: str):
    size = int(size_str.split("x")[0])
    grid = _make_preset_grid(size, "Cluster Dots")
    return grid, render_canvas(grid)


def cb_canvas_click(
    grid: np.ndarray,
    brush_tool: str,
    brush_size: int,
    evt: gr.SelectData,
):
    if grid is None:
        grid = np.zeros((16, 16), dtype=np.float32)
    grid = grid.copy()
    H, W = grid.shape
    cell = max(1, CANVAS_PX // max(H, W))
    px_x, px_y = evt.index[0], evt.index[1]
    gx = min(W - 1, max(0, px_x // cell))
    gy = min(H - 1, max(0, px_y // cell))

    half = int(brush_size) // 2
    y0, y1 = max(0, gy - half), min(H, gy - half + int(brush_size))
    x0, x1 = max(0, gx - half), min(W, gx - half + int(brush_size))

    if brush_tool == "Toggle":
        new_val = 0.0 if grid[gy, gx] > 0.5 else 1.0
    elif brush_tool == "Draw":
        new_val = 1.0
    else:
        new_val = 0.0

    grid[y0:y1, x0:x1] = new_val
    return grid, render_canvas(grid)


def cb_clear_canvas(grid: np.ndarray):
    size = grid.shape[0] if grid is not None else 16
    new_grid = np.zeros((size, size), dtype=np.float32)
    return new_grid, render_canvas(new_grid)


def cb_load_preset(size_str: str, preset: str):
    size = int(size_str.split("x")[0])
    grid = _make_preset_grid(size, preset)
    return grid, render_canvas(grid)


@torch.no_grad()
def cb_simulate_rule_target(size_str: str, rule_choice: str, steps_fwd: int):
    size = int(size_str.split("x")[0])
    rule = TRAINER.zoo.get_rule_by_choice(rule_choice)
    g0 = sample_seed_grids(1, grid_size=size, device=TRAINER.device)
    clip = rollout_rules_batch(g0, [rule], T=int(steps_fwd))
    target = clip[0, -1, 0].cpu().numpy()
    return target, render_canvas(target)


def cb_invert_and_replay(
    grid: np.ndarray,
    mode: str,
    rule_choice: str,
    steps_back: int,
    scaffold_steps: int,
):
    if grid is None:
        return "Draw or load a pattern first.", None, None, None, gr.update(maximum=4, value=0)

    if mode.startswith("Known Rule"):
        rule = TRAINER.zoo.get_rule_by_choice(rule_choice)
        res = TRAINER.run_known_rule_inversion(
            grid, rule, n_candidates=4, N=int(steps_back)
        )
    else:
        res = TRAINER.infer_and_adapt_scaffold(
            grid, steps=int(scaffold_steps), n_candidates=4, N=int(steps_back)
        )

    winner_hist = res["candidates"][0]["history"]  # [N+1, H, W]
    N = res["steps_back"]
    formula_md = (
        f"**Mode:** {res['mode']} &nbsp;|&nbsp; **Grid:** `{grid.shape[0]}x{grid.shape[1]}` &nbsp;|&nbsp; "
        f"**Backward Jump `N`:** `{N}`\n\n"
        f"**True Rule:** `{res['true_rule']}`\n\n"
        f"**`P_sym(z)` Formula:** `{res['pred_rule']}`\n\n"
        f"**Winning Replay MSE:** `{res['candidates'][0]['mse']:.5f}`"
    )
    gallery_img = render_candidates_gallery(res)
    first_frame = render_single_frame(winner_hist[0], title=f"t = 0 (Guessed Ancestor, -{N} steps)")
    return (
        formula_md,
        gallery_img,
        winner_hist,
        first_frame,
        gr.update(maximum=N, value=0, interactive=True),
    )


def cb_scrub_step(t: int, winner_hist: Optional[np.ndarray]):
    if winner_hist is None:
        return None
    N = winner_hist.shape[0] - 1
    t = max(0, min(N, int(t)))
    label = (
        f"t = 0 (Guessed Ancestor)" if t == 0
        else (f"t = {N} (Final F^{N} Replay)" if t == N else f"t = {t} / {N}")
    )
    return render_single_frame(winner_hist[t], title=label)


# ---------------------------------------------------------------------------
# Build Gradio UI
# ---------------------------------------------------------------------------

def build_app() -> gr.Blocks:
    initial_choices = TRAINER.zoo.get_rule_choices()
    default_grid = _make_preset_grid(16, "Cluster Dots")
    init_visuals = TRAINER.sample_lab_visuals(split="test", n_examples=4)

    with gr.Blocks(title="Neuro-Symbolic CA Sandbox") as demo:
        gr.Markdown(
            "# Neuro-Symbolic Cellular Automata Sandbox\n"
            "Modular **`P` (Rule Encoder)** + **`P_sym` (Independent Symbolic Translator)** + "
            "**`F` (1-Hop Local Neural CA)** + **`B` (Fixed `N`-Step Backward U-Net)** — "
            "trained on band rules with drift & gliding, zero LoRA."
        )

        with gr.Tabs():
            # ===============================================================
            # TAB 1: Training & Physics Lab
            # ===============================================================
            with gr.Tab("Training & Physics Lab"):
                status_box = gr.Markdown(_status_markdown("Ready. Start with Stage 1 (P+F), then Stage 2 (P_sym), then Stage 3 (B)."))

                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### Stage 1 — Forward World Model (`P` + `F`)")
                        s1_steps = gr.Slider(50, 1000, value=300, step=50, label="Steps per run")
                        online_prob = gr.Slider(0.0, 1.0, value=0.65, step=0.05, label="Online New-Rule Ratio (saved to zoo)")
                        btn_s1 = gr.Button("Run Stage 1 (P + F)", variant="primary")

                    with gr.Column(scale=1):
                        gr.Markdown("### Stage 2 — Symbolic Translator (`P_sym`)")
                        s2_steps = gr.Slider(50, 600, value=200, step=50, label="Steps per run")
                        s2_detach = gr.Checkbox(value=True, label="Detach P (independent probe)")
                        btn_s2 = gr.Button("Run Stage 2 (P_sym)", variant="primary")

                    with gr.Column(scale=1):
                        gr.Markdown("### Stage 3 — Backward U-Net (`B`)")
                        s3_steps = gr.Slider(50, 1000, value=300, step=50, label="Steps per run")
                        s3_N = gr.Slider(1, 8, value=4, step=1, label="Fixed Backward Jump N")
                        s3_mode = gr.Radio(["cycle", "supervised", "hybrid"], value="cycle", label="Loss Mode")
                        with gr.Row():
                            s3_sparse = gr.Number(value=0.02, label="G0 Sparsity w", precision=3)
                            s3_div = gr.Number(value=0.05, label="Diversity w", precision=3)
                        btn_s3 = gr.Button("Run Stage 3 (B)", variant="primary")

                with gr.Row():
                    min_T_sl = gr.Slider(4, 100, value=10, step=2, label="Min Trajectory T (tails auto-trimmed)")
                    max_T_sl = gr.Slider(10, 200, value=100, step=10, label="Max Trajectory T")
                    fwd_win_sl = gr.Slider(2, 16, value=8, step=1, label="F BPTT Window W (random start)")

                with gr.Row():
                    eval_split = gr.Radio(["test", "train"], value="test", label="Visual Split")
                    btn_eval = gr.Button("Refresh Visuals")
                    btn_save = gr.Button("Save Checkpoint")
                    btn_load = gr.Button("Load Checkpoint")
                    btn_reset = gr.Button("Reset Models", variant="stop")

                gr.Markdown("### Forward Rollout Check (`True CA` vs `F(z)`)")
                fwd_plot = gr.Image(
                    value=render_forward_strip(init_visuals["true_clip"], init_visuals["pred_clip"]),
                    label="Forward Rollout (G_0 .. G_8)",
                    interactive=False,
                )

                gr.Markdown("### Backward 4-Column Comparison (`True Past | B Guess | F^N(B) Replay | True Target`)")
                bwd_plot = gr.Image(
                    value=render_backward_comparison(init_visuals),
                    label="Backward Comparison Gallery",
                    interactive=False,
                )

            # ===============================================================
            # TAB 2: Draw & Time-Reverse Sandbox
            # ===============================================================
            with gr.Tab("Draw & Time-Reverse Sandbox"):
                canvas_state = gr.State(default_grid)
                history_state = gr.State(None)

                with gr.Row():
                    with gr.Column(scale=1):
                        mode_radio = gr.Radio(
                            [
                                "Known Rule (P)",
                                "Discover Rule (Scaffold — optimize z)",
                            ],
                            value="Known Rule (P)",
                            label="Inference Mode",
                        )
                        rule_dropdown = gr.Dropdown(
                            choices=initial_choices,
                            value=initial_choices[0] if initial_choices else None,
                            label="Saved Zoo Rule (Train & Held-out Unseen)",
                        )
                        with gr.Row():
                            grid_size_radio = gr.Radio(["16x16", "32x32", "64x64"], value="16x16", label="Grid Size")
                            invert_N = gr.Slider(1, 8, value=4, step=1, label="Backward Jump N")

                        with gr.Row():
                            brush_tool = gr.Radio(["Toggle", "Draw", "Erase"], value="Toggle", label="Click Tool")
                            brush_size = gr.Slider(1, 5, value=1, step=1, label="Brush Size")

                        canvas_img = gr.Image(
                            value=render_canvas(default_grid),
                            label="Click cells to edit target pattern G_t (resolution-agnostic)",
                            interactive=False,
                            height=CANVAS_PX,
                            width=CANVAS_PX,
                        )

                        with gr.Row():
                            btn_clear = gr.Button("Clear")
                            preset_dd = gr.Dropdown(
                                ["Cluster Dots", "Cross", "Hollow Box", "Ring"],
                                value="Cross",
                                show_label=False,
                                scale=1,
                            )
                            btn_preset = gr.Button("Load Preset")

                        with gr.Row():
                            sim_steps = gr.Slider(1, 8, value=6, step=1, label="Target t (steps forward)")
                            btn_sim = gr.Button("Simulate Selected Rule")

                        scaffold_steps = gr.Slider(10, 120, value=40, step=10, label="Mode 2 Optim Steps (scaffold)")
                        btn_invert = gr.Button("Invert N Steps & Replay", variant="primary")

                    with gr.Column(scale=1):
                        formula_out = gr.Markdown(
                            "Click **Invert N Steps & Replay** to inspect 4 diverse ancestor guesses and replay the winner."
                        )
                        candidates_plot = gr.Image(label="4 Diverse Ancestor Guesses & F^N Replays", interactive=False)
                        gr.Markdown("### Step-by-Step Replay Scrubber")
                        scrub_slider = gr.Slider(0, 4, value=0, step=1, label="Time step t (0 = guessed ancestor → N = replay)", interactive=False)
                        scrub_img = gr.Image(label="Scrubbed Frame", interactive=False, height=320)

                # Wire Tab 2 Events
                grid_size_radio.change(cb_change_grid_size, [grid_size_radio], [canvas_state, canvas_img])
                canvas_img.select(cb_canvas_click, [canvas_state, brush_tool, brush_size], [canvas_state, canvas_img])
                btn_clear.click(cb_clear_canvas, [canvas_state], [canvas_state, canvas_img])
                btn_preset.click(cb_load_preset, [grid_size_radio, preset_dd], [canvas_state, canvas_img])
                btn_sim.click(cb_simulate_rule_target, [grid_size_radio, rule_dropdown, sim_steps], [canvas_state, canvas_img])
                btn_invert.click(
                    cb_invert_and_replay,
                    [canvas_state, mode_radio, rule_dropdown, invert_N, scaffold_steps],
                    [formula_out, candidates_plot, history_state, scrub_img, scrub_slider],
                )
                scrub_slider.change(cb_scrub_step, [scrub_slider, history_state], [scrub_img])

        # Wire Tab 1 Events (after rule_dropdown exists so zoo updates propagate!)
        btn_s1.click(cb_run_stage1, [s1_steps, online_prob, min_T_sl, max_T_sl, fwd_win_sl], [status_box, bwd_plot, fwd_plot, rule_dropdown])
        btn_s2.click(cb_run_stage2, [s2_steps, s2_detach, online_prob, min_T_sl, max_T_sl], [status_box, bwd_plot, fwd_plot, rule_dropdown])
        btn_s3.click(
            cb_run_stage3,
            [s3_steps, s3_N, s3_mode, s3_sparse, s3_div, online_prob, min_T_sl, max_T_sl],
            [status_box, bwd_plot, fwd_plot, rule_dropdown],
        )
        btn_eval.click(cb_eval_lab, [eval_split], [status_box, bwd_plot, fwd_plot, rule_dropdown])
        btn_save.click(cb_save_ckpt, [], [status_box])
        btn_load.click(cb_load_ckpt, [], [status_box, bwd_plot, fwd_plot, rule_dropdown])
        btn_reset.click(cb_reset_all, [], [status_box, bwd_plot, fwd_plot, rule_dropdown])

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(server_name="127.0.0.1", server_port=7860, share=False)
