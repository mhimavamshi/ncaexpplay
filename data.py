"""Synthetic Symbolic Physics Zoo for 2D Continuous Cellular Automata.

Implements smooth, differentiable Life-like band rules over 3x3 neighborhood
primitives (symmetric + directional drift/gliding kernels; no `self` spatial
kernel—`self` serves solely as the alive/dead state gate):

    B = window(conv(G_t, k_birth),   b_low, b_high, steepness)
    S = window(conv(G_t, k_survive), s_low, s_high, steepness)
    G_{t+1} = G_t * S + (1 - G_t) * B

where `window(x, low, high, k) = sigmoid(k * (x - low)) * sigmoid(k * (high - x))`.
Setting `high = max_sum + 1.0` smoothly recovers monotone `op >= low` rules.

Rules use circular (toroidal) padding so drifting and gliding patterns wrap
cleanly and behave identically across 16x16, 32x32, and 64x64 grids.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# 3x3 Neighborhood Kernels (named after the resulting motion / geometry)
# ---------------------------------------------------------------------------

KERNEL_NAMES: List[str] = [
    "sum_8",     # all 8 Moore neighbors (isotropic)
    "orth_4",    # N, S, E, W (diamond / +)
    "diag_4",    # NE, NW, SE, SW (diagonal / checkerboard parity)
    "drift_e",   # reads west column  -> pushes pattern east (right)
    "drift_w",   # reads east column  -> pushes pattern west (left)
    "drift_s",   # reads north row    -> pushes pattern south (down)
    "drift_n",   # reads south row    -> pushes pattern north (up)
    "glide_se",  # reads NW/N/W       -> glides southeast
    "glide_nw",  # reads SE/S/E       -> glides northwest
]

NUM_OPS: int = len(KERNEL_NAMES)
OP_TO_IDX = {name: i for i, name in enumerate(KERNEL_NAMES)}

_KERNEL_MATRICES = {
    "sum_8": [
        [1, 1, 1],
        [1, 0, 1],
        [1, 1, 1],
    ],
    "orth_4": [
        [0, 1, 0],
        [1, 0, 1],
        [0, 1, 0],
    ],
    "diag_4": [
        [1, 0, 1],
        [0, 0, 0],
        [1, 0, 1],
    ],
    "drift_e": [
        [1, 0, 0],
        [1, 0, 0],
        [1, 0, 0],
    ],
    "drift_w": [
        [0, 0, 1],
        [0, 0, 1],
        [0, 0, 1],
    ],
    "drift_s": [
        [1, 1, 1],
        [0, 0, 0],
        [0, 0, 0],
    ],
    "drift_n": [
        [0, 0, 0],
        [0, 0, 0],
        [1, 1, 1],
    ],
    "glide_se": [
        [1, 1, 0],
        [1, 0, 0],
        [0, 0, 0],
    ],
    "glide_nw": [
        [0, 0, 0],
        [0, 0, 1],
        [0, 1, 1],
    ],
}

# Exact maximum raw sum for each kernel when grid values are in [0, 1]
KERNEL_MAX_SUM: List[float] = [
    float(sum(sum(row) for row in _KERNEL_MATRICES[name]))
    for name in KERNEL_NAMES
]
# Upper cap representing an open ">= low" rule (keeps sigmoid > 0.99 at max_sum)
OPEN_MARGIN: float = 1.0
KERNEL_NORM_SCALE: List[float] = [m + OPEN_MARGIN for m in KERNEL_MAX_SUM]

_KERNEL_CACHE: dict[torch.device, torch.Tensor] = {}


def get_kernel_bank(device: torch.device) -> torch.Tensor:
    """Return cached [NUM_OPS, 1, 3, 3] convolution kernel bank on `device`."""
    if device not in _KERNEL_CACHE:
        mats = [_KERNEL_MATRICES[name] for name in KERNEL_NAMES]
        _KERNEL_CACHE[device] = torch.tensor(
            mats, dtype=torch.float32, device=device
        ).unsqueeze(1)
    return _KERNEL_CACHE[device]


# ---------------------------------------------------------------------------
# Symbolic Rule Representation
# ---------------------------------------------------------------------------

def _format_clause(op_idx: int, low: float, high: float) -> str:
    name = KERNEL_NAMES[op_idx]
    max_sum = KERNEL_MAX_SUM[op_idx]
    if high >= max_sum - 0.15:
        return f"{name} >= {low:.1f}"
    if high <= low + 0.05:
        return f"{name} ≈ {low:.1f}"
    return f"{name} in [{low:.1f}, {high:.1f}]"


def format_rule_string(
    birth_op: int,
    survive_op: int,
    b_low: float,
    b_high: float,
    s_low: float,
    s_high: float,
) -> str:
    """Format symbolic rule parameters into plain English."""
    b_str = _format_clause(birth_op, b_low, b_high)
    s_str = _format_clause(survive_op, s_low, s_high)
    return f"Birth: {b_str} | Survive: {s_str}"


@dataclass
class SymbolicRule:
    """A single symbolic band CA rule."""

    birth_op: int
    survive_op: int
    b_low: float
    b_high: float
    s_low: float
    s_high: float
    steepness: float = 5.0
    name: str = ""

    def to_readable(self) -> str:
        return format_rule_string(
            self.birth_op, self.survive_op,
            self.b_low, self.b_high,
            self.s_low, self.s_high,
        )

    def to_normalized_thresholds(self) -> List[float]:
        """Return [b_low, b_high, s_low, s_high] normalized to [0, 1]."""
        b_scale = KERNEL_NORM_SCALE[self.birth_op]
        s_scale = KERNEL_NORM_SCALE[self.survive_op]
        return [
            max(0.0, min(1.0, self.b_low / b_scale)),
            max(0.0, min(1.0, self.b_high / b_scale)),
            max(0.0, min(1.0, self.s_low / s_scale)),
            max(0.0, min(1.0, self.s_high / s_scale)),
        ]

    def signature(self) -> Tuple:
        """Compact hashable key for deduplication in the zoo."""
        b_cap = KERNEL_MAX_SUM[self.birth_op]
        s_cap = KERNEL_MAX_SUM[self.survive_op]
        b_hi = round(min(self.b_high, b_cap + 0.5), 1)
        s_hi = round(min(self.s_high, s_cap + 0.5), 1)
        return (
            self.birth_op, self.survive_op,
            round(self.b_low, 1), b_hi,
            round(self.s_low, 1), s_hi,
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["label"] = self.to_readable()
        return d

    @staticmethod
    def from_dict(d: dict) -> "SymbolicRule":
        return SymbolicRule(
            birth_op=int(d["birth_op"]),
            survive_op=int(d["survive_op"]),
            b_low=float(d["b_low"]),
            b_high=float(d["b_high"]),
            s_low=float(d["s_low"]),
            s_high=float(d["s_high"]),
            steepness=float(d.get("steepness", 5.0)),
            name=str(d.get("name", "")),
        )


def decode_normalized_thresholds(
    birth_op: int, survive_op: int, norm_thresh: List[float]
) -> Tuple[float, float, float, float]:
    """Convert normalized [0, 1] thresholds back to raw neighbor-sum units."""
    b_scale = KERNEL_NORM_SCALE[birth_op]
    s_scale = KERNEL_NORM_SCALE[survive_op]
    b_low = float(norm_thresh[0]) * b_scale
    b_high = max(b_low, float(norm_thresh[1]) * b_scale)
    s_low = float(norm_thresh[2]) * s_scale
    s_high = max(s_low, float(norm_thresh[3]) * s_scale)
    return b_low, b_high, s_low, s_high


# ---------------------------------------------------------------------------
# Vectorized Continuous CA Simulator
# ---------------------------------------------------------------------------

def smooth_band(
    x: torch.Tensor, low: torch.Tensor, high: torch.Tensor, steepness: torch.Tensor
) -> torch.Tensor:
    """Smooth double-sigmoid window approximating (low <= x <= high)."""
    return torch.sigmoid(steepness * (x - low)) * torch.sigmoid(steepness * (high - x))


@torch.no_grad()
def step_rules_batch(
    grid: torch.Tensor,
    birth_op: torch.Tensor,
    survive_op: torch.Tensor,
    b_low: torch.Tensor,
    b_high: torch.Tensor,
    s_low: torch.Tensor,
    s_high: torch.Tensor,
    steepness: torch.Tensor,
) -> torch.Tensor:
    """Advance a batch of grids [B, 1, H, W] by one CA step under per-sample rules."""
    B = grid.shape[0]
    kernels = get_kernel_bank(grid.device)  # [NUM_OPS, 1, 3, 3]
    padded = F.pad(grid, (1, 1, 1, 1), mode="circular")
    feats = F.conv2d(padded, kernels)  # [B, NUM_OPS, H, W]

    idx = torch.arange(B, device=grid.device)
    b_feat = feats[idx, birth_op].unsqueeze(1)    # [B, 1, H, W]
    s_feat = feats[idx, survive_op].unsqueeze(1)  # [B, 1, H, W]

    shape = (B, 1, 1, 1)
    birth = smooth_band(b_feat, b_low.view(shape), b_high.view(shape), steepness.view(shape))
    survive = smooth_band(s_feat, s_low.view(shape), s_high.view(shape), steepness.view(shape))

    nxt = grid * survive + (1.0 - grid) * birth
    return nxt.clamp(0.0, 1.0)


@torch.no_grad()
def rollout_rules_batch(
    g0: torch.Tensor,
    rules: List[SymbolicRule],
    T: int = 8,
) -> torch.Tensor:
    """Roll a batch of initial grids [B, 1, H, W] forward `T` steps.

    Returns trajectory tensor of shape [B, T + 1, 1, H, W].
    """
    device = g0.device
    birth_op = torch.tensor([r.birth_op for r in rules], dtype=torch.long, device=device)
    survive_op = torch.tensor([r.survive_op for r in rules], dtype=torch.long, device=device)
    b_low = torch.tensor([r.b_low for r in rules], dtype=torch.float32, device=device)
    b_high = torch.tensor([r.b_high for r in rules], dtype=torch.float32, device=device)
    s_low = torch.tensor([r.s_low for r in rules], dtype=torch.float32, device=device)
    s_high = torch.tensor([r.s_high for r in rules], dtype=torch.float32, device=device)
    steep = torch.tensor([r.steepness for r in rules], dtype=torch.float32, device=device)

    frames = [g0]
    curr = g0
    for _ in range(T):
        curr = step_rules_batch(curr, birth_op, survive_op, b_low, b_high, s_low, s_high, steep)
        frames.append(curr)
    return torch.stack(frames, dim=1)


# ---------------------------------------------------------------------------
# Tail Trimming for Duplicate / Steady-State Frames
# ---------------------------------------------------------------------------

@torch.no_grad()
def trim_steady_tails(
    clips: torch.Tensor,
    tol: float = 1e-3,
    patience: int = 2,
    min_frames: int = 3,
) -> torch.Tensor:
    """Compute effective frame length per trajectory, trimming duplicate tails.

    When consecutive transitions stay below `tol` (mean abs pixel diff) for
    `patience` steps in a row, stop right after the first steady frame so the
    models still observe that the rule settled without wasting steps on repeats.
    Periodic oscillators (e.g., period-2 blinkers) are NOT trimmed.

    Args:
        clips: [B, T_max + 1, 1, H, W]
    Returns:
        lengths: [B] long tensor in [min(min_frames, T_max+1), T_max+1]
    """
    B, Tp1 = clips.shape[0], clips.shape[1]
    min_f = min(min_frames, Tp1)
    if Tp1 <= min_f:
        return torch.full((B,), Tp1, dtype=torch.long, device=clips.device)

    diffs = (clips[:, 1:] - clips[:, :-1]).abs().mean(dim=(2, 3, 4))  # [B, T_max]
    is_static = diffs < tol  # [B, T_max]

    lengths = torch.full((B,), Tp1, dtype=torch.long, device=clips.device)
    for b in range(B):
        streak = 0
        for t in range(Tp1 - 1):
            if bool(is_static[b, t].item()):
                streak += 1
                if streak >= patience:
                    # Keep up through the first static frame (t - patience + 2 frames)
                    keep = max(min_f, t - patience + 2)
                    lengths[b] = min(Tp1, keep)
                    break
            else:
                streak = 0
    return lengths


# ---------------------------------------------------------------------------
# Seed Generation & Rule Sampling / Filtering
# ---------------------------------------------------------------------------

def sample_seed_grids(
    batch_size: int,
    grid_size: int = 16,
    min_dots: int = 2,
    max_dots: int = 5,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Generate [B, 1, H, W] grids with 2-5 clustered continuous seed dots.

    Dots are placed inside a compact central patch so neighbor thresholds
    (even >= 2.0) interact from t = 0 rather than dying in isolation.
    """
    device = device or torch.device("cpu")
    grids = torch.zeros(batch_size, 1, grid_size, grid_size, dtype=torch.float32, device=device)
    patch_radius = max(2, min(4, grid_size // 5))
    center = grid_size // 2

    for i in range(batch_size):
        # Slightly randomize patch center while staying away from hard walls
        cy = center + random.randint(-2, 2)
        cx = center + random.randint(-2, 2)
        n_dots = random.randint(min_dots, max_dots)

        # Mix compact dot clusters with occasional adjacent pair/L-seed
        coords = set()
        if random.random() < 0.45 and n_dots >= 2:
            # Start with a tight adjacent pair so >= 2 rules can fire immediately
            oy = random.randint(-1, 1)
            ox = random.randint(-1, 1)
            coords.add(((cy + oy) % grid_size, (cx + ox) % grid_size))
            dy, dx = random.choice([(0, 1), (1, 0), (1, 1), (1, -1)])
            coords.add(((cy + oy + dy) % grid_size, (cx + ox + dx) % grid_size))

        attempts = 0
        while len(coords) < n_dots and attempts < 40:
            attempts += 1
            y = (cy + random.randint(-patch_radius, patch_radius)) % grid_size
            x = (cx + random.randint(-patch_radius, patch_radius)) % grid_size
            coords.add((y, x))

        for (y, x) in coords:
            grids[i, 0, y, x] = random.uniform(0.65, 1.0)

    return grids


def _quantize_half(val: float) -> float:
    return round(val * 2.0) / 2.0


def _sample_raw_candidate_rule(rng: random.Random) -> SymbolicRule:
    """Sample a random symbolic band rule before behavioral filtering."""
    # Balance symmetric vs. directional drift/gliding kernels
    if rng.random() < 0.55:
        birth_op = rng.choice([0, 1, 2])  # sum_8, orth_4, diag_4
    else:
        birth_op = rng.choice([3, 4, 5, 6, 7, 8])  # drift_* & glide_*

    if rng.random() < 0.45:
        survive_op = birth_op
    elif rng.random() < 0.7:
        survive_op = rng.choice([0, 1, 2])
    else:
        survive_op = rng.randint(0, NUM_OPS - 1)

    b_max = KERNEL_MAX_SUM[birth_op]
    s_max = KERNEL_MAX_SUM[survive_op]

    # Birth low must stay >= 0.5 so empty background never ignites spontaneously
    b_low = _quantize_half(rng.uniform(0.5, min(3.5, b_max - 0.5)))
    # ~60% finite band rules (rings, coral, mazes, gliders), ~40% open >= rules
    if rng.random() < 0.60:
        b_width = _quantize_half(rng.uniform(0.5, max(1.0, b_max - b_low)))
        b_high = min(b_max, b_low + b_width)
    else:
        b_high = b_max + OPEN_MARGIN

    # Survive threshold (0.0 allows staying alive even when isolated)
    s_low = _quantize_half(rng.uniform(0.0, min(4.0, s_max - 0.5)))
    if rng.random() < 0.65:
        s_width = _quantize_half(rng.uniform(0.5, max(1.0, s_max - s_low)))
        s_high = min(s_max, s_low + s_width)
    else:
        s_high = s_max + OPEN_MARGIN

    return SymbolicRule(
        birth_op=birth_op,
        survive_op=survive_op,
        b_low=b_low,
        b_high=b_high,
        s_low=s_low,
        s_high=s_high,
        steepness=5.0,
    )


@torch.no_grad()
def is_interesting_rule(
    rule: SymbolicRule,
    probe_seeds: torch.Tensor,
    T: int = 8,
) -> bool:
    """Reject rules that die out, explode to solid 1s, or freeze immediately."""
    clip = rollout_rules_batch(probe_seeds, [rule] * probe_seeds.shape[0], T=T)
    final_density = clip[:, -1].mean(dim=(1, 2, 3))
    init_density = clip[:, 0].mean(dim=(1, 2, 3))
    step_diffs = (clip[:, 1:] - clip[:, :-1]).abs().mean(dim=(1, 2, 3, 4))
    total_change = (clip[:, -1] - clip[:, 0]).abs().mean(dim=(1, 2, 3))

    alive_frac = (final_density > 0.015).float().mean().item()
    not_flooded_frac = (final_density < 0.80).float().mean().item()
    avg_change = total_change.mean().item()
    max_step = step_diffs.max().item()
    non_trivial = (final_density - init_density).abs().mean().item()

    return (
        alive_frac >= 0.66
        and not_flooded_frac >= 0.66
        and avg_change >= 0.025
        and max_step >= 0.012
        and non_trivial >= 0.012
    )


def _curated_seed_rules() -> List[SymbolicRule]:
    """Hand-picked diverse showcase rules (rings, diamonds, drifts, gliders)."""
    return [
        SymbolicRule(0, 0, 1.5, 2.5, 1.5, 3.5, 5.0, "Hollow Ring"),
        SymbolicRule(1, 1, 1.0, 1.5, 0.5, 2.0, 5.0, "Diamond Pulse"),
        SymbolicRule(2, 2, 1.0, 2.0, 0.5, 2.5, 5.0, "Diagonal Lattice"),
        SymbolicRule(3, 4, 0.5, 2.0, 0.5, 2.0, 5.0, "East Drift Wave"),
        SymbolicRule(4, 3, 0.5, 2.0, 0.5, 2.0, 5.0, "West Drift Wave"),
        SymbolicRule(5, 6, 0.5, 2.0, 0.5, 2.0, 5.0, "South Cascade"),
        SymbolicRule(6, 5, 0.5, 2.0, 0.5, 2.0, 5.0, "North Cascade"),
        SymbolicRule(7, 8, 0.5, 1.5, 0.5, 2.0, 5.0, "SE Glider Band"),
        SymbolicRule(8, 7, 0.5, 1.5, 0.5, 2.0, 5.0, "NW Glider Band"),
        SymbolicRule(1, 0, 1.0, 4.0 + OPEN_MARGIN, 2.0, 4.5, 5.0, "Coral Cross"),
        SymbolicRule(0, 1, 1.5, 3.0, 1.0, 3.0, 5.0, "Box Crystal"),
        SymbolicRule(3, 0, 0.5, 1.5, 1.0, 3.5, 5.0, "East Comet"),
    ]


# ---------------------------------------------------------------------------
# Persistent Rule Zoo (online sampling + saved train/held-out sets)
# ---------------------------------------------------------------------------

DEFAULT_ZOO_PATH = Path(__file__).resolve().parent / "rule_zoo.json"


class RuleZoo:
    """Manages saved train & held-out rules plus fast online rule generation."""

    def __init__(
        self,
        zoo_path: Path = DEFAULT_ZOO_PATH,
        n_train_seed: int = 40,
        n_test_seed: int = 12,
        seed: int = 42,
    ):
        self.zoo_path = Path(zoo_path)
        self.rng = random.Random(seed)
        self.train_rules: List[SymbolicRule] = []
        self.test_rules: List[SymbolicRule] = []
        self._test_sigs: set = set()
        self._train_sigs: set = set()
        self._probe_seeds = self._make_probe_seeds()

        if self.zoo_path.exists():
            self.load()
        else:
            self._populate_initial(n_train_seed, n_test_seed)
            self.save()

    @staticmethod
    def _make_probe_seeds() -> torch.Tensor:
        """Deterministic probe seeds on CPU for fast behavioral rule filtering."""
        state = random.getstate()
        random.seed(12345)
        probes = sample_seed_grids(4, grid_size=16, min_dots=3, max_dots=5, device=torch.device("cpu"))
        random.setstate(state)
        return probes

    def _populate_initial(self, n_train: int, n_test: int) -> None:
        # First fill held-out test rules so they stay strictly unseen by train
        while len(self.test_rules) < n_test:
            rule = _sample_raw_candidate_rule(self.rng)
            sig = rule.signature()
            if sig in self._test_sigs:
                continue
            if is_interesting_rule(rule, self._probe_seeds):
                rule.name = f"Test #{len(self.test_rules) + 1:02d}"
                self.test_rules.append(rule)
                self._test_sigs.add(sig)

        # Add curated showcase rules first (if not colliding with held-out)
        for rule in _curated_seed_rules():
            sig = rule.signature()
            if sig not in self._test_sigs and sig not in self._train_sigs:
                self.train_rules.append(rule)
                self._train_sigs.add(sig)

        # Fill remaining train zoo with diverse filtered rules
        attempts = 0
        while len(self.train_rules) < n_train and attempts < 4000:
            attempts += 1
            rule = _sample_raw_candidate_rule(self.rng)
            sig = rule.signature()
            if sig in self._test_sigs or sig in self._train_sigs:
                continue
            if is_interesting_rule(rule, self._probe_seeds):
                rule.name = f"Zoo #{len(self.train_rules) + 1:02d}"
                self.train_rules.append(rule)
                self._train_sigs.add(sig)

    def sample_online_rule(self, save_to_zoo: bool = False, max_saved: int = 200) -> SymbolicRule:
        """Generate a fresh interesting rule not present in the held-out test set."""
        for _ in range(80):
            rule = _sample_raw_candidate_rule(self.rng)
            sig = rule.signature()
            if sig in self._test_sigs:
                continue
            if is_interesting_rule(rule, self._probe_seeds):
                if save_to_zoo and sig not in self._train_sigs and len(self.train_rules) < max_saved:
                    rule.name = f"Online #{len(self.train_rules) + 1:03d}"
                    self.train_rules.append(rule)
                    self._train_sigs.add(sig)
                return rule
        # Safe fallback to a saved train rule
        return self.rng.choice(self.train_rules)

    def sample_batch(
        self,
        num_rules: int = 8,
        trajs_per_rule: int = 4,
        grid_size: int = 16,
        T: Optional[int] = 8,
        min_T: Optional[int] = None,
        max_T: Optional[int] = None,
        trim_tails: bool = True,
        split: str = "train",
        online_prob: float = 0.65,
        save_online: bool = True,
        device: Optional[torch.device] = None,
    ) -> dict:
        """Sample a batch of trajectories grouped by rules.

        If `min_T` and `max_T` are given, each trajectory picks a random target
        horizon in `[min_T, max_T]`; otherwise every trajectory uses fixed `T`.
        When `trim_tails=True`, duplicate steady-state tails are trimmed and
        tracked via `lengths` and `trans_mask`.

        Returns a dict containing:
            clips:      [B, max_len, 1, H, W]
            lengths:    [B] long — valid frame count per trajectory (<= max_len)
            trans_mask: [B, max_len - 1] float — 1.0 for valid transitions
            raw_T:      int — rolled-out horizon before tail trimming
            birth_op:   [B] long
            survive_op: [B] long
            thresholds: [B, 4] float (normalized [0, 1])
            rules:      list[SymbolicRule] length B
        """
        device = device or torch.device("cpu")
        chosen_rules: List[SymbolicRule] = []

        for _ in range(num_rules):
            if split == "test":
                rule = self.rng.choice(self.test_rules)
            elif self.rng.random() < online_prob:
                rule = self.sample_online_rule(save_to_zoo=save_online)
            else:
                rule = self.rng.choice(self.train_rules)
            chosen_rules.extend([rule] * trajs_per_rule)

        B = len(chosen_rules)
        if min_T is not None and max_T is not None:
            lo = max(2, int(min_T))
            hi = max(lo, int(max_T))
            target_steps = [self.rng.randint(lo, hi) for _ in range(B)]
            raw_T = max(target_steps)
            target_frames = torch.tensor(
                [s + 1 for s in target_steps], dtype=torch.long, device=device
            )
        else:
            raw_T = int(T or 8)
            target_frames = torch.full((B,), raw_T + 1, dtype=torch.long, device=device)

        g0 = sample_seed_grids(B, grid_size=grid_size, device=device)
        clips = rollout_rules_batch(g0, chosen_rules, T=raw_T)

        if trim_tails:
            trimmed = trim_steady_tails(clips, tol=1e-3, patience=2, min_frames=3)
            lengths = torch.minimum(trimmed, target_frames)
        else:
            lengths = target_frames

        t_arange = torch.arange(raw_T, device=device).unsqueeze(0)  # [1, raw_T]
        trans_mask = (t_arange < (lengths - 1).unsqueeze(1)).float()  # [B, raw_T]

        birth_op = torch.tensor([r.birth_op for r in chosen_rules], dtype=torch.long, device=device)
        survive_op = torch.tensor([r.survive_op for r in chosen_rules], dtype=torch.long, device=device)
        thresholds = torch.tensor(
            [r.to_normalized_thresholds() for r in chosen_rules],
            dtype=torch.float32,
            device=device,
        )
        return {
            "clips": clips,
            "lengths": lengths,
            "trans_mask": trans_mask,
            "raw_T": raw_T,
            "birth_op": birth_op,
            "survive_op": survive_op,
            "thresholds": thresholds,
            "rules": chosen_rules,
        }

    def get_rule_choices(self) -> List[str]:
        """Human-readable dropdown entries for both train and held-out rules."""
        items = []
        for i, r in enumerate(self.train_rules):
            label = r.name or f"Train #{i + 1:02d}"
            items.append(f"[Train {i:02d}] {label} — {r.to_readable()}")
        for i, r in enumerate(self.test_rules):
            label = r.name or f"Test #{i + 1:02d}"
            items.append(f"[Held-out {i:02d}] {label} — {r.to_readable()}")
        return items

    def get_rule_by_choice(self, choice: str) -> SymbolicRule:
        """Resolve a dropdown label back to its SymbolicRule."""
        if choice.startswith("[Held-out "):
            idx_str = choice[len("[Held-out "):].split("]", 1)[0]
            return self.test_rules[int(idx_str) % len(self.test_rules)]
        if choice.startswith("[Train "):
            idx_str = choice[len("[Train "):].split("]", 1)[0]
            return self.train_rules[int(idx_str) % len(self.train_rules)]
        return self.train_rules[0]

    def save(self) -> None:
        payload = {
            "kernel_names": KERNEL_NAMES,
            "train_rules": [r.to_dict() for r in self.train_rules],
            "test_rules": [r.to_dict() for r in self.test_rules],
        }
        self.zoo_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self) -> None:
        payload = json.loads(self.zoo_path.read_text(encoding="utf-8"))
        self.train_rules = [SymbolicRule.from_dict(d) for d in payload.get("train_rules", [])]
        self.test_rules = [SymbolicRule.from_dict(d) for d in payload.get("test_rules", [])]
        self._train_sigs = {r.signature() for r in self.train_rules}
        self._test_sigs = {r.signature() for r in self.test_rules}
