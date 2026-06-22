"""
Pancake Sorting: Architecture Comparison Pipeline (Research Fixed)
==================================================================
Colab/Jupyter/Kaggle-ready single-file experiment that compares:
  1) Transformer state encoder + true multi-hop neighbor MPNN context.
  2) Dual-stream Value/Position Graph GNN encoder + true multi-hop neighbor
     MPNN context.

Key fixes vs. the prototype:
  - Correct position-graph edge direction labels.
  - Explicit self-loop edge type for GATv2 edge attributes.
  - True multi-hop neighbor expansion with parent tracking back to the original
    batch elements.
  - Optional permutation validation for discrete states.
  - Separate value-stream and position-stream node embeddings.
  - Rich but cheap graph readout: mean + max + top/bottom/special value nodes.
  - MessagePassing is used through propagate().
  - Consistent policy target based on Bellman Q = 1 + gamma * V(next).
  - Replay buffer ring-overwrite index corruption fixed, with in-batch
    deduplication.
  - target_model copies the active MPNN config.
  - Beam search/evaluation can use neighbor context, matching training.
  - Advanced non-backtracking/cycle-protected walks and deep gap-ascent
    curriculum sampling are configurable from TrainConfig.

Notebook dependency note:
  pip install torch torch-geometric tqdm numpy
"""

from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torch_geometric")

import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["TORCH_USE_CUDA_DSA"] = "1"

import copy
import math
import random
import time
from dataclasses import dataclass
from typing import Any
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from tqdm.auto import tqdm

from torch_geometric.nn import GATv2Conv, MessagePassing, global_max_pool, global_mean_pool




# ============================================================================
# Reproducibility and permutation environment
# ============================================================================


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ============================================================================
# Anchor states helpers (for reserved replay slots)
# ============================================================================

def goal_state_list(n: int, *, one_indexed: bool = False) -> list[int]:
    """Return the sorted pancake state as a plain Python list."""
    start = 1 if one_indexed else 0
    return list(range(start, start + n))


def prefix_flip_state(state: Sequence[int], k: int) -> list[int]:
    """Return a new state produced by reversing the first k pancakes."""
    values = list(state)
    return list(reversed(values[:k])) + values[k:]


def build_pancake_anchor_states(n: int, *, one_indexed: bool = False):
    """Build exact low-distance anchor states and targets.
    
    Returns:
        states:  [goal, flip_2(goal), flip_3(goal), ..., flip_n(goal)]
        targets: [0.0,  1.0,          1.0,          ..., 1.0]
    """
    goal = goal_state_list(n, one_indexed=one_indexed)
    states = [goal]
    targets = [0.0]
    for k in range(2, n + 1):
        states.append(prefix_flip_state(goal, k))
        targets.append(1.0)
    return states, targets

def reserved_anchor_count(n: int) -> int:
    """Return how many replay slots are needed for goal + one-flip anchors."""
    return int(n)


def next_replay_write_positions_reserved(
    write: int,
    count: int,
    capacity: int,
    *,
    reserved: int,
) -> tuple[list[int], int]:
    """Return ring-buffer write positions while preserving reserved slots.
    
    The first `reserved` positions, [0, reserved), are never returned for 
    normal replay writes. Normal data uses only [reserved, capacity).
    """
    if reserved >= capacity:
        raise ValueError(f"reserved ({reserved}) must be < capacity ({capacity})")
    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}")
    
    normal_capacity = capacity - reserved
    if normal_capacity <= 0:
        raise ValueError("no non-reserved replay slots available")
    
    write = int(write)
    if write < reserved or write >= capacity:
        write = reserved
    
    positions: list[int] = []
    for _ in range(count):
        positions.append(write)
        offset = (write - reserved + 1) % normal_capacity
        write = reserved + offset
    return positions, write


def goal_state(n: int, *, device: str | torch.device | None = None) -> torch.Tensor:
    return torch.arange(n, dtype=torch.long, device=device)


def as_batched_long(
    states: torch.Tensor | list[int] | list[list[int]],
    *,
    device: str | torch.device | None = None,
    normalize: bool = True,
    n: int | None = None,
) -> torch.Tensor:
    """Convert a state or batch of states to [B, N] long tensor.

    normalize=True supports 1-indexed states by shifting them to 0-indexed.
    It intentionally does not clamp invalid values because clamping can silently
    create duplicate pancake values and destroy the permutation structure.
    """
    x = torch.as_tensor(states, dtype=torch.long, device=device)
    if x.dim() == 1:
        x = x.unsqueeze(0)
    if normalize and x.numel() > 0:
        if int(x.min().detach().cpu()) == 1:
            x = x - 1
    if n is not None and x.shape[-1] != n:
        raise ValueError(f"Expected states with n={n}, got shape {tuple(x.shape)}")
    return x


def validate_permutation_states(states: torch.Tensor, n: int | None = None) -> None:
    """Raise if states are not valid 0-indexed permutations.

    Invalid state means any row that is not a permutation of 0..N-1, e.g. a row
    with duplicate values, missing values, negative values, or values >= N. Such
    states should not appear when all transitions are legal pancake flips, but
    they can appear from data-format mistakes, accidental clamping, corrupted
    replay entries, or user-provided external states.
    """
    x = as_batched_long(states, normalize=False, n=n)
    if x.numel() == 0:
        return
    n = x.shape[-1] if n is None else n
    expected = torch.arange(n, device=x.device).view(1, -1).expand(x.shape[0], -1)
    sorted_x = torch.sort(x, dim=1).values
    if not torch.equal(sorted_x, expected):
        bad = (~(sorted_x == expected).all(dim=1)).nonzero(as_tuple=False).flatten()[:5]
        examples = x[bad].detach().cpu().tolist()
        raise ValueError(f"Invalid pancake permutation state(s), examples={examples}")


def is_goal(states: torch.Tensor, n: int | None = None) -> torch.Tensor:
    x = as_batched_long(states, n=n)
    if n is None:
        n = x.shape[-1]
    return (x == goal_state(n, device=x.device).view(1, -1)).all(dim=1)


def apply_flip_actions(
    states: torch.Tensor,
    actions: torch.Tensor,
    *,
    normalize: bool = True,
) -> torch.Tensor:
    """Apply prefix reversal actions.

    states:  [B, N]
    actions: [K] or [B, K], with legal values 2..N inclusive.
    return:  [B, K, N]
    """
    x = as_batched_long(states, normalize=normalize)
    if actions.dim() == 1:
        actions = actions.view(1, -1).expand(x.shape[0], -1)
    actions = actions.to(x.device).long().clamp(2, x.shape[1])
    batch, n = x.shape
    n_actions = actions.shape[1]
    pos = torch.arange(n, device=x.device).view(1, 1, n)
    k = actions.unsqueeze(-1)
    gather_idx = torch.where(pos < k, k - 1 - pos, pos)
    return torch.gather(x.unsqueeze(1).expand(batch, n_actions, n), dim=2, index=gather_idx)


def gap_heuristic(states: torch.Tensor) -> torch.Tensor:
    x = as_batched_long(states)
    n = x.shape[-1]
    sentinel = torch.full((x.shape[0], 1), n, dtype=x.dtype, device=x.device)
    padded = torch.cat([x, sentinel], dim=1)
    return (torch.abs(padded[:, 1:] - padded[:, :-1]) != 1).sum(dim=1).float()


def pancake_upper_bound_18_over_11(n: int) -> float:
    """The asymptotic unburnt pancake sorting upper-bound coefficient.

    Chitturi et al. prove an 18n/11 + O(1) worst-case upper bound for
    sorting by prefix reversals. The additive O(1) term is intentionally not
    encoded here; this helper is used only as a scale prior for neural value
    initialization, not as an exact distance label.
    """
    return (18.0 / 11.0) * float(n)


def initial_value_prior(n: int, strategy: str = "theory_midpoint") -> float:
    """Choose the scalar value-head bias prior.

    The value head outputs an unconstrained scalar, so the bias should be the
    desired initial value itself. The previous inverse-softplus expression
    log(exp(x)-1) is only appropriate if a softplus is applied afterwards.

    Strategies:
      - "zero": optimistic near-zero initialization. Usually unstable for pure
        bootstrapping unless many goal anchors are present.
      - "n_half": simple medium prior n/2.
      - "n": random-walk-depth scale prior.
      - "theory_midpoint": half of the 18n/11 upper-bound scale, i.e. 9n/11.
      - "theory_upper": 18n/11 scale prior.
    """
    if strategy == "zero":
        return 0.0
    if strategy == "n_half":
        return 0.5 * float(n)
    if strategy == "n":
        return float(n)
    if strategy == "theory_midpoint":
        return 0.5 * pancake_upper_bound_18_over_11(n)
    if strategy == "theory_upper":
        return pancake_upper_bound_18_over_11(n)
    raise ValueError(f"Unknown value initialization strategy: {strategy}")


def random_walk_from_goal(
    n: int,
    *,
    batch_size: int,
    length: int,
    device: str | torch.device = "cpu",
    avoid_inverse: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast vectorized random walk with optional immediate inverse avoidance."""
    device = torch.device(device)
    states = goal_state(n, device=device).view(1, -1).repeat(batch_size, 1)
    depths = torch.zeros(batch_size, dtype=torch.float32, device=device)
    last = torch.full((batch_size,), -1, dtype=torch.long, device=device)
    for step in range(1, length + 1):
        actions = torch.randint(2, n + 1, (batch_size,), dtype=torch.long, device=device)
        if avoid_inverse and n > 2:
            same = actions == last
            while same.any():
                actions[same] = torch.randint(2, n + 1, (int(same.sum()),), dtype=torch.long, device=device)
                same = actions == last
        states = apply_flip_actions(states, actions.view(-1, 1), normalize=False).squeeze(1)
        depths.fill_(float(step))
        last = actions
    return states, depths


def _recent_cycle_mask(candidates: torch.Tensor, recent_states: list[torch.Tensor]) -> torch.Tensor:
    """Return [B] or [B, K] mask for candidates that revisit recent states."""
    if not recent_states:
        return torch.zeros(candidates.shape[:-1], dtype=torch.bool, device=candidates.device)
    recent = torch.stack(recent_states, dim=1)  # [B, W, N]
    if candidates.dim() == 2:
        return (candidates.unsqueeze(1) == recent).all(dim=-1).any(dim=1)
    if candidates.dim() == 3:
        return (candidates.unsqueeze(2) == recent.unsqueeze(1)).all(dim=-1).any(dim=2)
    raise ValueError(f"Expected candidates with 2 or 3 dims, got {tuple(candidates.shape)}")


def _repair_random_walk_actions(
    states: torch.Tensor,
    actions: torch.Tensor,
    last_actions: torch.Tensor,
    recent_states: list[torch.Tensor],
    *,
    avoid_inverse: bool,
) -> torch.Tensor:
    """Vectorized exact repair for rows whose sampled action causes a short cycle.

    It enumerates all legal actions only for the currently bad rows, chooses a
    random valid action if one exists, otherwise falls back to a non-backtracking
    action, and only then accepts a cycle if the local action graph is exhausted.
    """
    n = states.shape[1]
    candidate_next = apply_flip_actions(states, actions.view(-1, 1), normalize=False).squeeze(1)
    bad = _recent_cycle_mask(candidate_next, recent_states)
    if avoid_inverse and n > 2:
        bad = bad | (actions == last_actions)
    if not bad.any():
        return actions

    bad_idx = bad.nonzero(as_tuple=False).flatten()
    bad_states = states.index_select(0, bad_idx)
    all_actions = torch.arange(2, n + 1, device=states.device)
    all_neighbors = apply_flip_actions(bad_states, all_actions, normalize=False)
    cycle = _recent_cycle_mask(all_neighbors, [s.index_select(0, bad_idx) for s in recent_states])
    valid = ~cycle
    if avoid_inverse and n > 2:
        valid = valid & (all_actions.view(1, -1) != last_actions.index_select(0, bad_idx).view(-1, 1))

    fallback = all_actions.view(1, -1).expand(bad_idx.numel(), -1) != last_actions.index_select(0, bad_idx).view(-1, 1)
    valid = torch.where(valid.any(dim=1, keepdim=True), valid, fallback)
    valid = torch.where(valid.any(dim=1, keepdim=True), valid, torch.ones_like(valid))
    random_scores = torch.rand(valid.shape, device=states.device).masked_fill(~valid, -1.0)
    repaired = all_actions[random_scores.argmax(dim=1)]
    actions = actions.clone()
    actions[bad_idx] = repaired
    return actions


def advanced_random_walk_from_goal(
    n: int,
    *,
    batch_size: int,
    length: int,
    device: str | torch.device = "cpu",
    avoid_inverse: bool = True,
    avoid_cycles: bool = True,
    cycle_window: int | None = None,
    max_resample_attempts: int = 4,
    return_trace: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Non-backtracking random walk with short-cycle protection.

    Full no-repeat history is expensive for large batches, so this keeps a
    rolling vectorized tabu window of recent states. That catches immediate
    backtracks and short cycles without Python loops over batch elements.
    """
    device = torch.device(device)
    cycle_window = min(length + 1, max(1, n if cycle_window is None else cycle_window))
    states = goal_state(n, device=device).view(1, -1).repeat(batch_size, 1)
    depths = torch.zeros(batch_size, dtype=torch.float32, device=device)
    last = torch.full((batch_size,), -1, dtype=torch.long, device=device)
    recent: list[torch.Tensor] = [states.clone()] if avoid_cycles else []

    for step in range(1, length + 1):
        actions = torch.randint(2, n + 1, (batch_size,), dtype=torch.long, device=device)
        for _ in range(max(0, max_resample_attempts)):
            next_states = apply_flip_actions(states, actions.view(-1, 1), normalize=False).squeeze(1)
            bad = _recent_cycle_mask(next_states, recent) if avoid_cycles else torch.zeros(batch_size, dtype=torch.bool, device=device)
            if avoid_inverse and n > 2:
                bad = bad | (actions == last)
            if not bad.any():
                break
            actions[bad] = torch.randint(2, n + 1, (int(bad.sum()),), dtype=torch.long, device=device)
        if avoid_cycles or avoid_inverse:
            actions = _repair_random_walk_actions(states, actions, last, recent, avoid_inverse=avoid_inverse)
        states = apply_flip_actions(states, actions.view(-1, 1), normalize=False).squeeze(1)
        depths.fill_(float(step))
        last = actions
        if avoid_cycles:
            recent.append(states.clone())
            if len(recent) > cycle_window:
                recent.pop(0)
    if return_trace:
        return states, depths, last, recent
    return states, depths


def _select_deep_gap_actions(
    states: torch.Tensor,
    candidate_actions: torch.Tensor,
    last_actions: torch.Tensor,
    recent_states: list[torch.Tensor],
    *,
    avoid_inverse: bool,
    require_gap_increase: bool,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pick gap-ascent actions from a vectorized candidate action set."""
    batch, n = states.shape
    neighbors = apply_flip_actions(states, candidate_actions, normalize=False)
    k = neighbors.shape[1]
    gaps = gap_heuristic(neighbors.reshape(batch * k, n)).reshape(batch, k)
    valid = torch.ones(batch, k, dtype=torch.bool, device=states.device)
    if recent_states:
        valid = valid & ~_recent_cycle_mask(neighbors, recent_states)
    if avoid_inverse and n > 2:
        valid = valid & (candidate_actions.view(1, -1) != last_actions.view(-1, 1))

    if require_gap_increase:
        current_gap = gap_heuristic(states).view(-1, 1)
        monotone_valid = valid & (gaps >= current_gap)
        valid = torch.where(monotone_valid.any(dim=1, keepdim=True), monotone_valid, valid)

    nonbacktracking = candidate_actions.view(1, -1) != last_actions.view(-1, 1)
    valid = torch.where(valid.any(dim=1, keepdim=True), valid, nonbacktracking)
    valid = torch.where(valid.any(dim=1, keepdim=True), valid, torch.ones_like(valid))

    masked_gaps = gaps.masked_fill(~valid, -1e9)
    if temperature <= 0:
        chosen = masked_gaps.argmax(dim=1)
    else:
        probs = torch.softmax(masked_gaps / max(temperature, 1e-6), dim=1)
        chosen = torch.multinomial(probs, 1).squeeze(1)
    actions = candidate_actions.index_select(0, chosen)
    next_states = neighbors[torch.arange(batch, device=states.device), chosen]
    return next_states, actions


def deep_gap_walk_from_goal(
    n: int,
    *,
    batch_size: int,
    length: int,
    device: str | torch.device = "cpu",
    prefix_steps: int | None = None,
    avoid_inverse: bool = True,
    avoid_cycles: bool = True,
    cycle_window: int | None = None,
    max_resample_attempts: int = 4,
    gap_action_samples: int | None = 44,
    gap_temperature: float = 0.25,
    require_gap_increase: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deep curriculum walk: random prefix, then vectorized gap-ascent.

    The first n//3 steps diversify states with the advanced random walk. The
    remaining steps choose prefix flips that increase the gap heuristic whenever
    possible. This pushes samples toward harder regions, though the gap heuristic
    is still a proxy rather than a proof of optimal distance.
    """
    device = torch.device(device)
    prefix_steps = min(length, max(1, n // 3) if prefix_steps is None else max(0, prefix_steps))
    cycle_window = min(length + 1, max(1, n if cycle_window is None else cycle_window))
    states, depths, last, recent = advanced_random_walk_from_goal(
        n,
        batch_size=batch_size,
        length=prefix_steps,
        device=device,
        avoid_inverse=avoid_inverse,
        avoid_cycles=avoid_cycles,
        cycle_window=cycle_window,
        max_resample_attempts=max_resample_attempts,
        return_trace=True,
    )
    if length <= prefix_steps:
        return states, depths

    all_actions = torch.arange(2, n + 1, device=device)
    if gap_action_samples is None or gap_action_samples >= n - 1:
        candidate_actions = all_actions
    else:
        m = max(1, min(gap_action_samples, n - 1))
        if m <= 2:
            candidate_actions = torch.tensor([n] if m == 1 else [2, n], device=device)
        else:
            interior = all_actions[1:-1]
            stride = max(1, math.ceil(interior.numel() / (m - 2)))
            candidate_actions = torch.cat([torch.tensor([2], device=device), interior[::stride][: m - 2], torch.tensor([n], device=device)]).unique(sorted=True)

    for step in range(prefix_steps + 1, length + 1):
        states, actions = _select_deep_gap_actions(
            states,
            candidate_actions,
            last,
            recent,
            avoid_inverse=avoid_inverse,
            require_gap_increase=require_gap_increase,
            temperature=gap_temperature,
        )
        last = actions
        depths.fill_(float(step))
        if avoid_cycles:
            recent.append(states.clone())
            if len(recent) > cycle_window:
                recent.pop(0)
    return states, depths


def hybrid_walk_from_goal(
    n: int,
    *,
    batch_size: int,
    length: int,
    device: str | torch.device = "cpu",
    random_fraction: float = 0.5,
    gap_temperature: float = 1.5,
    avoid_inverse: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = torch.device(device)
    random_steps = min(length, max(2, int(n * random_fraction)))
    if random_steps > 0:
        states, _ = advanced_random_walk_from_goal(
            n, batch_size=batch_size, length=random_steps, device=device, avoid_inverse=avoid_inverse
        )
    else:
        states = goal_state(n, device=device).view(1, -1).repeat(batch_size, 1)

    guided_steps = length - random_steps
    if guided_steps > 0:
        flips = torch.arange(2, n + 1, device=device)
        penalty = -20.0
        escape_prob = 0.05
        for _ in range(guided_steps):
            m = min(44, n - 1)
            actions = flips[torch.randperm(flips.size(0), device=device)[:m]]
            neighbors = apply_flip_actions(states, actions, normalize=False)
            gaps = gap_heuristic(neighbors.reshape(-1, n)).reshape(batch_size, m)
            gaps = torch.where(gaps < 0.5, torch.full_like(gaps, penalty), gaps)
            escape_mask = torch.rand(batch_size, m, device=device) < escape_prob
            gaps_escape = torch.where(escape_mask, torch.zeros_like(gaps), gaps)
            probs = torch.softmax(gaps_escape / max(gap_temperature, 1e-3), dim=1)
            probs = (probs + 1e-12) / probs.sum(dim=1, keepdim=True).clamp_min(1e-12)
            chosen = torch.multinomial(probs, 1).squeeze(1)
            states = neighbors[torch.arange(batch_size, device=device), chosen]

    depths = torch.full((batch_size,), float(length), dtype=torch.float32, device=device)
    return states, depths


def sample_curriculum_states(
    config: "TrainConfig",
    *,
    length: int,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, str]:
    """Dispatch vectorized curriculum sampling according to TrainConfig."""
    strategy = config.sampling_strategy
    if strategy == "mixed":
        strategy = "advanced_random" if length <= max(4, config.n // 3) else "deep_gap"
    if strategy == "random":
        states, _ = random_walk_from_goal(config.n, batch_size=batch_size, length=length, device=device, avoid_inverse=True)
        return states, "walk_curriculum"
    if strategy == "advanced_random":
        states, _ = advanced_random_walk_from_goal(
            config.n,
            batch_size=batch_size,
            length=length,
            device=device,
            avoid_inverse=config.walk_avoid_inverse,
            avoid_cycles=config.walk_avoid_cycles,
            cycle_window=config.walk_cycle_window,
            max_resample_attempts=config.walk_resample_attempts,
        )
        return states, "walk_curriculum"
    if strategy == "deep_gap":
        states, _ = deep_gap_walk_from_goal(
            config.n,
            batch_size=batch_size,
            length=length,
            device=device,
            prefix_steps=config.deep_prefix_steps,
            avoid_inverse=config.walk_avoid_inverse,
            avoid_cycles=config.walk_avoid_cycles,
            cycle_window=config.walk_cycle_window,
            max_resample_attempts=config.walk_resample_attempts,
            gap_action_samples=config.deep_gap_action_samples,
            gap_temperature=config.deep_gap_temperature,
            require_gap_increase=config.deep_gap_require_increase,
        )
        return states, "gap_ascent_curriculum"
    if strategy == "hybrid":
        states, _ = hybrid_walk_from_goal(config.n, batch_size=batch_size, length=length, device=device, random_fraction=0.5)
        return states, "gap_ascent_curriculum"
    raise ValueError(f"Unknown sampling strategy: {config.sampling_strategy}")


# ============================================================================
# Replay buffer
# ============================================================================

class SourceWeightedReplayBuffer:
    def __init__(
        self,
        capacity: int = 900_000,
        *,
        n: int | None = None,
        source_weights: dict[str, float] | None = None,
        prioritized: bool = True,
        freshness_half_life: int | None = None,
        pin_memory: bool | None = None,
        validate_states: bool = False,
    ) -> None:
        self.capacity = int(capacity)
        self.n = n
        self.reserved_anchor_count = reserved_anchor_count(n) if n is not None else 0  # НОВОЕ
        self.source_weights = source_weights or {
            "anchor": 2,
            "walk_curriculum": 3.0,
            "bellman_guided": 1.5,
            "bellman_random": 2.0,
            "search": 4.0,
            "gap_ascent_curriculum": 2.5,
            "model_guided": 1.0,
            "beam_failure": 4.0,
        }
        self._source_to_id = {name: i for i, name in enumerate(self.source_weights)}
        self._id_to_source = {i: name for name, i in self._source_to_id.items()}
        self.prioritized = prioritized
        self.freshness_half_life = freshness_half_life
        self.pin_memory = bool(torch.cuda.is_available() if pin_memory is None else pin_memory)
        self.validate_states = validate_states
        self._states: torch.Tensor | None = None
        self._targets: torch.Tensor | None = None
        self._confidence: torch.Tensor | None = None
        self._priorities: torch.Tensor | None = None
        self._source_ids: torch.Tensor | None = None
        self._steps: torch.Tensor | None = None
        self._keys: list[tuple[int, ...] | None] = [None] * self.capacity
        self._index: dict[tuple[int, ...], int] = {}
        self._size = 0
        self._write = self.reserved_anchor_count  # ИЗМЕНЕНО: начинаем писать после зарезервированных слотов
        self._step = 0
        self._weight_cache: torch.Tensor | None = None
        self._weight_cache_step = -1
        self._source_weight_cache: torch.Tensor | None = None
        self.anchor_source_id = self._source_to_id.get("anchor", -1)

    def __len__(self) -> int:
        return self._size

    def _allocate(self, n: int) -> None:
        if self._states is not None:
            return
        self.n = int(n)
        try:
            self._states = torch.empty((self.capacity, self.n), dtype=torch.long, pin_memory=self.pin_memory)
            self._targets = torch.empty(self.capacity, dtype=torch.float32, pin_memory=self.pin_memory)
            self._confidence = torch.empty(self.capacity, dtype=torch.float32, pin_memory=self.pin_memory)
            self._priorities = torch.empty(self.capacity, dtype=torch.float32, pin_memory=self.pin_memory)
            self._source_ids = torch.empty(self.capacity, dtype=torch.long, pin_memory=self.pin_memory)
            self._steps = torch.empty(self.capacity, dtype=torch.long, pin_memory=self.pin_memory)
        except RuntimeError:
            self.pin_memory = False
            self._states = torch.empty((self.capacity, self.n), dtype=torch.long)
            self._targets = torch.empty(self.capacity, dtype=torch.float32)
            self._confidence = torch.empty(self.capacity, dtype=torch.float32)
            self._priorities = torch.empty(self.capacity, dtype=torch.float32)
            self._source_ids = torch.empty(self.capacity, dtype=torch.long)
            self._steps = torch.empty(self.capacity, dtype=torch.long)

    def _source_id(self, source: str) -> int:
        if source not in self._source_to_id:
            idx = len(self._source_to_id)
            self._source_to_id[source] = idx
            self._id_to_source[idx] = source
            self.source_weights.setdefault(source, 1.0)
            self._source_weight_cache = None
        return self._source_to_id[source]

    def _source_weight_tensor(self) -> torch.Tensor:
        if self._source_weight_cache is not None:
            return self._source_weight_cache
        max_id = max(self._id_to_source.keys(), default=0)
        weights = torch.ones(max_id + 1, dtype=torch.float32)
        for idx, source in self._id_to_source.items():
            weights[idx] = float(self.source_weights.get(source, 1.0))
        self._source_weight_cache = weights
        return weights

    def _invalidate(self) -> None:
        self._weight_cache = None
        self._weight_cache_step = -1

    def _evict_position(self, pos: int) -> None:
        old_key = self._keys[pos]
        if old_key is not None and self._index.get(old_key) == pos:
            del self._index[old_key]
        self._keys[pos] = None

    def _deduplicate_batch(
        self, x: torch.Tensor, y: torch.Tensor, c: torch.Tensor, p: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Keep the last occurrence of duplicate states within one add() call."""
        seen: dict[tuple[int, ...], int] = {}
        for i, state_tensor in enumerate(x):
            seen[tuple(int(v) for v in state_tensor.tolist())] = i
        keep = torch.tensor(sorted(seen.values()), dtype=torch.long)
        return x[keep], y[keep], c[keep], p[keep]

    def add(
        self,
        states: torch.Tensor,
        targets: torch.Tensor,
        *,
        confidence: torch.Tensor | float = 1.0,
        priorities: torch.Tensor | None = None,
        source: str = "bellman_guided",
        replace_if_lower: bool = True,
    ) -> None:
        x = as_batched_long(states).detach().cpu()
        if x.numel() == 0:
            return
        if self.validate_states:
            validate_permutation_states(x, n=x.shape[1])
        self._allocate(x.shape[1])
        assert self._states is not None and self._targets is not None and self._confidence is not None
        assert self._priorities is not None and self._source_ids is not None and self._steps is not None
        y = torch.as_tensor(targets, dtype=torch.float32).flatten().detach().cpu()
        c = confidence.float().flatten().detach().cpu() if isinstance(confidence, torch.Tensor) else torch.full_like(y, float(confidence))
        p = torch.ones_like(y) if priorities is None else priorities.float().flatten().detach().cpu().clamp_min(1e-6)
        x, y, c, p = self._deduplicate_batch(x, y, c, p)
        source_id = self._source_id(source)
        source_weight = self.source_weights.get(source, 1.0)

        new_indices: list[tuple[int, tuple[int, ...]]] = []
        update_indices: list[tuple[int, tuple[int, ...], int]] = []
        for i, state_tensor in enumerate(x):
            key = tuple(int(v) for v in state_tensor.tolist())
            old_idx = self._index.get(key)
            if old_idx is None:
                new_indices.append((i, key))
            else:
                update_indices.append((i, key, old_idx))

        if new_indices:
            new_idxs = [i for i, _ in new_indices]
            new_keys = [k for _, k in new_indices]
            
            write_positions, self._write = next_replay_write_positions_reserved(
                self._write,
                len(new_idxs),
                self.capacity,
                reserved=self.reserved_anchor_count,
            )
            
            for pos in write_positions:
                self._evict_position(pos)
            self._states[write_positions] = x[new_idxs]
            self._targets[write_positions] = y[new_idxs]
            self._confidence[write_positions] = c[new_idxs]
            self._priorities[write_positions] = p[new_idxs]
            self._source_ids[write_positions] = source_id
            self._steps[write_positions] = self._step + torch.arange(len(new_idxs), dtype=torch.long)
            for pos, key in zip(write_positions, new_keys, strict=True):
                self._keys[pos] = key
                self._index[key] = pos
            # self._write уже обновлён в next_replay_write_positions_reserved
            self._size = min(self._size + len(new_idxs), self.capacity)
            self._step += len(new_idxs)

        for i, _key, old_idx in update_indices:
            old_target = float(self._targets[old_idx])
            if replace_if_lower and float(y[i]) < old_target:
                mixed = float(y[i])
            else:
                old_source = self._id_to_source.get(int(self._source_ids[old_idx]), "bellman_guided")
                old_mass = float(self._confidence[old_idx]) * self.source_weights.get(old_source, 1.0)
                new_mass = float(c[i]) * source_weight
                mixed = (old_target * old_mass + float(y[i]) * new_mass) / max(1e-6, old_mass + new_mass)
            self._priorities[old_idx] = max(float(p[i]), abs(mixed - old_target) + 1e-6)
            self._targets[old_idx] = float(mixed)
            self._confidence[old_idx] = float(self._confidence[old_idx]) + float(c[i])
            self._source_ids[old_idx] = source_id if source_weight >= 1.0 else self._source_ids[old_idx]
            self._steps[old_idx] = self._step
        self._invalidate()

    def _sampling_weights(self) -> torch.Tensor:
        if self._weight_cache is not None and self._weight_cache_step == self._step:
            return self._weight_cache
        assert self._confidence is not None and self._priorities is not None and self._source_ids is not None and self._steps is not None
        source_weights = self._source_weight_tensor()[self._source_ids[: self._size]]
        weights = source_weights * self._priorities[: self._size] * self._confidence[: self._size].clamp_min(1.0).pow(0.25)
        if self.freshness_half_life is not None:
            age = (self._step - self._steps[: self._size]).clamp_min(0).float()
            weights = weights * torch.pow(torch.tensor(0.5), age / max(1, self.freshness_half_life))
        self._weight_cache = weights.clamp_min(1e-6)
        self._weight_cache_step = self._step
        return self._weight_cache

    def sample(self, batch_size: int, *, device: str | torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._size == 0:
            raise ValueError("Cannot sample from an empty replay buffer")
        assert self._states is not None and self._targets is not None and self._confidence is not None and self._source_ids is not None
        k = min(batch_size, self._size)
        if self.prioritized:
            idx = torch.multinomial(self._sampling_weights(), k, replacement=self._size < batch_size)
        else:
            idx = torch.randint(0, self._size, (k,)) if self._size < batch_size else torch.randperm(self._size)[:k]
        states = self._states.index_select(0, idx).to(device, non_blocking=True)
        targets = self._targets.index_select(0, idx).to(device, non_blocking=True)
        sampled_source_ids = self._source_ids.index_select(0, idx).to(device, non_blocking=True)
        source_weight = self._source_weight_tensor()[sampled_source_ids.cpu()].to(device, non_blocking=True)
        confidence = self._confidence.index_select(0, idx).to(device, non_blocking=True).clamp_min(1.0).pow(0.5)
        weights = source_weight * confidence
        return states, targets, weights, sampled_source_ids

    def save(self, path: str) -> None:
        """Save replay buffer including reserved anchor slots."""
        torch.save({
            'states': self._states[:self._size],
            'targets': self._targets[:self._size],
            'confidence': self._confidence[:self._size],
            'priorities': self._priorities[:self._size],
            'source_ids': self._source_ids[:self._size],
            'steps': self._steps[:self._size],
            'size': self._size,
            'write': self._write,
            'step': self._step,
            'reserved_anchor_count': self.reserved_anchor_count,  # НОВОЕ
        }, path)

    def load(self, path: str) -> None:
        """Load replay buffer including reserved anchor slots.
        
        After loading, verifies that anchor states are present and correct.
        If anchors are missing, corrupted, or have low confidence, reseeds them.
        """
        data = torch.load(path, map_location='cpu')
        self._allocate(data['states'].shape[1])
        self._size = data['size']
        self._write = data['write']
        self._step = data['step']
        
        # Восстанавливаем reserved_anchor_count из сохранённых данных
        # Если в старых чекпоинтах этого поля нет, вычисляем его
        self.reserved_anchor_count = data.get('reserved_anchor_count', self.n if self.n else 0)
        
        # Загружаем данные буфера
        self._states[:self._size] = data['states']
        self._targets[:self._size] = data['targets']
        self._confidence[:self._size] = data['confidence']
        self._priorities[:self._size] = data['priorities']
        self._source_ids[:self._size] = data['source_ids']
        self._steps[:self._size] = data['steps']
        
        # Восстанавливаем _keys и _index
        self._keys = [None] * self.capacity
        self._index.clear()
        for i in range(self._size):
            key = tuple(int(v) for v in self._states[i].tolist())
            self._keys[i] = key
            self._index[key] = i
        
        # Проверяем наличие и корректность якорей в зарезервированных слотах
        need_reseed = False
        
        if self.reserved_anchor_count > 0:
            anchor_source_id = self._source_to_id.get("anchor", -1)
            reserved = self.reserved_anchor_count
            
            # Проверка 1: достаточно ли размера буфера
            if self._size < reserved:
                print(f"[ReplayBuffer] Buffer size {self._size} < reserved {reserved}, reseeding anchors...")
                need_reseed = True
            else:
                # Проверка 2: якоря в правильных слотах [0, reserved)?
                source_ids_slice = self._source_ids[:reserved]
                anchor_mask = (source_ids_slice == anchor_source_id)
                
                if not anchor_mask.all():
                    print(f"[ReplayBuffer] Only {anchor_mask.sum()}/{reserved} anchor slots have correct source_id, reseeding...")
                    need_reseed = True
                else:
                    # Проверка 3: таргеты корректны (goal=0.0, neighbors=1.0)?
                    # Сравниваем с expected targets из build_pancake_anchor_states
                    states_list, expected_targets = build_pancake_anchor_states(self.n, one_indexed=False)
                    targets_slice = self._targets[:reserved]
                    
                    # Проверяем, что таргеты совпадают (с допуском для float)
                    expected_tensor = torch.tensor(expected_targets, dtype=torch.float32)
                    targets_match = torch.allclose(targets_slice, expected_tensor, atol=1e-5)
                    
                    if not targets_match:
                        print(f"[ReplayBuffer] Anchor targets corrupted, reseeding...")
                        need_reseed = True
                    else:
                        # Проверка 4: confidence достаточно высокая (>= 9.0)?
                        confidence_slice = self._confidence[:reserved]
                        min_confidence = confidence_slice.min().item()
                        
                        if min_confidence < 9.0:
                            print(f"[ReplayBuffer] Anchor confidence too low (min={min_confidence:.1f}), reseeding...")
                            need_reseed = True
                        else:
                            print(f"[ReplayBuffer] Anchors verified: {reserved} slots in [0, {reserved}), confidence={min_confidence:.1f}")
        
        # Перезаписываем якоря, если они отсутствуют или повреждены
        if need_reseed:
            self.seed_anchors()

    def seed_anchors(self, confidence: float = 10.0) -> None:
        """Initialize reserved anchor slots with exact low-distance states.
        
        This writes directly to the first `reserved_anchor_count` slots,
        bypassing the normal ring buffer logic.
        """
        if self._states is None or self.n is None:
            raise RuntimeError("Replay buffer not allocated. Call add() first.")
        reserved = self.reserved_anchor_count
        if reserved == 0:
            return
        states, targets = build_pancake_anchor_states(self.n, one_indexed=False)
        source_id = self._source_to_id["anchor"]
        # Записываем в зарезервированные слоты [0, reserved)
        for i in range(reserved):
            self._evict_position(i)
            
            state_tensor = torch.tensor(states[i], dtype=torch.long)
            self._states[i] = state_tensor
            self._targets[i] = float(targets[i])
            self._confidence[i] = float(confidence)
            self._priorities[i] = 1.0
            self._source_ids[i] = source_id
            self._steps[i] = 0
            
            key = tuple(states[i])
            self._keys[i] = key
            self._index[key] = i
        
        # Обновляем размер буфера
        self._size = max(self._size, reserved)
        self._invalidate()
        print(f"Seeded {reserved} anchor states in reserved slots [0, {reserved})")

    
# ============================================================================
# Transformer encoder
# ============================================================================


class TransformerStateEncoder(nn.Module):
    def __init__(self, n: int, d_model: int, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError("d_model must be even for value/position embeddings")
        self.n = n
        self.d_model = d_model
        self.value_emb = nn.Embedding(n, d_model // 2)
        self.pos_emb = nn.Embedding(n, d_model // 2)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, n = x.shape
        positions = torch.arange(n, device=x.device).unsqueeze(0).expand(batch, -1)
        h = torch.cat([self.value_emb(x), self.pos_emb(positions)], dim=-1)
        return self.out_norm(self.transformer(h).mean(dim=1))


# ============================================================================
# Dual-stream Value/Position Graph GNN encoder
# ============================================================================


class DualStreamGNNEncoder(nn.Module):
    """Dual-stream graph encoder over pancake values.

    Nodes are pancake values 0..N-1. Each node knows its normalized value and
    current normalized position. The value stream runs over fixed value-adjacent
    edges. The position stream runs over state-dependent current-stack-adjacent
    edges. Both streams include explicit self-loop edges with edge type 2.
    """

    FORWARD_EDGE = 0
    BACKWARD_EDGE = 1
    SELF_EDGE = 2

    def __init__(self, n: int, d_model: int, num_layers: int = 2, dropout: float = 0.1, validate_states: bool = False):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError("d_model must be even for dual streams")
        self.n = n
        self.d_model = d_model
        self.stream_dim = d_model // 2
        self.validate_states = validate_states

        self.value_node_emb = nn.Sequential(
            nn.Linear(2, self.stream_dim),
            nn.GELU(),
            nn.Linear(self.stream_dim, self.stream_dim),
        )
        self.position_node_emb = nn.Sequential(
            nn.Linear(2, self.stream_dim),
            nn.GELU(),
            nn.Linear(self.stream_dim, self.stream_dim),
        )

        self.value_edge_emb = nn.Embedding(3, d_model)
        self.pos_edge_emb = nn.Embedding(3, d_model)

        self.value_convs = nn.ModuleList([
            GATv2Conv(
                in_channels=self.stream_dim,
                out_channels=self.stream_dim,
                edge_dim=d_model,
                heads=4,
                concat=False,
                dropout=dropout,
                add_self_loops=False,
            )
            for _ in range(num_layers)
        ])
        self.pos_convs = nn.ModuleList([
            GATv2Conv(
                in_channels=self.stream_dim,
                out_channels=self.stream_dim,
                edge_dim=d_model,
                heads=4,
                concat=False,
                dropout=dropout,
                add_self_loops=False,
            )
            for _ in range(num_layers)
        ])
        self.value_norms = nn.ModuleList([nn.LayerNorm(self.stream_dim) for _ in range(num_layers)])
        self.pos_norms = nn.ModuleList([nn.LayerNorm(self.stream_dim) for _ in range(num_layers)])

        self.register_buffer("value_edge_index_template", self._build_value_edges(n), persistent=False)
        self.register_buffer("value_edge_type_template", self._build_value_edge_types(n), persistent=False)
        self.register_buffer("pos_edge_type_template", self._build_position_edge_types(n), persistent=False)

        readout_dim = d_model * 6
        self.readout_proj = nn.Sequential(
            nn.Linear(readout_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.out_norm = nn.LayerNorm(d_model)

    def _build_value_edges(self, n: int) -> torch.Tensor:
        edges: list[list[int]] = []
        for val in range(n - 1):
            edges.append([val, val + 1])
            edges.append([val + 1, val])
        for val in range(n):
            edges.append([val, val])
        return torch.tensor(edges, dtype=torch.long).t().contiguous()

    def _build_value_edge_types(self, n: int) -> torch.Tensor:
        return torch.tensor([self.FORWARD_EDGE, self.BACKWARD_EDGE] * (n - 1) + [self.SELF_EDGE] * n, dtype=torch.long)

    def _build_position_edge_types(self, n: int) -> torch.Tensor:
        # Position edges are ordered as all left->right, then all right->left,
        # then self loops. This differs from the pair-interleaved value graph.
        return torch.cat([
            torch.full((n - 1,), self.FORWARD_EDGE, dtype=torch.long),
            torch.full((n - 1,), self.BACKWARD_EDGE, dtype=torch.long),
            torch.full((n,), self.SELF_EDGE, dtype=torch.long),
        ])

    def _build_position_edges(self, x: torch.Tensor) -> torch.Tensor:
        batch, n = x.shape
        device = x.device
        left_vals = x[:, :-1]
        right_vals = x[:, 1:]
        edges_lr = torch.stack([left_vals, right_vals], dim=-1)
        edges_rl = torch.stack([right_vals, left_vals], dim=-1)
        self_vals = torch.arange(n, device=device).view(1, n, 1).expand(batch, -1, -1)
        edges_self = torch.cat([self_vals, self_vals], dim=-1)
        edges = torch.cat([edges_lr, edges_rl, edges_self], dim=1).reshape(batch * (3 * n - 2), 2).t().contiguous()
        offsets = torch.arange(batch, device=device).repeat_interleave(3 * n - 2) * n
        return edges + offsets.unsqueeze(0)

    def _batched_value_edges(self, batch: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        edge_index = self.value_edge_index_template.to(device).repeat(1, batch)
        per_graph_edges = self.value_edge_index_template.shape[1]
        offsets = torch.arange(batch, device=device).repeat_interleave(per_graph_edges) * self.n
        edge_index = edge_index + offsets.unsqueeze(0)
        edge_type = self.value_edge_type_template.to(device).repeat(batch)
        return edge_index, edge_type

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.validate_states:
            validate_permutation_states(x, n=self.n)
        batch, n = x.shape
        device = x.device

        positions = torch.empty(batch, n, device=device, dtype=torch.float32)
        pos_tensor = torch.arange(n, device=device, dtype=torch.float32).unsqueeze(0).expand(batch, -1)
        positions.scatter_(1, x, pos_tensor)
        values = torch.arange(n, device=device, dtype=torch.float32).unsqueeze(0).expand(batch, -1)

        value_feats = torch.stack([values / max(1, n - 1), positions / max(1, n - 1)], dim=-1)
        # Position stream uses the same nodes but swaps emphasis: current position
        # is the primary coordinate and value identity is context.
        pos_feats = torch.stack([positions / max(1, n - 1), values / max(1, n - 1)], dim=-1)
        h_value = self.value_node_emb(value_feats).reshape(batch * n, self.stream_dim)
        h_pos = self.position_node_emb(pos_feats).reshape(batch * n, self.stream_dim)

        graph_batch = torch.arange(batch, device=device).repeat_interleave(n)
        value_edges, value_edge_types = self._batched_value_edges(batch, device)
        value_edge_attr = self.value_edge_emb(value_edge_types)
        pos_edges = self._build_position_edges(x)
        pos_edge_attr = self.pos_edge_emb(self.pos_edge_type_template.to(device).repeat(batch))

        for v_conv, v_norm, p_conv, p_norm in zip(self.value_convs, self.value_norms, self.pos_convs, self.pos_norms, strict=True):
            h_value = F.gelu(v_norm(v_conv(h_value, value_edges, edge_attr=value_edge_attr) + h_value))
            h_pos = F.gelu(p_norm(p_conv(h_pos, pos_edges, edge_attr=pos_edge_attr) + h_pos))

        h = torch.cat([h_value, h_pos], dim=-1)
        h_nodes = h.reshape(batch, n, self.d_model)
        top_values = x[:, 0]
        bottom_values = x[:, -1]
        batch_idx = torch.arange(batch, device=device)
        special = torch.cat([
            h_nodes[batch_idx, top_values],
            h_nodes[batch_idx, bottom_values],
            h_nodes[:, 0],
            h_nodes[:, n - 1],
        ], dim=-1)
        pooled = torch.cat([global_mean_pool(h, graph_batch), global_max_pool(h, graph_batch), special], dim=-1)
        return self.out_norm(self.readout_proj(pooled))


# ============================================================================
# True multi-hop MPNN neighbor aggregator
# ============================================================================


@dataclass
class MPNNConfig:
    max_neighbors_per_hop: int = 49
    num_hops: int = 3
    use_stratified_sampling: bool = True
    adaptive_to_n: bool = True
    use_policy_sampling: bool = False
    policy_topk_fraction: float = 0.5
    max_frontier_states: int = 100000
    # This is a memory cap inside each chosen hop depth, not a replacement for
    # num_hops. If hop=3 and branching is large, the frontier can grow as K^3;
    # this cap keeps GPU memory bounded while preserving root-balanced samples.


class MPNNNeighborAggregator(MessagePassing):
    """True multi-hop sampled neighbor aggregator.

    Each hop expands the previous frontier, but messages are scattered back to
    the original batch id through parent tracking. The class uses PyG's
    MessagePassing.propagate() for message construction and aggregation.
    """

    def __init__(self, d_model: int, num_actions: int, config: MPNNConfig, dropout: float = 0.1):
        super().__init__(aggr="mean", flow="source_to_target")
        self.config = copy.deepcopy(config)
        self.d_model = d_model
        self.num_actions = num_actions
        self.action_emb = nn.Embedding(num_actions, d_model)
        self.hop_emb = nn.Embedding(config.num_hops + 1, d_model)
        self.msg_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model * 3, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
            )
            for _ in range(config.num_hops)
        ])
        self.update_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
            )
            for _ in range(config.num_hops)
        ])
        self.hop_attention = nn.MultiheadAttention(d_model, num_heads=4, dropout=dropout, batch_first=True)
        self.hop_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.out_proj = nn.Linear(d_model, d_model)
        self._active_msg_mlp: nn.Module | None = None

    def _get_adaptive_k(self, n: int, hop: int) -> int:
        base_k = self.config.max_neighbors_per_hop
        if self.config.adaptive_to_n:
            base_k = min(base_k, n - 1)
            base_k = max(1, int(math.ceil(base_k / (hop + 1))))
        return min(max(1, base_k), n - 1)

    def _actions_for_frontier(self, states: torch.Tensor, k: int, policy_logits: torch.Tensor | None, root_ids: torch.Tensor) -> torch.Tensor:
        frontier_size, n = states.shape
        device = states.device
        all_actions = torch.arange(2, n + 1, device=device)
        if k >= n - 1:
            return all_actions.view(1, -1).expand(frontier_size, -1)

        if self.config.use_policy_sampling and policy_logits is not None:
            root_policy = policy_logits.index_select(0, root_ids)
            top_count = min(k, max(1, int(round(k * self.config.policy_topk_fraction))))
            top_actions = torch.topk(root_policy, k=top_count, dim=1).indices + 2
            if top_count == k:
                return top_actions.sort(dim=1).values
            if self.config.use_stratified_sampling:
                remaining_k = k - top_count
                stride = max(1, (n - 1) // remaining_k)
                stratified = all_actions[::stride][:remaining_k].view(1, -1).expand(frontier_size, -1)
            else:
                probs = F.softmax(root_policy, dim=1)
                stratified = torch.multinomial(probs, num_samples=k - top_count, replacement=False) + 2
            return torch.cat([top_actions, stratified], dim=1)[:, :k]

        if self.config.use_stratified_sampling:
            if k == 1:
                actions = torch.tensor([n], device=device)
            elif k == 2:
                actions = torch.tensor([2, n], device=device)
            else:
                interior = all_actions[1:-1]
                remaining = k - 2
                stride = max(1, math.ceil(interior.numel() / remaining))
                actions = torch.cat([torch.tensor([2], device=device), interior[::stride][:remaining], torch.tensor([n], device=device)])
            return actions.unique(sorted=True).view(1, -1).expand(frontier_size, -1)

        perm = torch.rand(frontier_size, n - 1, device=device).argsort(dim=1)[:, :k]
        return perm + 2

    def _cap_frontier(
        self,
        flat_neighbors: torch.Tensor,
        child_root_ids: torch.Tensor,
        flat_actions: torch.Tensor,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Root-balanced random cap for a too-large frontier.

        A single global random cap can accidentally remove all descendants of a
        hard root state. This vectorized cap keeps approximately
        ceil(max_frontier_states / batch_size) descendants per original root
        before applying the final global bound.
        """
        max_total = int(self.config.max_frontier_states)
        if max_total <= 0 or flat_neighbors.shape[0] <= max_total:
            return flat_neighbors, child_root_ids, flat_actions

        per_root = max(1, math.ceil(max_total / max(1, batch_size)))
        num_items = child_root_ids.numel()
        random_tie_break = torch.rand(num_items, device=child_root_ids.device, dtype=torch.float64)
        sort_key = child_root_ids.to(torch.float64) * 2.0 + random_tie_break
        order = torch.argsort(sort_key)
        sorted_roots = child_root_ids.index_select(0, order)
        new_group = torch.ones(num_items, dtype=torch.bool, device=child_root_ids.device)
        new_group[1:] = sorted_roots[1:] != sorted_roots[:-1]
        positions = torch.arange(num_items, device=child_root_ids.device)
        group_starts = torch.where(new_group, positions, torch.zeros_like(positions))
        group_starts = torch.cummax(group_starts, dim=0).values
        rank_within_root = positions - group_starts
        keep_order = order[rank_within_root < per_root][:max_total]
        return (
            flat_neighbors.index_select(0, keep_order),
            child_root_ids.index_select(0, keep_order),
            flat_actions.index_select(0, keep_order),
        )

    def message(self, child_j: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        if self._active_msg_mlp is None:
            raise RuntimeError("MPNN message MLP was not set before propagate().")
        return self._active_msg_mlp(torch.cat([child_j, edge_attr], dim=-1))

    def forward(
        self,
        x_center: torch.Tensor,
        states: torch.Tensor,
        model: "PancakeRLModel",
        policy_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, n = states.shape
        device = states.device
        center_node_count = batch
        hop_outputs = [x_center]
        frontier_states = states
        frontier_root_ids = torch.arange(batch, device=device)

        for hop_idx in range(self.config.num_hops):
            # 1. Выбор действий для текущего фронта
            k = self._get_adaptive_k(n, hop_idx)
            actions = self._actions_for_frontier(frontier_states, k, policy_logits, frontier_root_ids)
            k_eff = actions.shape[1]
            neighbors = apply_flip_actions(frontier_states, actions, normalize=False)
            flat_neighbors = neighbors.reshape(-1, n)
            child_root_ids = frontier_root_ids.repeat_interleave(k_eff)
            flat_actions = actions.reshape(-1)

            # 2. Ограничение числа соседей
            flat_neighbors, child_root_ids, flat_actions = self._cap_frontier(
                flat_neighbors, child_root_ids, flat_actions, batch
            )

            total_children = flat_neighbors.shape[0]

            # 3. Чанковая агрегация
            chunk_size = 12000   # можно увеличить до 8192 или 16384
            # Накопители всегда float32 для совместимости с возможным bfloat16 из autocast
            aggregated = torch.zeros(center_node_count, self.d_model, device=device, dtype=torch.float32)
            count = torch.zeros(center_node_count, 1, device=device, dtype=torch.float32)

            for start in range(0, total_children, chunk_size):
                end = min(start + chunk_size, total_children)

                chunk_states = flat_neighbors[start:end]
                chunk_actions = flat_actions[start:end]
                chunk_roots = child_root_ids[start:end]

                child_emb = torch.utils.checkpoint.checkpoint(
                    model.encode_state, chunk_states, use_reentrant=False
                )

                act_feat = self.action_emb(chunk_actions - 2)
                hop_feat = self.hop_emb(torch.full((child_emb.shape[0],), hop_idx + 1, device=device, dtype=torch.long))
                edge_attr = torch.cat([act_feat, hop_feat], dim=-1)

                messages = self.msg_mlps[hop_idx](torch.cat([child_emb, edge_attr], dim=-1))

                # Приводим сообщения к float32 для корректного scatter_add_
                aggregated.scatter_add_(0, chunk_roots.unsqueeze(1).expand_as(messages), messages.float())
                count.scatter_add_(0, chunk_roots.unsqueeze(1), torch.ones_like(messages[:, :1], dtype=torch.float32))

            aggregated = aggregated / count.clamp(min=1.0)
            torch.cuda.empty_cache()

            # 4. Обновление центрального представления
            updated = self.update_mlps[hop_idx](torch.cat([x_center, aggregated], dim=-1))
            hop_outputs.append(updated)

            # 5. Передача фронта на следующий хоп
            frontier_states = flat_neighbors
            frontier_root_ids = child_root_ids

        # Финальная обработка всех хопов
        all_hops = torch.stack(hop_outputs, dim=1)
        query = self.hop_query.expand(batch, -1, -1)
        attended, _ = self.hop_attention(query, all_hops, all_hops)
        return self.out_proj(attended.squeeze(1))


# ============================================================================
# Full model
# ============================================================================


class PancakeRLModel(nn.Module):
    def __init__(
        self,
        n: int,
        d_model: int,
        encoder_type: str,
        mpnn_config: MPNNConfig | None = None,
        num_layers: int = 2,
        dropout: float = 0.1,
        validate_states: bool = False,
        value_init_strategy: str = "theory_midpoint",
    ):
        super().__init__()
        self.n = n
        self.d_model = d_model
        self.encoder_type = encoder_type
        self.num_layers = num_layers
        self.dropout = dropout
        self.validate_states = validate_states
        self.value_init_strategy = value_init_strategy
        if encoder_type == "transformer":
            self.state_encoder = TransformerStateEncoder(n, d_model, num_layers, dropout)
        elif encoder_type == "value_graph":
            self.state_encoder = DualStreamGNNEncoder(n, d_model, num_layers, dropout, validate_states=validate_states)
        else:
            raise ValueError(f"Unknown encoder type: {encoder_type}")

        self.mpnn_config = copy.deepcopy(mpnn_config) if mpnn_config is not None else MPNNConfig(
            max_neighbors_per_hop=min(20, n - 1),
            num_hops=2 if n <= 30 else 3,
            adaptive_to_n=True,
        )
        self.neighbor_agg = MPNNNeighborAggregator(d_model, n - 1, self.mpnn_config, dropout)
        self.value_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.policy_head = nn.Linear(d_model, n - 1)
        nn.init.constant_(self.value_head[-1].bias, initial_value_prior(n, value_init_strategy))

    def make_target_copy(self) -> "PancakeRLModel":
        target = PancakeRLModel(
            self.n,
            self.d_model,
            self.encoder_type,
            mpnn_config=copy.deepcopy(self.mpnn_config),
            num_layers=self.num_layers,
            dropout=self.dropout,
            validate_states=self.validate_states,
            value_init_strategy=self.value_init_strategy,
        )
        target.load_state_dict(self.state_dict())
        return target

    def encode_state(self, states: torch.Tensor) -> torch.Tensor:
        if self.validate_states:
            validate_permutation_states(states, n=self.n)
        return self.state_encoder(states)

    def forward(self, states: torch.Tensor, use_neighbors: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        states = as_batched_long(states, n=self.n, normalize=True)
        current = self.encode_state(states)
        logits = self.policy_head(current)
        context = self.neighbor_agg(current, states, self, logits) if use_neighbors else torch.zeros_like(current)
        value = self.value_head(torch.cat([current, context], dim=-1)).squeeze(-1)
        return value, logits

    @torch.inference_mode()
    def heuristic(self, states: torch.Tensor, use_neighbors: bool = False) -> torch.Tensor:
        value, _ = self.forward(states, use_neighbors=use_neighbors)
        return value.clamp(min=0).float()


# ============================================================================
# Bellman targets and search
# ============================================================================


def mellowmin(values: torch.Tensor, *, tau: float, dim: int = -1) -> torch.Tensor:
    if tau <= 0:
        return values.min(dim=dim).values
    n_actions = values.shape[dim]
    return -tau * (torch.logsumexp(-values / tau, dim=dim) - math.log(max(1, n_actions)))


@torch.inference_mode()
def evaluate_model_values_batched(
    model: nn.Module,
    states: torch.Tensor,
    *,
    batch_size: int = 512,
    amp: bool = True,
    use_neighbors: bool = True,
) -> torch.Tensor:
    device = next(model.parameters()).device
    x = as_batched_long(states, device=device)
    outputs: list[torch.Tensor] = []
    enabled = bool(amp and device.type == "cuda")
    for start in range(0, x.shape[0], batch_size):
        chunk = x[start : start + batch_size]
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled):
            value = model.heuristic(chunk, use_neighbors=use_neighbors) if hasattr(model, "heuristic") else model(chunk)[0]
            outputs.append(value.float().detach())
    return torch.cat(outputs, dim=0) if outputs else torch.empty(0, dtype=torch.float32, device=device)


@torch.no_grad()
def compute_bellman_batch(
    states: torch.Tensor,
    target_model: PancakeRLModel,
    *,
    gamma: float = 0.99,
    tau: float = 0.35,
    policy_tau: float = 0.45,
    amp: bool = True,
    target_use_neighbors: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = next(target_model.parameters()).device
    x = as_batched_long(states, device=device, n=target_model.n)
    n = x.shape[-1]
    actions = torch.arange(2, n + 1, device=device).view(1, -1).expand(x.shape[0], -1)
    neighbors = apply_flip_actions(x, actions, normalize=False)
    flat = neighbors.reshape(x.shape[0] * actions.shape[1], n)
    values = evaluate_model_values_batched(
        target_model,
        flat,
        batch_size=256,
        amp=amp,
        use_neighbors=target_use_neighbors,
    ).reshape(x.shape[0], actions.shape[1])
    q = 1.0 + gamma * values
    targets = mellowmin(q, tau=tau, dim=1)
    policy = torch.softmax(-q.detach() / max(1e-6, policy_tau), dim=1)
    targets[is_goal(x, n).to(device)] = 0.0
    return targets, actions, policy


@dataclass(frozen=True)
class StreamingSearchResult:
    path_found: bool
    path_length: int
    expanded: int
    flip_sequence: tuple[int, ...] | None = None


@torch.inference_mode()
def batched_neural_beam_search(
    starts: torch.Tensor,
    model: PancakeRLModel,
    *,
    n: int,
    beam_width: int = 256,
    max_steps_extra: int = 65,
    action_branching: int | None = None,
    amp: bool = True,
    use_neighbors: bool = True,
) -> dict:
    device = next(model.parameters()).device
    model = model.eval()
    x = as_batched_long(starts, device=device, n=n)
    total = x.shape[0]

    found = is_goal(x, n)                          # [B]
    path_lengths = torch.zeros(total, dtype=torch.long, device=device)
    expanded = torch.zeros(total, dtype=torch.long, device=device)
    if found.all():
        return {
            "path_found": found.cpu(),
            "path_length": path_lengths.cpu(),
            "expanded": expanded.cpu(),
            "flip_sequences": [() if f else None for f in found.tolist()],
        }

    beam = x.unsqueeze(1)                         # [B, 1, n]
    max_steps = n + max_steps_extra
    A = min(n - 1, action_branching or (n - 1))
    base_actions = torch.linspace(2, n, A, device=device).round().long()
    base_actions = torch.unique(base_actions, sorted=True)
    if base_actions.numel() < A:
        base_actions = torch.arange(2, n + 1, device=device)[:A]
    A = base_actions.numel()
    history_parents = []      # список тензоров [B, beam_w_d]
    history_actions = []      # список тензоров [B, beam_w_d]
    # Для каждого образца храним последний parent и action на момент нахождения цели
    final_parent = torch.full((total,), -1, dtype=torch.long, device=device)
    final_action = torch.full((total,), -1, dtype=torch.long, device=device)

    for depth in range(1, max_steps + 1):
        B, beam_w, _ = beam.shape
        flat_beam = beam.reshape(B * beam_w, n)
        actions_rep = base_actions.view(1, -1).expand(flat_beam.shape[0], -1)
        children_all = apply_flip_actions(flat_beam, actions_rep, normalize=False)
        children = children_all.reshape(B, beam_w * A, n)
        expanded += beam_w * A
        if found.all():
            break
        # Goal check
        child_goal = is_goal(children.reshape(-1, n), n).reshape(B, beam_w * A)
        new_found = child_goal.any(dim=1) & ~found
        if new_found.any():
            # Для каждого только что решённого образца находим первый goal‑индекс
            # first_goal_idx: [B] (только для new_found, остальные не важны)
            # Используем argmax: child_goal – bool, первый True даст индекс
            first_idx = child_goal.float().argmax(dim=1)  # [B]
            # Для new_found образцов запоминаем родителя и действие
            final_parent[new_found] = first_idx[new_found] // A
            final_action[new_found] = first_idx[new_found] % A
            found = found | new_found
            path_lengths[new_found] = depth
        if found.all():
            break
        flat_for_eval = children.reshape(B * beam_w * A, n)
        values = evaluate_model_values_batched(
            model, flat_for_eval, batch_size=512, amp=amp, use_neighbors=use_neighbors
        ).reshape(B, beam_w * A)
        values[found] = float('inf')
        keep = min(beam_width, beam_w * A)
        _, top_indices = torch.topk(values, k=keep, dim=1, largest=False)
        new_parents = top_indices // A          # [B, keep]
        new_actions = top_indices % A           # [B, keep]
        beam = torch.gather(children, dim=1,
                            index=top_indices.unsqueeze(-1).expand(-1, -1, n))
        history_parents.append(new_parents)
        history_actions.append(new_actions)
        # ----- Векторное восстановление путей (без ошибок индексации) -----
    # ----- Векторное восстановление путей (исправлено) -----
    solved_mask = found.cpu()
    paths = [None] * total

    if solved_mask.any():
        solved_ids = torch.where(found)[0]
        for idx, s_id in enumerate(solved_ids.tolist()):
            L = int(path_lengths[s_id].item())
            if L == 0:
                paths[s_id] = ()
                continue

            # Последнее действие — то, что привело к goal
            actions_rev = [final_action[s_id].item()]
            cur_parent = final_parent[s_id].item()

            # Предыдущие L-1 действий — из history (индексы 0..L-2)
            for step in range(L - 2, -1, -1):
                action_taken = history_actions[step][s_id, cur_parent].item()
                new_parent = history_parents[step][s_id, cur_parent].item()
                actions_rev.append(action_taken)
                cur_parent = new_parent

            actions_rev.reverse()
            seq = tuple(base_actions[a].item() for a in actions_rev)
            paths[s_id] = seq

    return {
        "path_found": found.cpu(),
        "path_length": path_lengths.cpu(),
        "expanded": expanded.cpu(),
        "flip_sequences": paths,
    }


def verify_flip_sequence(
    start_state: torch.Tensor,
    actions: tuple[int, ...] | list[int],
    n: int,
) -> bool:
    """Независимо симулирует последовательность флипов и проверяет достижение цели."""
    current = as_batched_long(start_state, n=n).clone()
    for action in actions:
        action_tensor = torch.tensor([[action]], device=current.device, dtype=torch.long)
        # apply_flip_actions возвращает [B, K, N], нужно убрать K dimension (вторая)
        current = apply_flip_actions(current, action_tensor, normalize=False).squeeze(1)
    # current имеет размер [B, N], is_goal возвращает [B]
    result = is_goal(current, n)
    return bool(result[0].item())

# ============================================================================
# Training
# ============================================================================


@dataclass
class TrainConfig:
    n: int = 12
    d_model: int = 128
    num_layers: int = 2
    iterations: int = 1000
    batch_size: int = 256
    lr: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.35
    policy_tau: float = 0.45
    policy_loss_weight: float = 0.01
    eval_interval: int = 100
    eval_samples: int = 20
    max_walk_length: int = 45
    max_steps_extra: int = 35
    replay_capacity: int = 900_000
    target_ema: float = 0.99
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    amp: bool = True
    train_use_neighbors: bool = True
    bellman_target_use_neighbors: bool = False
    eval_use_neighbors: bool = True
    validate_states: bool = False
    value_init_strategy: str = "theory_midpoint"
    sampling_strategy: str = "mixed"  # random, advanced_random, deep_gap, hybrid, mixed
    curriculum_batch_size: int = 1024
    sample_on_device: bool = True
    walk_avoid_inverse: bool = True
    walk_avoid_cycles: bool = True
    walk_cycle_window: int | None = None
    walk_resample_attempts: int = 4
    deep_prefix_steps: int | None = None
    deep_gap_action_samples: int | None = 44
    deep_gap_temperature: float = 0.25
    deep_gap_require_increase: bool = True


def save_checkpoint(model, target_model, optimizer, replay, iteration, path):
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
    torch.save({
        'model_state': model.state_dict(),
        'target_state': target_model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'iteration': iteration,
        'replay_path': path + '_replay.pt',
    }, path)
    replay.save(path + '_replay.pt')


def train_model(model: PancakeRLModel, config: TrainConfig, checkpoint_path: str = "checkpoint.pt", save_every: int = 1200) ->    dict[str, Any]:
    device = torch.device(config.device)
    model = model.to(device)
    target_model = model.make_target_copy().to(device)
    target_model.eval()
    
    replay = SourceWeightedReplayBuffer(capacity=config.replay_capacity, n=config.n, validate_states=config.validate_states)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=bool(config.amp and device.type == "cuda"))
    
    # Резервируем слоты для якорей (выделяем память)
    replay._allocate(config.n)
    start_iteration = 0
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state'])
        target_model.load_state_dict(checkpoint['target_state'])
        optimizer.load_state_dict(checkpoint['optimizer_state'])
        start_iteration = checkpoint['iteration'] + 1
        
        replay_path = checkpoint.get('replay_path')
        if replay_path and os.path.exists(replay_path):
            replay.load(replay_path)
            # Гарантируем, что якоря корректны, в правильных слотах и с высоким приоритетом
            replay.seed_anchors()
        else:
            print(f"Предупреждение: файл буфера '{replay_path}' не найден.")
            # Добавляем якоря при пустом буфере
            replay.seed_anchors()
    else:
        # Добавляем якоря при старте с нуля
        replay.seed_anchors()
    
    total_iterations = config.iterations
    remaining = total_iterations - start_iteration
    if remaining <= 0:
        print(f"Обучение уже завершено (start_iteration={start_iteration} >= {total_iterations})")
        return {"model": model, "metrics": []}

    pbar = tqdm(total=total_iterations, initial=start_iteration, desc=f"Training {model.encoder_type}")
    metrics_log: list[dict[str, float]] = []

    curriculum_lengths = [95, 100, 105, 110]

    for iteration in range(start_iteration, total_iterations):
        pbar.update(1)
        progress = iteration / total_iterations
        current_max_len = int(2 + progress * (config.max_walk_length - 2))
        sampling_device = device if config.sample_on_device else torch.device("cpu")

        # Генерация curriculum данных
        for length in curriculum_lengths:
            if length <= current_max_len:
                states, source = sample_curriculum_states(
                    config, length=length, batch_size=config.curriculum_batch_size, device=sampling_device
                )
                states = states.to(device, non_blocking=True)
                targets, _, _ = compute_bellman_batch(
                    states, target_model, gamma=config.gamma, tau=config.tau,
                    policy_tau=config.policy_tau, amp=config.amp,
                    target_use_neighbors=config.bellman_target_use_neighbors,
                )
                replay.add(states.cpu(), targets.cpu(), source=source)

        if len(replay) < config.batch_size:
            continue

        # Шаг обучения
        states, targets, weights, _ = replay.sample(config.batch_size, device=device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=bool(config.amp and device.type == "cuda")):
            pred_values, pred_logits = model(states, use_neighbors=config.train_use_neighbors)
            value_loss = (F.smooth_l1_loss(pred_values, targets, reduction="none") * weights).mean()
            policy_loss = torch.tensor(0.0, device=device)
            if config.policy_loss_weight > 0:
                actions = torch.arange(2, config.n + 1, device=device).view(1, -1).expand(states.shape[0], -1)
                neighbors = apply_flip_actions(states, actions, normalize=False)
                batch, k, n = neighbors.shape
                with torch.no_grad():
                    neighbor_values = evaluate_model_values_batched(
                        target_model, neighbors.reshape(batch * k, n),
                        use_neighbors=config.bellman_target_use_neighbors, amp=config.amp,
                    ).reshape(batch, k)
                    q = 1.0 + config.gamma * neighbor_values
                    policy_targets = F.softmax(-q / max(1e-6, config.policy_tau), dim=1)
                policy_loss = F.kl_div(F.log_softmax(pred_logits, dim=1), policy_targets, reduction="batchmean")
            loss = value_loss + config.policy_loss_weight * policy_loss

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        with torch.no_grad():
            for p, p_target in zip(model.parameters(), target_model.parameters(), strict=True):
                p_target.data.mul_(config.target_ema).add_(p.data, alpha=1.0 - config.target_ema)

        pbar.set_postfix({
            "loss": f"{loss.item():.3f}",
            "value": f"{value_loss.item():.3f}",
            "policy": f"{policy_loss.item():.3f}",
            "replay": len(replay),
            "max_len": current_max_len,
        })

        # Сохранение чекпойнта каждые save_every итераций
        if (iteration + 1) % save_every == 0:
            save_checkpoint(model, target_model, optimizer, replay, iteration, checkpoint_path)

        # Eval
        if (iteration + 1) % config.eval_interval == 0:
            model.eval()
            test_states = []
            for length in [15, 30, 55, 80]:
                s, _ = random_walk_from_goal(config.n, batch_size=max(1, config.eval_samples // 4), length=length, device=device)
                test_states.append(s)
            test_states = torch.cat(test_states, dim=0)[: config.eval_samples]

            results = batched_neural_beam_search(
                test_states, model, n=config.n, beam_width=64, max_steps_extra=65,
                amp=config.amp, use_neighbors=config.eval_use_neighbors,
            )
            found = results["path_found"]
            path_lengths = results["path_length"]
            successes = int(found.sum().item())
            total_path_length = int(path_lengths[found].sum().item()) if successes > 0 else 0

            verified_count = 0
            for i, (solved, seq) in enumerate(zip(found.tolist(), results["flip_sequences"])):
                if solved and seq is not None:
                    if verify_flip_sequence(test_states[i], seq, config.n):
                        verified_count += 1

            success_rate = successes / max(1, len(test_states))
            verified_rate = verified_count / max(1, successes) if successes > 0 else 0.0
            avg_path = total_path_length / successes if successes > 0 else 0.0

            metrics_log.append({
                "iteration": float(iteration + 1),
                "success_rate": float(success_rate),
                "verified_rate": float(verified_rate),
                "avg_path_length": float(avg_path),
                "value_loss": float(value_loss.item()),
            })
            print(f"\n[Iter {iteration+1}] SR={success_rate:.3f}, Verified={verified_rate:.3f}, Path={avg_path:.1f}, Loss={value_loss.item():.3f}")
            model.train()

    pbar.close()
    # Финальное сохранение
    save_checkpoint(model, target_model, optimizer, replay, total_iterations - 1, checkpoint_path)
    return {"model": model, "metrics": metrics_log}

# ============================================================================
# Main comparison
# ============================================================================


def main() -> dict[str, Any]:
    set_seed(42)
    torch.backends.cudnn.benchmark = True
    config = TrainConfig(
        n=100,
        d_model=256,
        num_layers=2,
        iterations=10000,
        batch_size=256,
        eval_interval=10000,
        eval_samples=10,
        max_walk_length=115,
        train_use_neighbors=True,
        bellman_target_use_neighbors=False,
        eval_use_neighbors=True,
        value_init_strategy="theory_midpoint",
        sampling_strategy="mixed",
        sample_on_device=True,
        walk_avoid_cycles=True,
        deep_gap_temperature=0.25,
    )
    mpnn_config = MPNNConfig(
        max_neighbors_per_hop=min(75, config.n - 1),
        num_hops=2,
        use_stratified_sampling=True,
        adaptive_to_n=True,
        use_policy_sampling=False,
        max_frontier_states=100000,
    )

    print("=" * 80)
    print("Pancake Sorting Architecture Comparison (Research Fixed)")
    print("=" * 80)
    print(f"Task: n={config.n}, device={config.device}, iterations={config.iterations}")

    results: dict[str, Any] = {}
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    for encoder_type in ["value_graph"]:
        print(f"\nArchitecture: {encoder_type} + true multi-hop MPNN")
        model = PancakeRLModel(
            config.n,
            config.d_model,
            encoder_type,
            mpnn_config=mpnn_config,
            num_layers=config.num_layers,
            validate_states=config.validate_states,
            value_init_strategy=config.value_init_strategy,
        )

        # --- Проверка доступных сохранений ---
        full_ckpt = "/marimo/save_for_n100_RL/checkpoint_n100_iter8400_len97.pt"          # полный чекпоинт (веса, оптимизатор, буфер)
        weights_only = None  # только веса модели, можно добавить путь

        if os.path.exists(full_ckpt):
            print(f"Загружен полный чекпоинт: {full_ckpt}")
            start_time = time.time()
            result = train_model(model, config, checkpoint_path=full_ckpt)
        elif os.path.exists(weights_only):
            print(f"Полный чекпоинт не найден. Загружены веса из: {weights_only}")
            checkpoint = torch.load(weights_only, map_location="cpu")
            model.load_state_dict(checkpoint['model_state'])
            start_time = time.time()
            result = train_model(model, config)                     # чистый буфер
        else:
            print("Сохранения не найдены, обучение с нуля.")
            start_time = time.time()
            result = train_model(model, config)

        elapsed = time.time() - start_time
        metrics = result["metrics"]
        results[encoder_type] = {
            "model": model,
            "metrics": metrics,
            "time": elapsed,
            "final_sr": metrics[-1]["success_rate"] if metrics else 0.0,
            "final_path": metrics[-1]["avg_path_length"] if metrics else 0.0,
            "final_verified": metrics[-1].get("verified_rate", 0.0) if metrics else 0.0,
        }

    print("\n" + "=" * 80)
    print("FINAL COMPARISON")
    print("=" * 80)
    print(f"{'Architecture':<20} | {'Final SR':>10} | {'Verified':>10} | {'Avg Path':>10} | {'Time (min)':>12}")
    print("-" * 80)
    for arch_name, result in results.items():
        print(
            f"{arch_name:<20} | {result['final_sr']:>10.3f} | "
            f"{result['final_verified']:>10.3f} | {result['final_path']:>10.1f} | "
            f"{result['time']/60:>12.1f}"
        )
    return results

results = main()
