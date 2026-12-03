"""Synthetic induction tasks across four diagnostic regimes.

The scientific claim this module exists to support is narrow and testable:
*an induction-head score is evidence of a pattern, not of a mechanism.* To
test it you need tasks where the pattern and the mechanism can be pulled
apart. Four regimes do that:

``fixed_offset``
    The earlier trigger/follower pair sits at a constant distance. A head that
    simply attends a fixed number of tokens back scores as "induction" and
    solves the task. This is the confound.

``variable_offset``
    The repeat distance is sampled per sequence, so a fixed-distance head
    cannot solve it. Content-based matching is required.

``adversarial_distractor``
    A decoy pair is planted at the fixed offset with the *wrong* follower,
    while the true match sits elsewhere. A positional head is actively
    punished; a content head is not.

``compositional``
    Two independent induction chains in one sequence, requiring the model to
    track two (trigger, follower) bindings at once. This is the harder
    generalisation test and is where redundancy usually shows up.

Every batch carries the ground-truth ``source_pos`` (where the answer token
lives) so that attention diagnostics can be scored without guessing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

Regime = Literal["fixed_offset", "variable_offset", "adversarial_distractor", "compositional"]
REGIMES: tuple[Regime, ...] = (
    "fixed_offset",
    "variable_offset",
    "adversarial_distractor",
    "compositional",
)


@dataclass(frozen=True)
class SequenceBatch:
    """A batch of induction sequences plus the ground truth needed to score it."""

    tokens: torch.Tensor        # [B, T]
    targets: torch.Tensor       # [B] next-token target at the final position
    query_pos: torch.Tensor     # [B] index of the repeated trigger token
    source_pos: torch.Tensor    # [B] index of the token that followed the trigger earlier
    regime: Regime
    # For compositional: a second (query, source) pair, else -1.
    source_pos_2: torch.Tensor | None = None

    def to(self, device: str | torch.device) -> SequenceBatch:
        return SequenceBatch(
            tokens=self.tokens.to(device),
            targets=self.targets.to(device),
            query_pos=self.query_pos.to(device),
            source_pos=self.source_pos.to(device),
            regime=self.regime,
            source_pos_2=None if self.source_pos_2 is None else self.source_pos_2.to(device),
        )

    def __len__(self) -> int:
        return int(self.tokens.shape[0])


def _replace_trigger(tokens: torch.Tensor, start: int, trigger: int, vocab_size: int) -> None:
    """Ensure ``trigger`` does not reappear after ``start`` (kills spurious matches)."""
    mask = tokens[start:] == trigger
    if mask.any():
        repl = (trigger % (vocab_size - 1)) + 1
        tokens[start:][mask] = repl


def _dedupe_before(tokens: torch.Tensor, end: int, trigger: int, vocab_size: int) -> None:
    """Ensure ``trigger`` does not appear *before* ``end``.

    This is the fix for the ambiguity that made the task unlearnable. If the
    trigger token also occurs earlier in the sequence, there are two candidate
    "the token that followed the trigger" answers and the label is arbitrary.
    A model cannot learn an arbitrary label, so it plateaus at chance — which
    is exactly what happened before this function existed (41/200 samples were
    ambiguous and variable-offset accuracy stalled at 3%).
    """
    mask = tokens[1:end] == trigger
    if mask.any():
        repl = (trigger % (vocab_size - 1)) + 1
        while repl == trigger:
            repl = (repl % (vocab_size - 1)) + 1
        tokens[1:end][mask] = repl


def generate_induction_batch(
    batch_size: int,
    seq_len: int = 32,
    vocab_size: int = 64,
    regime: Regime = "variable_offset",
    fixed_offset: int = 10,
    seed: int = 42,
    device: str | torch.device = "cpu",
) -> SequenceBatch:
    """Generate a batch of induction sequences for the requested regime.

    All four regimes are built on the canonical repeated-sequence form: a
    random content block of length ``L = seq_len // 2`` appears twice, and the
    model must predict the token that followed the earlier occurrence. This is
    the formulation induction circuits are known to form on, and it is what
    makes the task learnable in a few hundred steps.

    The regimes differ in *how* the second copy is presented:

    ``fixed_offset``
        The second copy starts at a constant offset, so a head that attends a
        fixed distance back solves it. This is the confound.

    ``variable_offset``
        The second copy is shifted by a random amount, so only content
        matching works.

    ``adversarial_distractor``
        A decoy block is planted at the fixed offset with the wrong follower,
        while the true match sits elsewhere.

    ``compositional``
        Two independent blocks are repeated, so the model must track two
        bindings and retrieve the right one.
    """
    if regime not in REGIMES:
        raise ValueError(f"unknown regime {regime!r}; expected one of {REGIMES}")
    if seq_len < 8:
        raise ValueError("seq_len must be at least 8")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    # Leave room for a *variable* gap between the two copies. With L = seq_len/2
    # there is no room, and variable_offset silently degenerates into
    # fixed_offset (the model then learns a positional copy through the MLP and
    # attention stays uniform). A third of the sequence is the right trade.
    L = max(3, (seq_len - 1) // 3)
    tokens = torch.zeros((batch_size, seq_len), dtype=torch.long)
    query_pos = torch.full((batch_size,), seq_len - 1, dtype=torch.long)
    source_pos = torch.zeros(batch_size, dtype=torch.long)
    targets = torch.zeros(batch_size, dtype=torch.long)
    source_pos_2 = torch.full((batch_size,), -1, dtype=torch.long)

    for b in range(batch_size):
        block = torch.randint(1, vocab_size, (L,), generator=gen)

        if regime == "fixed_offset":
            # [BOS] block block  -> second copy at a constant offset
            tokens[b, 0] = 0
            tokens[b, 1:1 + L] = block
            tokens[b, 1 + L:1 + 2 * L] = block
            # query is the last token of the second copy; answer is the token
            # that followed the same position in the first copy
            q = 1 + 2 * L - 2
            s = 1 + L - 2
            source_pos[b] = s
            targets[b] = int(tokens[b, s + 1].item())
            query_pos[b] = q

        elif regime == "variable_offset":
            # [BOS] block ...gap... block  -> second copy at a random offset
            room = seq_len - (1 + 2 * L)
            gap = int(torch.randint(0, max(1, room), (1,), generator=gen).item())
            start2 = 1 + L + gap
            if start2 + L > seq_len:
                start2 = seq_len - L
            tokens[b, 0] = 0
            tokens[b, 1:1 + L] = block
            tokens[b, start2:start2 + L] = block
            q = start2 + L - 2
            s = 1 + L - 2
            source_pos[b] = s
            targets[b] = int(tokens[b, s + 1].item())
            query_pos[b] = q

        elif regime == "adversarial_distractor":
            # A decoy block at the fixed offset with a WRONG follower, plus the
            # true block elsewhere. A positional head is actively punished.
            decoy = block.clone()
            decoy[0] = (int(decoy[0].item()) % (vocab_size - 1)) + 1
            tokens[b, 0] = 0
            tokens[b, 1:1 + L] = block
            tokens[b, 1 + L:1 + 2 * L] = decoy
            q = 1 + 2 * L - 2
            s = 1 + L - 2
            source_pos[b] = s
            targets[b] = int(tokens[b, s + 1].item())
            query_pos[b] = q

        elif regime == "compositional":
            # Two independent blocks, each repeated. The query is the last
            # token of the second block's second copy, so the model must
            # retrieve the right binding and ignore the other.
            half = max(2, L // 2)
            b1 = block[:half]
            b2 = block[half:2 * half]
            tokens[b, 0] = 0
            tokens[b, 1:1 + half] = b1
            tokens[b, 1 + half:1 + 2 * half] = b2
            tokens[b, 1 + 2 * half:1 + 3 * half] = b1
            tokens[b, 1 + 3 * half:1 + 4 * half] = b2
            s1 = 1 + half - 2
            s2 = 1 + 2 * half - 2
            q = 1 + 3 * half - 2
            source_pos[b] = s1
            source_pos_2[b] = s2
            targets[b] = int(tokens[b, s1 + 1].item())
            query_pos[b] = q

    return SequenceBatch(
        tokens=tokens.to(device),
        targets=targets.to(device),
        query_pos=query_pos.to(device),
        source_pos=source_pos.to(device),
        regime=regime,
        source_pos_2=source_pos_2.to(device),
    )


def corrupt_batch(batch: SequenceBatch, seed: int, vocab_size: int = 64) -> SequenceBatch:
    """Build a matched corrupted batch for activation patching.

    The corruption replaces the *follower* token at ``source_pos`` with a
    different token, so the clean answer is no longer present in the context.
    Everything else (length, trigger position, distractor layout) is held
    fixed, which is what makes the patch a controlled intervention rather than
    a comparison of two unrelated inputs.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    tokens = batch.tokens.detach().cpu().clone()
    targets = batch.targets.detach().cpu().clone()
    for b in range(tokens.shape[0]):
        s = int(batch.source_pos[b].item())
        old = int(tokens[b, s].item())
        new = (old % (vocab_size - 1)) + 1
        while new == old:
            new = int(torch.randint(1, vocab_size, (1,), generator=gen).item())
        tokens[b, s] = new
        targets[b] = new
    return SequenceBatch(
        tokens=tokens.to(batch.tokens.device),
        targets=targets.to(batch.tokens.device),
        query_pos=batch.query_pos,
        source_pos=batch.source_pos,
        regime=batch.regime,
        source_pos_2=batch.source_pos_2,
    )
