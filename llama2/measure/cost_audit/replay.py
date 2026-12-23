"""Observe the unmodified SafeDeltaRunner on one matrix.

The masks, cutoffs, charges and pre-cast weights are never recomputed here. They come from the
official code path (measure.run.artifact_repair -> SafeDeltaRunner.adjust_delta) and the
read-only Recorder that this branch already had. The caller must compare the replayed weights
with the checkpoint on disk before trusting them.
"""
from types import SimpleNamespace

import torch

from measure.run import artifact_repair


def olmoe_factor(raw, diagonal, device):
    """The same FP32 operations, in the same order, as measure.olmoe_headroom.repair.repair."""
    h = raw.to(device, copy=True)
    h.diagonal().copy_(diagonal)
    return torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)


def official_replay(base, tuned, factor, scale, device):
    """Returns recorder tiles, 'pre' = working - W0 (FP32), 'saved_weight' (FP16), 'ft_delta'."""
    def source(weight):
        return SimpleNamespace(get=lambda i, name: weight)
    return artifact_repair(0, '', source(base), source(tuned), {'U': factor}, scale, device=device)


def prescribed_cutoffs(factor, rows, scale, tiles, blocksize=2048):
    """Closed form of the release's loss_constraint, to cross-check the recorded cutoffs.

    s/2 is fixed in the code regardless of width, rows/4096 is its `scale`, and the mean
    price of a tile is mean_j 1/U_jj^2. Each kept entry is charged delta^2/U_jj^2, WITHOUT 1/2.
    """
    price = factor.diagonal().double().square().reciprocal().cpu()
    return [price[t['start']:t['stop']].mean().item() * (scale / 2) * (rows / 4096) for t in tiles]
