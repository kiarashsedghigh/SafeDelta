"""FP64 cost definitions. This file knows nothing about checkpoints or the repair code.

Conventions (one row of a matrix, H damped, K = H^-1, K = U^T U with U upper triangular):

  quadratic   1/2 d H d
  c_sum       1/2 sum_S delta_j^2 / K_jj         individually exact prices, summed
  c_chol      1/2 sum_S delta_j^2 / U_jj^2       same, with the denominator the release uses
  c_joint     1/2 delta_S (K_SS)^-1 delta_S      minimum cost of keeping S
  c_seq       1/2 |e|^2, e_S U_SS = delta_S      left-to-right compensation, one column at a time

Always c_joint <= c_seq. Neither c_sum nor c_chol bounds c_joint in either direction.
"""
from dataclasses import dataclass

import numpy as np
import torch

from measure.joint_budget.grouped import solve_grouped


class Unavailable(ArithmeticError):
    """A measurement that could not be made, with the reason that is written to the CSV."""


@dataclass
class Curvature:
    H: torch.Tensor
    K: torch.Tensor
    U: torch.Tensor
    inverse_residual: float  # max |HK - I|


def damped(raw, diagonal, device):
    """FP64 curvature with the recorded damped diagonal.

    The FP32 product X X^T is not exactly symmetric on every CPU or GPU. A quadratic form only
    sees the symmetric part, but a Cholesky solve reads one triangle, so average the two.
    """
    h = raw.to(device=device, dtype=torch.float64)
    h = (h + h.T).div_(2)
    h.diagonal().copy_(diagonal)
    return h


def factor(h):
    lower, info = torch.linalg.cholesky_ex(h)
    if int(info):
        raise Unavailable(f'curvature_not_positive_definite_at_{int(info)}')
    k = torch.cholesky_inverse(lower)
    u, info = torch.linalg.cholesky_ex(k, upper=True)
    if int(info):
        raise Unavailable(f'inverse_not_positive_definite_at_{int(info)}')
    residual = h @ k
    residual.diagonal().sub_(1)
    return Curvature(h, k, u, residual.abs().max().item())


def quadratic_rows(d, h, chunk=256):
    """1/2 d H d for every row, on the CPU in FP64."""
    parts = []
    for block in d.split(chunk):
        x = block.to(device=h.device, dtype=torch.float64)
        parts.append((((x @ h) * x).sum(1) / 2).cpu())
    return torch.cat(parts)


def summed_prices(delta, mask, denominators):
    """1/2 sum over the kept set of delta^2 / denominator, per row."""
    z = delta.double().masked_fill(~mask, 0.)
    return (z.square() / denominators.cpu()).sum(1) / 2


def mask_groups(mask):
    packed = np.packbits(mask.numpy(), axis=1)
    _, labels, counts = np.unique(packed, axis=0, return_inverse=True, return_counts=True)
    order = torch.from_numpy(labels.reshape(-1).argsort(kind='stable'))
    return order.split(counts.tolist())


def joint_rows(delta, mask, curve, name):
    """Exact constrained minimum per row, through the repository's verified grouped solver."""
    try:
        d, info = solve_grouped(delta, mask, curve.H, module=name)
    except (ArithmeticError, torch.linalg.LinAlgError) as error:
        raise Unavailable(f'joint_solve_failed: {error}') from error
    return quadratic_rows(d, curve.H), info


def sequential_rows(delta, mask, u):
    """Cost of column-by-column compensation in Safe Delta's order, without its groups of four."""
    result = torch.zeros(len(delta), dtype=torch.float64)
    for rows in mask_groups(mask):
        s = mask[rows[0]].nonzero().flatten()
        if not len(s):
            continue
        ids = s.to(u.device)
        rhs = delta[rows][:, s].to(device=u.device, dtype=torch.float64)
        e = torch.linalg.solve_triangular(u[ids[:, None], ids], rhs, upper=True, left=False)
        result[rows] = (e.square().sum(1) / 2).cpu()
    return result


def ratio(numerator, denominator):
    """None = a quantity is unavailable; nan = 0/0 (undefined); inf = positive cost over zero."""
    if numerator is None or denominator is None:
        return None
    if denominator == 0:
        return float('nan') if numerator == 0 else float('inf')
    return numerator / denominator
