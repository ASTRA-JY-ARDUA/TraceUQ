import torch

from traceuq import allocate, first_order_uncertainty, output_uncertainty, region_weights

from conftest import random_problem


def _region(height, width, scale=4):
    mask = torch.zeros(height * scale, width * scale, dtype=torch.bool)
    mask[10:22, 14:30] = True
    return region_weights(mask, torch.float64)


def test_allocation_is_complete(problem):
    fuse, kappa, evidence, u = problem
    target = _region(*u.shape[1:])
    contributions, uncertainty = allocate(fuse, kappa, evidence, u, target, nodes=32)
    direct = output_uncertainty(fuse, kappa, evidence, u, target)
    assert torch.isclose(uncertainty, direct, rtol=1e-12)
    assert abs(contributions.sum() - uncertainty) / uncertainty < 1e-4
    assert (contributions < 0).any() and (contributions > 0).any()


def test_first_order_matches_exact_for_small_spread(problem):
    fuse, kappa, evidence, u = problem
    mean_u = u.mean(0)
    small = mean_u + 1e-3 * (u - mean_u)
    target = torch.ones(u.shape[1:], dtype=torch.float64)
    exact = output_uncertainty(fuse, kappa, evidence, small, target)
    assert abs(first_order_uncertainty(fuse, kappa, evidence, small) - exact) / exact < 1e-2


def test_diagonal_estimate_misses_correlated_inputs():
    """Without a prior a shared fluctuation cancels; the diagonal estimate misses it."""
    fuse, kappa, evidence, u = random_problem(prior=0.0)
    common = torch.linspace(-0.5, 0.5, u.shape[0], dtype=torch.float64)[:, None, None]
    shared = u.mean(0) + common
    target = torch.ones(u.shape[1:], dtype=torch.float64)
    assert output_uncertainty(fuse, kappa, evidence, shared, target) < 1e-20
    assert first_order_uncertainty(fuse, kappa, evidence, shared) < 1e-20
    assert first_order_uncertainty(fuse, kappa, evidence, shared, diagonal=True) > 1e-3
