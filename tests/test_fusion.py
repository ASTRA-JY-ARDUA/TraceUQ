import torch

from traceuq import PriorRelFuse, sensitivity

from conftest import random_problem


def test_weights_and_prior_sum_to_one(problem):
    fuse, kappa, _, u = problem
    a, a0 = fuse.weights(kappa, u[None])
    assert torch.allclose(a.sum(2) + a0, torch.ones_like(a0), atol=1e-12)
    if torch.isinf(fuse.log_prior):
        assert (a0 == 0).all()


def test_sensitivity_matches_autograd(problem):
    fuse, kappa, evidence, u = problem
    u_mean = u.mean(0).requires_grad_(True)
    s = sensitivity(fuse, kappa, evidence, u_mean)
    row, col, radius = 4, 5, fuse.radius
    for c in range(evidence.shape[-1]):
        grad, = torch.autograd.grad(s['z'][c, row, col], u_mean, retain_graph=True)
        window = grad[row - radius:row + radius + 1, col - radius:col + radius + 1].reshape(-1)
        assert torch.allclose(window, s['g'][c, :, row, col], atol=1e-13)
        outside = grad.clone()
        outside[row - radius:row + radius + 1, col - radius:col + radius + 1] = 0
        assert (outside == 0).all()


def test_sensitivities_sum_to_prior_share(problem):
    fuse, kappa, evidence, u = problem
    s = sensitivity(fuse, kappa, evidence, u.mean(0))
    assert torch.allclose(s['g'].sum(1), s['a0'][None] * s['z'], atol=1e-13)


def test_common_shift_cancels_only_without_prior():
    for prior, cancels in ((0.0, True), (2.0, False)):
        fuse, kappa, evidence, u = random_problem(prior)
        change = (fuse(kappa, evidence, u[None] + 0.7) - fuse(kappa, evidence, u[None])).abs().max()
        assert (change < 1e-12) == cancels


def _centre_uncertainty(prior, self_bias, context_kappa):
    """Uncertainty of an ambiguous centre token whose 3 x 3 context is clear and stable."""
    fuse = PriorRelFuse(dim=8, key_dim=4, radius=1, self_bias=self_bias, prior=prior).double()
    kappa = torch.full((1, 9, 5, 5), context_kappa, dtype=torch.float64)
    kappa[:, 4] = self_bias
    evidence = torch.zeros(1, 5, 5, 3, dtype=torch.float64)
    evidence[..., 1] = 3.5
    evidence[:, 2, 2, 1] = 2.0
    clarity = torch.full((1, 16, 5, 5), 0.88, dtype=torch.float64)
    clarity[:, :, 2, 2] = torch.linspace(0.10, 0.55, 16, dtype=torch.float64)
    probs = fuse(kappa, evidence, (clarity + 0.02).log())[0, :, 2, 2].softmax(-1)
    return probs.var(0, unbiased=False).sum()


def test_rejected_context_raises_uncertainty_only_with_prior():
    """When the context stops matching, the anchor keeps the token from falling back on itself."""
    without = _centre_uncertainty(0.0, 6.0, -3.0) / _centre_uncertainty(0.0, 6.0, 0.0)
    anchored = _centre_uncertainty(1.65, 1.0, -3.0) / _centre_uncertainty(1.65, 1.0, 0.0)
    assert without < 0.5
    assert anchored > 1.5
