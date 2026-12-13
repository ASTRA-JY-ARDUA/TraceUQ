import torch

from traceuq import cell_roles, modulation, pair_law, sensitivity, share


def _relative(a, b):
    return (a - b).abs().max() / b.abs().max()


def test_law_matches_linearised_modulation(problem):
    fuse, kappa, evidence, u = problem
    target = (torch.rand(u.shape[1:], generator=torch.Generator().manual_seed(1)) > 0.5).double()
    maps = modulation(fuse, kappa, evidence, u, target)
    assert _relative(maps['law'], maps['linearised']) < 1e-10


def test_carriers_sum_to_first_order_uncertainty(problem):
    fuse, kappa, evidence, u = problem
    maps = modulation(fuse, kappa, evidence, u)
    assert torch.isclose(maps['carrier'].sum(), maps['first_order_uncertainty'], rtol=1e-10)


def test_linearised_modulation_matches_exact_for_small_spread(problem):
    fuse, kappa, evidence, u = problem
    mean_u = u.mean(0)
    maps = modulation(fuse, kappa, evidence, mean_u + 1e-3 * (u - mean_u))
    assert _relative(maps['linearised'], maps['exact']) < 1e-2


def test_pair_law_matches_autograd(problem):
    fuse, kappa, evidence, u = problem
    u_mean = u.mean(0)
    law = pair_law(fuse, kappa, evidence, u_mean)
    row, col = 4, 5
    shift = torch.zeros_like(kappa, requires_grad=True)
    g = sensitivity(fuse, kappa + shift, evidence, u_mean)['g']
    for k in (0, fuse.window_cells // 2, fuse.window_cells - 1):
        grad, = torch.autograd.grad(g[:, k, row, col].square().sum(), shift, retain_graph=True)
        assert torch.allclose(grad[0, :, row, col], law['slope'][:, k, row, col], atol=1e-13)


def test_pair_law_changes_sign_at_minus_one(problem):
    fuse, kappa, evidence, u = problem
    law = pair_law(fuse, kappa, evidence, u.mean(0))
    n = fuse.window_cells
    off_diagonal = ~torch.eye(n, dtype=torch.bool)[:, :, None, None].expand_as(law['slope'])
    live = off_diagonal & (law['slope'].abs() > 1e-14)
    assert (law['slope'][live & (law['chi'] > -1)] < 0).all()
    assert (law['slope'][live & (law['chi'] < -1)] > 0).all()


def test_roles_and_shares(problem):
    fuse, kappa, evidence, u = problem
    maps = modulation(fuse, kappa, evidence, u)
    clear, ambiguous = cell_roles(maps['mean_u'], maps['var_u'])
    assert clear.any() and ambiguous.any() and not (clear & ambiguous).any()
    assert 0 <= share(maps['carrier'], clear) <= 1
