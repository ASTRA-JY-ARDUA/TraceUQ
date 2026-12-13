import pytest
import torch

from traceuq import PriorRelFuse, log_reliability


def random_problem(prior, kernel='dot', height=9, width=12, states=16, classes=4, radius=2, seed=0):
    """A random fusion module and one random image in float64."""
    generator = torch.Generator().manual_seed(seed)
    dim = 16
    fuse = PriorRelFuse(dim=dim, key_dim=8, radius=radius, self_bias=1.0, prior=prior,
                        kernel=kernel, temperature=2.0).double()
    tokens = torch.randn(1, height, width, dim, dtype=torch.float64, generator=generator)
    kappa = fuse.compatibility(tokens).detach()
    evidence = 2 * torch.randn(1, height, width, classes, dtype=torch.float64, generator=generator)
    clarity = torch.rand(states, height, width, dtype=torch.float64, generator=generator)
    clarity = 0.05 + 0.9 * clarity
    return fuse, kappa, evidence, log_reliability(clarity)


@pytest.fixture(params=[(0.0, 'dot'), (2.0, 'dot'), (2.0, 'cosine')],
                ids=['no-prior', 'prior', 'prior-cosine'])
def problem(request):
    prior, kernel = request.param
    return random_problem(prior, kernel)
