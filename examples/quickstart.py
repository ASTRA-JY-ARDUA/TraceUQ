"""Trace input uncertainty on a small synthetic scene.

The scene has one ambiguous region whose clarity changes from state to state and
a clear, stable surrounding. The fusion module is untrained, so the numbers only
show what each function returns; they are not results.

    python examples/quickstart.py
"""
import torch

from traceuq import (PriorRelFuse, allocate, cell_roles, log_reliability, modulation,
                     region_weights, share)


def main():
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)
    height, width, states, classes, dim = 12, 16, 16, 3, 32

    # Features and class evidence that a backbone and a linear head would provide.
    tokens = torch.randn(1, height, width, dim)
    evidence = 2 * torch.randn(1, height, width, classes)

    # Input states: clear and stable everywhere, except in one region.
    clarity = 0.85 + 0.05 * torch.rand(states, height, width)
    region = torch.zeros(height, width, dtype=torch.bool)
    region[4:8, 6:10] = True
    clarity[:, region] = 0.10 + 0.45 * torch.rand(states, int(region.sum()))
    u = log_reliability(clarity)

    fuse = PriorRelFuse(dim=dim, key_dim=16, radius=2, prior=3.0, kernel='cosine', temperature=2.0)
    kappa = fuse.compatibility(tokens).detach()

    # Output uncertainty of the region and its allocation to the input cells.
    contributions, uncertainty = allocate(fuse, kappa, evidence, u, region_weights(region, u.dtype))
    residual = abs(contributions.sum() - uncertainty) / uncertainty
    print(f'U_B = {uncertainty:.3e}, |sum_j c_j - U_B| / U_B = {residual:.1e}')

    clear_outside = ~region & (clarity.mean(0) >= 0.5)
    groups = (('region B', region), ('clear cells outside B', clear_outside))
    for name, cells in groups:
        part = contributions[cells] / uncertainty
        reinforce, cancel = part.clamp(min=0).sum(), part.clamp(max=0).sum()
        print(f'  {name:22s} reinforce {reinforce:+.1%}  cancel {cancel:+.1%}')

    # Carrier and modulator roles over the whole image.
    maps = modulation(fuse, kappa, evidence, u)
    clear, ambiguous = cell_roles(maps['mean_u'], maps['var_u'])
    gap = (maps['law'] - maps['linearised']).abs().max() / maps['linearised'].abs().max()
    print(f'two-term law vs. autograd of the first-order U: {gap:.1e}')
    for name, cells in (('clear', clear), ('ambiguous', ambiguous)):
        print(f'  {name:9s} cells carry {share(maps["carrier"], cells):.1%} '
              f'and hold {share(maps["exact"], cells):.1%} of the modulation')


if __name__ == '__main__':
    main()
