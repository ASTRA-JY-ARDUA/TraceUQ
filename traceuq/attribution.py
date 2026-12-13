"""Propagating input uncertainty to the output and allocating it to input cells (Eq. 2).

The input of one image is a set of k states u_1, ..., u_k of the log-reliability
map. The output uncertainty of a target region is the variance of the predicted
class probabilities over these states,

    U = sum_x t_x sum_c Var_h p_c(x; u_h),

with non-negative target weights t. For a region B, t = 1_B / |B| gives U_B.

All functions take a single image: kappa (1, n, H, W), evidence (1, H, W, C) and
u (k, H, W).
"""
import torch
from torch.nn import functional as F


def region_weights(mask, dtype=torch.float32):
    """Target weights t = 1_B / |B| of a region mask."""
    mask = mask.to(dtype)
    return mask / mask.sum()


def _probabilities(fuse, kappa, evidence, u, size):
    """Class probabilities per state, (k, C, h, w), resized bilinearly to `size`."""
    probs = fuse(kappa, evidence, u[None])[0].softmax(-1).permute(0, 3, 1, 2)
    if tuple(size) != tuple(probs.shape[-2:]):
        probs = F.interpolate(probs, tuple(size), mode='bilinear', align_corners=False)
    return probs


def output_uncertainty(fuse, kappa, evidence, u, target):
    """Output uncertainty U of the target.

    target: weights t at the token resolution or at any pixel resolution; the
    probabilities are resized bilinearly to its shape.
    """
    probs = _probabilities(fuse, kappa, evidence, u, target.shape)
    return (probs.var(0, unbiased=False).sum(0) * target).sum()


def allocate(fuse, kappa, evidence, u, target, nodes=32):
    """Signed contribution c_j of every input cell to the output uncertainty U.

    Writing d_h = u_h - u_mean and r_h = t (p_h - p_mean), U equals
    (1/k) sum_h <r_h, p(u_h) - p(u_mean)>. Each term is the integral of its
    gradient along the straight path from u_mean to u_h, which splits it over
    the cells:

        c_j = (1/k) sum_h d_hj * integral_0^1 d<r_h, p>/du_j (u_mean + alpha d_h) d alpha.

    The integral is evaluated with the midpoint rule on `nodes` points, so
    sum_j c_j = U up to the quadrature error. A positive c_j adds to U, a
    negative c_j cancels part of it.

    Returns (c, U): the (H, W) contribution map and the scalar U.
    """
    states = u.shape[0]
    with torch.no_grad():
        probs = _probabilities(fuse, kappa, evidence, u, target.shape)
        deviation = probs - probs.mean(0)
        weighted = deviation * target
        uncertainty = (weighted * deviation).sum() / states
        mean_u = u.mean(0)
    alphas = (torch.arange(nodes, dtype=u.dtype, device=u.device) + 0.5) / nodes
    contributions = torch.zeros_like(mean_u)
    for h in range(states):
        step = u[h] - mean_u
        path = (mean_u[None] + alphas[:, None, None] * step[None]).requires_grad_(True)
        along = _probabilities(fuse, kappa, evidence, path, target.shape)
        grad, = torch.autograd.grad((along * weighted[h][None]).sum(), path)
        contributions += step * grad.mean(0)
    return contributions / states, uncertainty


def sensitivity(fuse, kappa, evidence, u_mean):
    """Closed-form sensitivity of the fused logits to the input, g_ij = a_ij (e_j - z_i).

    u_mean: (H, W). Returns a dict with
        g:  (C, n, H, W), dz_i/du_j for window cell j of token i,
        a:  (n, H, W) fusion weights,  a0: (H, W) prior weight,
        z:  (C, H, W) fused logits,    e:  (C, n, H, W) evidence of the window cells.
    The sensitivities of a token sum to a_i0 z_i: with a prior anchor a common
    shift of the whole window changes the output, without one it cancels.
    """
    a, a0 = fuse.weights(kappa, u_mean[None, None])
    a, a0 = a[0, 0], a0[0, 0]
    e = fuse.unfold(evidence.permute(0, 3, 1, 2))[0]
    z = (a[None] * e).sum(1)
    return {'g': a[None] * (e - z[:, None]), 'a': a, 'a0': a0, 'z': z, 'e': e}


def softmax_jacobian(probs, v, dim):
    """Apply the softmax Jacobian J = diag(p) - p p^T to v along the class axis `dim`."""
    return probs * (v - (probs * v).sum(dim, keepdim=True))


def first_order_uncertainty(fuse, kappa, evidence, u, target=None, diagonal=False):
    """First-order estimate of U on the token grid.

    With d_h = u_h - u_mean and J_i the softmax Jacobian at the mean state,

        U ~= sum_i t_i E_h |J_i sum_j g_ij d_hj|^2
           = sum_i t_i sum_{j,k} <J_i g_ij, J_i g_ik> Cov_h(u_j, u_k).

    diagonal=True keeps only the j = k terms, i.e. it treats the input cells as
    uncorrelated. target: (H, W) weights on the token grid (default: all ones).
    """
    mean_u = u.mean(0)
    s = sensitivity(fuse, kappa, evidence, mean_u)
    probs = s['z'].softmax(0)
    d_window = fuse.unfold((u - mean_u)[:, None])[:, 0]
    if diagonal:
        jg = softmax_jacobian(probs[:, None], s['g'], dim=0)
        per_token = (jg.square().sum(0) * d_window.square().mean(0)).sum(0)
    else:
        dz = torch.einsum('cmij,kmij->kcij', s['g'], d_window)
        per_token = softmax_jacobian(probs[None], dz, dim=1).square().sum(1).mean(0)
    return per_token.sum() if target is None else (per_token * target).sum()
