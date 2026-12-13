"""How the mean reliability of a cell modulates the uncertainty that other cells carry (Eq. 3).

Over the input states h the log-reliability is u_j = u_mean_j + d_hj. To first
order the fused logit moves by dz_i = sum_j g_ij d_hj, and the uncertainty of
token i is V_i = E_h |J_i dz_i|^2 with J_i the softmax Jacobian at the mean state.

Every cell plays two roles:

    carrier    C_j = sum_i t_i E_h <J_i g_ij d_hj, J_i dz_i>,   sum_j C_j = sum_i t_i V_i,
    modulator  M_j = dU / du_mean_j.

C_j is the variance that the fluctuation of cell j carries to the output. M_j
is the change of the output uncertainty when the mean reliability of cell j is
raised, with its fluctuation unchanged. A clear, stable cell has a small
fluctuation and so carries little, but it can still modulate strongly.

All functions take a single image: kappa (1, n, H, W), evidence (1, H, W, C)
and u (k, H, W). Targets are weights on the token grid.
"""
import torch
from torch.nn import functional as F

from .attribution import sensitivity, softmax_jacobian


def _fold(pairs, fuse):
    """Sum an (n, H, W) quantity over (window cell m, token i) onto the cells j = i + offset(m)."""
    n, height, width = pairs.shape
    return F.fold(pairs.reshape(1, n, height * width), (height, width), fuse.window_size,
                  padding=fuse.radius)[0, 0]


def pair_law(fuse, kappa, evidence, u_mean):
    """Closed-form effect of the weight of cell j on the channel from cell k to token i.

    For j != k,

        d|g_ik|^2 / d log w_ij = -2 a_ij a_ik^2 |e_k - z_i|^2 (1 + chi_ijk),
        chi_ijk = <e_k - z_i, e_j - z_i> / |e_k - z_i|^2,

    so the sign changes at chi_ijk = -1: evidence that agrees with the channel
    (chi > -1) dilutes it, evidence that conflicts with it (chi < -1)
    concentrates it. For j = k the derivative is 2 a_ik^2 (1 - 2 a_ik) |e_k - z_i|^2.

    u_mean: (H, W). Returns a dict with
        slope: (n, n, H, W), indexed [j, k, token], the derivative above,
        chi:   (n, n, H, W), the alignment chi_ijk (the diagonal j = k holds 1).
    """
    s = sensitivity(fuse, kappa, evidence, u_mean)
    a = s['a']
    diff = s['e'] - s['z'][:, None]
    norm2 = diff.square().sum(0)
    inner = torch.einsum('cjhw,ckhw->jkhw', diff, diff)
    chi = inner / norm2[None].clamp_min(torch.finfo(a.dtype).tiny)
    slope = -2 * a[:, None] * a[None].square() * (norm2[None] + inner)
    own = 2 * a.square() * (1 - 2 * a) * norm2
    index = torch.arange(a.shape[0], device=a.device)
    slope[index, index] = own
    return {'slope': slope, 'chi': chi}


def modulation(fuse, kappa, evidence, u, target=None):
    """Carrier and modulator maps of every input cell, with the closed-form law for the modulator.

    The law has two terms. Raising the mean reliability of cell j
      * re-weights the channels of every token i that sees j,
            -2 a_ij (V_i + E_h[(r_i - d_hj) <J_i (e_j - z_i), J_i dz_i>]),   r_i = sum_k a_ik d_hk,
        which is the image-level form of the pair law, and
      * moves the mean fused logit of i by g_ij, which changes the confidence J_i,
            <g_ij, dV_i / dz_mean_i>.
    Their sum over the tokens i equals the derivative of the first-order uncertainty.

    target: (H, W) weights t of the tokens whose uncertainty is read (default: all ones).

    Returns a dict of (H, W) maps over the cells j,
        exact:        M_j by automatic differentiation of the exact U,
        linearised:   M_j by automatic differentiation of the first-order U,
        law:          the two-term law,
        weight_term:  its first term alone,
        carrier:      C_j,
        mean_u, var_u: mean and variance of u_j over the states,
    and the scalars
        uncertainty:              the exact U,
        first_order_uncertainty:  sum_i t_i V_i.
    """
    states, height, width = u.shape
    if target is None:
        target = torch.ones(height, width, dtype=u.dtype, device=u.device)
    target = target.to(u.dtype)
    mean_u = u.mean(0)
    deviation = u - mean_u

    shift = torch.zeros(height, width, dtype=u.dtype, device=u.device, requires_grad=True)
    with torch.enable_grad():
        probs = fuse(kappa, evidence, (u + shift)[None])[0].softmax(-1)
        uncertainty = (probs.var(0, unbiased=False).sum(-1) * target).sum()
        exact, = torch.autograd.grad(uncertainty, shift)

    d_window = fuse.unfold(deviation[:, None])[:, 0]
    shift = torch.zeros_like(shift, requires_grad=True)
    with torch.enable_grad():
        s = sensitivity(fuse, kappa, evidence, mean_u + shift)
        p_mean = s['z'].softmax(0)
        dz = torch.einsum('cmij,kmij->kcij', s['g'], d_window)
        per_token = softmax_jacobian(p_mean[None], dz, dim=1).square().sum(1).mean(0)
        first_order = (per_token * target).sum()
        linearised, = torch.autograd.grad(first_order, shift)

    with torch.no_grad():
        a, g = s['a'].detach(), s['g'].detach()
        p_mean, dz = p_mean.detach(), dz.detach()
        diff = (s['e'] - s['z'][:, None]).detach()
        j_dz = softmax_jacobian(p_mean[None], dz, dim=1)
        j_diff = softmax_jacobian(p_mean[:, None], diff, dim=0)
        per_token = j_dz.square().sum(1).mean(0)
        r = (a[None] * d_window).sum(1)
        inner = torch.einsum('cmij,kcij->kmij', j_diff, j_dz)
        cross = ((r[:, None] - d_window) * inner).mean(0)
        weight_term = _fold(-2 * a * (per_token[None] + cross) * target[None], fuse)

        j_g = softmax_jacobian(p_mean[:, None], g, dim=0)
        p_dz = (p_mean[None] * dz).sum(1, keepdim=True)
        grad_z = 2 * ((j_dz * (dz - p_dz)).mean(0)
                      - ((j_dz * p_mean[None]).sum(1, keepdim=True) * dz).mean(0))
        confidence_term = _fold((j_g * grad_z[:, None]).sum(0) * target[None], fuse)

        carrier = _fold((a[None] * d_window * inner).mean(0) * target[None], fuse)

    return {
        'exact': exact.detach(),
        'linearised': linearised.detach(),
        'law': weight_term + confidence_term,
        'weight_term': weight_term,
        'carrier': carrier,
        'mean_u': mean_u,
        'var_u': u.var(0, unbiased=False),
        'uncertainty': uncertainty.detach(),
        'first_order_uncertainty': (per_token * target).sum(),
    }


def cell_roles(mean_u, var_u):
    """Boolean masks of clear and ambiguous cells within one image.

    clear:     mean_u at or above its median and var_u at or below its 25th percentile,
    ambiguous: var_u at or above its 75th percentile.
    """
    clear = (mean_u >= mean_u.median()) & (var_u <= var_u.quantile(0.25))
    ambiguous = var_u >= var_u.quantile(0.75)
    return clear, ambiguous


def share(values, mask):
    """Share of the total absolute value of a map that falls on the masked cells."""
    return values[mask].abs().sum() / values.abs().sum().clamp_min(torch.finfo(values.dtype).tiny)
