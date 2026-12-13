"""Reliability-weighted local evidence fusion with a prior anchor (Eq. 1)."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def log_reliability(clarity, eps=0.02):
    """Map a clarity score S in [0, 1] to the log-reliability u = log(S + eps)."""
    return (clarity + eps).log()


class PriorRelFuse(nn.Module):
    """Fuse per-cell class evidence over a local window, weighted by input reliability.

    For a token i and the cells j of its (2r+1) x (2r+1) window N(i),

        w_ij = exp(kappa_ij + u_j),      D_i  = lambda_0 + sum_{m in N(i)} w_im,
        a_ij = w_ij / D_i,               a_i0 = lambda_0 / D_i,
        z_i  = sum_{j in N(i)} a_ij e_j.

    e_j is the class evidence (logits) of cell j, u_j = log(S_j + eps) its
    log-reliability, and kappa_ij a learned compatibility between the features of
    i and j. The prior anchor carries no evidence (e_0 = 0), so weight that the
    window does not claim moves to a_i0.

    Shapes: N images, k input states, an H x W token grid, n = (2r+1)^2 window
    cells and C classes. Window index m and token i address the cell j = i + offset(m).

    Args:
        dim: feature dimension of the tokens.
        key_dim: dimension of the query/key projections.
        radius: window radius r.
        self_bias: initial bias of the centre cell (the token itself).
        prior: prior mass lambda_0 >= 0. Zero removes the anchor.
        learn_prior: make log(lambda_0) a trainable parameter.
        kernel: 'dot' (scaled dot product) or 'cosine' (bounded by the temperature).
        temperature: scale of the cosine kernel.
    """

    def __init__(self, dim=384, key_dim=64, radius=3, self_bias=1.0, prior=1.0,
                 learn_prior=False, kernel='dot', temperature=4.0):
        super().__init__()
        if kernel not in ('dot', 'cosine'):
            raise ValueError(f"kernel must be 'dot' or 'cosine', got {kernel!r}")
        if prior < 0:
            raise ValueError('prior must be non-negative')
        self.radius = radius
        self.key_dim = key_dim
        self.kernel = kernel
        self.temperature = temperature
        self.norm = nn.LayerNorm(dim)
        self.query = nn.Linear(dim, key_dim)
        self.key = nn.Linear(dim, key_dim)
        bias = torch.zeros(self.window_cells)
        bias[self.window_cells // 2] = self_bias
        self.offset_bias = nn.Parameter(bias)
        log_prior = torch.tensor(math.log(prior) if prior > 0 else float('-inf'))
        if learn_prior:
            if prior == 0:
                raise ValueError('a learned prior needs a positive initial value')
            self.log_prior = nn.Parameter(log_prior)
        else:
            self.register_buffer('log_prior', log_prior)

    @property
    def window_size(self):
        return 2 * self.radius + 1

    @property
    def window_cells(self):
        return self.window_size ** 2

    def unfold(self, x):
        """Gather each token's window: (M, C, H, W) -> (M, C, n, H, W), zero outside the grid."""
        m, channels, height, width = x.shape
        windows = F.unfold(x, self.window_size, padding=self.radius)
        return windows.reshape(m, channels, self.window_cells, height, width)

    def compatibility(self, tokens):
        """Compatibility kappa of every token with its window cells.

        tokens: (N, H, W, dim). Returns (N, n, H, W), -inf for cells outside the grid.
        """
        n_img, height, width, _ = tokens.shape
        x = self.norm(tokens)
        query, key = self.query(x), self.key(x)
        if self.kernel == 'cosine':
            query, key = F.normalize(query, dim=-1), F.normalize(key, dim=-1)
            scale = self.temperature
        else:
            scale = 1.0 / math.sqrt(self.key_dim)
        key = self.unfold(key.permute(0, 3, 1, 2))
        kappa = torch.einsum('nijc,ncmij->nmij', query, key) * scale
        kappa = kappa + self.offset_bias[None, :, None, None]
        ones = torch.ones(1, 1, height, width, device=tokens.device, dtype=tokens.dtype)
        inside = self.unfold(ones)[:, 0] > 0.5
        return kappa.masked_fill(~inside, float('-inf'))

    def weights(self, kappa, u):
        """Fusion weights of the window cells and of the prior anchor.

        kappa: (N, n, H, W), u: (N, k, H, W).
        Returns a: (N, k, n, H, W) and a0: (N, k, H, W), with sum_m a + a0 = 1.
        """
        n_img, states, height, width = u.shape
        u_window = self.unfold(u.reshape(n_img * states, 1, height, width))
        logits = kappa[:, None] + u_window.reshape(n_img, states, -1, height, width)
        prior = self.log_prior.to(logits.dtype).expand(n_img, states, 1, height, width)
        probs = torch.cat([logits, prior], dim=2).softmax(dim=2)
        return probs[:, :, :-1], probs[:, :, -1]

    def forward(self, kappa, evidence, u):
        """Fused logits z for every input state.

        kappa: (N, n, H, W), evidence: (N, H, W, C), u: (N, k, H, W).
        Returns (N, k, H, W, C).
        """
        a, _ = self.weights(kappa, u)
        e_window = self.unfold(evidence.permute(0, 3, 1, 2))
        return torch.einsum('nkmij,ncmij->nkijc', a, e_window)
