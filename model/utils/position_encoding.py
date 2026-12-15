import math
import torch
from torch import nn

from ..backbone.dinov3.layers.attention import rope_apply

class RoPE2D(nn.Module):
    """
    DINOv3's rotary position encoding (backbone/dinov3/layers/rope_position_encoding.py) for the EST and the coarse
    transformer. Positions are patch centres normalized to [-1, 1], so the encoding does not depend on the input size.
    In training the coordinates can be shifted, jittered and rescaled (one draw per call, shared by the query and key grids).
    """

    def __init__(self, d_model, nhead, base=100.0, min_period=None, max_period=None, normalize_coords='separate',
                 shift_coords=None, jitter_coords=None, rescale_coords=None):
        """
        Args:
            base: periods base^(2k / (D_head / 2)) as DINOv3, or
            min_period, max_period: log-spaced periods between them
        """
        super().__init__()
        assert d_model % (4 * nhead) == 0
        assert (base is None) != (min_period is None or max_period is None), 'give BASE, or MIN_PERIOD and MAX_PERIOD'
        assert normalize_coords in ('separate', 'max', 'min')
        self.nhead = nhead
        self.d_head = d_model // nhead
        self.normalize_coords = normalize_coords
        self.shift_coords, self.jitter_coords, self.rescale_coords = shift_coords, jitter_coords, rescale_coords
        n = self.d_head // 4
        if base is not None:
            periods = base ** (2 * torch.arange(n, dtype=torch.float32) / (self.d_head // 2))
        else:
            periods = min_period * (max_period / min_period) ** torch.linspace(0, 1, n)
        self.register_buffer('periods', periods)  # [D_head // 4], saved with the weights

    @staticmethod
    def auto_periods(grid_hw, normalize_coords='separate', rescale_coords=None):
        """
        (min_period, max_period) for a training grid of grid_hw (h, w) tokens:
            min period = 4 x the coarsest token spacing seen in training (rescale included)
            max period = 20 x the largest offset seen in training
        For the 25 x 45 grid of 350 x 630 ('separate', rescale 2) this gives 0.64 and 80.
        """
        h, w = grid_hw
        r = rescale_coords or 1.0
        sh, sw = {'separate': (h, w), 'max': (max(h, w),) * 2, 'min': (min(h, w),) * 2}[normalize_coords]
        spacing = 2 * r * max(1 / sh, 1 / sw)
        extent = 2 * r * max(h / sh, w / sw)
        return 4 * spacing, 20 * extent

    def grid_coords(self, h, w):
        """[h * w, 2] (y, x) patch centres of an h x w grid in [-1, 1]"""
        dd = dict(device=self.periods.device, dtype=torch.float32)
        sh, sw = {'separate': (h, w), 'max': (max(h, w),) * 2, 'min': (min(h, w),) * 2}[self.normalize_coords]
        ch, cw = torch.arange(0.5, h, **dd) / sh, torch.arange(0.5, w, **dd) / sw
        return 2.0 * torch.stack(torch.meshgrid(ch, cw, indexing='ij'), dim=-1).flatten(0, 1) - 1.0

    def forward(self, *shapes):
        """
        Args:
            shapes: (h, w) of each grid, e.g. the query and key grids
        Returns:
            [(sin, cos)] of each grid, [h * w, D_head] in float32
        """
        if not self.training:  # no augmentation: cache the last grids
            key = (tuple(tuple(int(n) for n in hw) for hw in shapes), self.periods.data_ptr(), self.periods._version)
            if getattr(self, '_eval_cache', (None,))[0] != key:
                self._eval_cache = (key, self._sincos(shapes))
            return self._eval_cache[1]
        return self._sincos(shapes)

    def _sincos(self, shapes):
        coords = [self.grid_coords(h, w) for h, w in shapes]
        if self.training:
            dd = dict(device=self.periods.device, dtype=torch.float32)
            if self.shift_coords:
                shift = torch.empty(2, **dd).uniform_(-self.shift_coords, self.shift_coords)
                coords = [c + shift for c in coords]
            if self.jitter_coords:
                jitter = torch.empty(2, **dd).uniform_(-math.log(self.jitter_coords), math.log(self.jitter_coords)).exp()
                coords = [c * jitter for c in coords]
            if self.rescale_coords:
                rescale = torch.empty(1, **dd).uniform_(-math.log(self.rescale_coords), math.log(self.rescale_coords)).exp()
                coords = [c * rescale for c in coords]
        out = []
        for c in coords:
            angles = (2 * math.pi * c[:, :, None] / self.periods).flatten(1, 2).tile(2)  # [hw, D_head]
            out.append((torch.sin(angles), torch.cos(angles)))
        return out

    def rotate(self, x, sincos):
        """
        Args:
            x: [N, L, nhead * D_head]
            sincos: (sin, cos) [L, D_head]
        """
        N, L, C = x.shape
        sin, cos = sincos
        out = rope_apply(x.float().reshape(N, L, self.nhead, self.d_head), sin[:, None], cos[:, None])
        return out.reshape(N, L, C).to(x.dtype)


class RoPE1d(nn.Module):
    """
    This is a sinusoidal position encoding that generalized to 1-dimensional sequence
    """

    def __init__(self, d_model, seq_len=8, npe=[8,8], ropefp16=True):
        """
        Args:
            seq_len = 8 during training
        """
        super().__init__()

        i_position = torch.arange(seq_len).float().unsqueeze(1) # [H, 1]

        
        assert npe is not None
        train_len, test_len = npe[0], npe[1] # train_res_H, train_res_W, test_res_H, test_res_W
        i_position = i_position * train_len / test_len
        
        
        # frequencies
        theta = 1.0 / (10000 ** (torch.arange(0, d_model, 2).float() / d_model))
        
        # positions [seq_len, dim/2]

        angles = i_position * theta.unsqueeze(0)   # [seq_len, d/2]

        if ropefp16:
            cos, sin = angles.cos().half(), angles.sin().half()
        else:
            cos, sin = angles.cos(), angles.sin()

        self.register_buffer('sin', sin.unsqueeze(0), persistent=False)  # [1, seq_len, C//2]
        self.register_buffer('cos', cos.unsqueeze(0), persistent=False)  # [1, seq_len, C//2]        

    def forward(self, x):
        """
        Args:
            x: [N, L, C]
        """

        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x1 * self.cos - x2 * self.sin, x2 * self.cos + x1 * self.sin], dim=-1).flatten(-2, -1)
