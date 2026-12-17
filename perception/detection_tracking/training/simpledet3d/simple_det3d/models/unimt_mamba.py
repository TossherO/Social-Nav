"""UniMT window serialization and bidirectional selective state spaces in PyTorch."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def selective_scan(a, b):
    """Solve h[t] = a[t] * h[t-1] + b[t] from zero, along dimension 1.

    Compose adjacent affine transitions, solve the odd indices recursively,
    then recover the even indices. Avoid division by small cumulative decays.
    """
    length = a.shape[1]
    if length <= 1:
        return b
    right = a[:, 1::2]
    odd = selective_scan(right * a[:, :-1:2], right * b[:, :-1:2] + b[:, 1::2])
    rest = a[:, 2::2] * odd[:, :(length - 1) // 2] + b[:, 2::2]
    even = torch.cat((b[:, :1], rest), 1)
    pairs = torch.stack((even[:, :length // 2], odd), 2).flatten(1, 2)
    return torch.cat((pairs, even[:, -1:]), 1) if length % 2 else pairs


class SelectiveSSM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        inner = cfg.EXPAND * cfg.CHANNELS
        self.rank = math.ceil(cfg.CHANNELS / 16)
        self.state_dim = cfg.STATE_DIM
        self.conv = nn.Conv1d(inner, inner, cfg.CONV_WIDTH, groups=inner, padding=cfg.CONV_WIDTH - 1)
        self.project = nn.Linear(inner, self.rank + 2 * self.state_dim, bias=False)
        self.dt = nn.Linear(self.rank, inner)
        nn.init.uniform_(self.dt.weight, -self.rank ** -.5, self.rank ** -.5)
        with torch.no_grad():
            step = torch.empty(inner).uniform_(math.log(.001), math.log(.1)).exp()
            self.dt.bias.copy_(step.expm1().log())
        self.A_log = nn.Parameter(torch.arange(1, self.state_dim + 1).float().log().repeat(inner, 1))
        self.D = nn.Parameter(torch.ones(inner))

    def forward(self, x):
        u = F.silu(self.conv(x.transpose(1, 2))[..., :x.size(1)]).transpose(1, 2)
        dt, write, read = self.project(u).split((self.rank, self.state_dim, self.state_dim), -1)
        dt = F.softplus(self.dt(dt).float())
        decay = torch.exp(-dt[..., None] * self.A_log.float().exp())
        state = selective_scan(decay, (dt * u)[..., None] * write[:, :, None])
        return ((state * read[:, :, None]).sum(-1) + self.D * u).to(x.dtype)


class BiMamba(nn.Module):
    """Independent causal filters and state parameters, shared projections and gate."""
    def __init__(self, cfg):
        super().__init__()
        c = cfg.CHANNELS
        self.in_proj = nn.Linear(c, 2 * cfg.EXPAND * c, bias=False)
        self.forward_ssm = SelectiveSSM(cfg)
        self.reverse_ssm = SelectiveSSM(cfg)
        self.out_proj = nn.Linear(cfg.EXPAND * c, c, bias=False)
        self.norm = nn.LayerNorm(c)
        self.drop_path = cfg.DROP_PATH

    def _mix(self, x):
        u, gate = self.in_proj(x).chunk(2, -1)
        y = self.forward_ssm(u) + self.reverse_ssm(u.flip(1)).flip(1)
        return self.norm(self.out_proj(y * F.silu(gate)))

    def forward(self, x):
        # Bound temporary FP32 state storage without splitting a sequence.
        chunks = x.split(max(1, 2048 // x.size(1)))
        if self.training and torch.is_grad_enabled():
            update = torch.cat([checkpoint(self._mix, part, use_reentrant=False, preserve_rng_state=False)
                                for part in chunks])
        else:
            update = torch.cat([self._mix(part) for part in chunks])
        if self.training and self.drop_path:
            update = update * F.dropout(x.new_ones(len(x), 1, 1), self.drop_path)
        return x + update


def group_indices(coords, shape, window, group, shift):
    """Order (batch,z,y,x) tokens by window then local position. Never pad across samples."""
    batch = coords[:, 0]
    counts = torch.bincount(batch)
    padded = (counts + group - 1) // group * group
    starts = counts.cumsum(0) - counts
    padded_starts = padded.cumsum(0) - padded
    sample = torch.arange(len(counts), device=batch.device).repeat_interleave(padded)
    local = torch.arange(len(sample), device=batch.device) - padded_starts[sample]
    # Complete a short last group from the preceding group or repeat a small sample.
    count = counts[sample]
    local = torch.where(local < count, local, (local - group * (count >= group)) % count)
    gather = starts[sample] + local
    offset = (padded_starts - starts)[batch]

    xyz = coords[:, [3, 2, 1]]
    size = coords.new_tensor(window)
    shifted = xyz + (size // 2 if shift else 0)
    cells, inside = shifted // size, shifted % size
    for axes in ((0, 1, 2), (1, 0, 2)):
        key = batch
        for axis in axes:
            key = key * (math.ceil(shape[2 - axis] / window[axis]) + 1) + cells[:, axis]
        for axis in axes:
            key = key * window[axis] + inside[:, axis]
        order = key.argsort(stable=True)
        restore = order.argsort() + offset
        yield order[gather].view(-1, group), restore


class WindowLayer(nn.Module):
    def __init__(self, cfg, window, group, shifted):
        super().__init__()
        self.window, self.group, self.shifted = window, group, shifted
        self.scans = nn.ModuleList([BiMamba(cfg), BiMamba(cfg)])

    def forward(self, x, coords, shape, position=None):
        if not len(x):
            return x
        indices = group_indices(coords, shape, self.window, self.group, self.shifted)
        for scan, (groups, restore) in zip(self.scans, indices):
            inputs = x if position is None else x + position
            x = scan(inputs[groups]).flatten(0, 1)[restore]
        return x
