"""Conditional diffusion for partially scanned DNA, shared by the tutorials.

The smart-scanning and top-band tutorials condition a diffusion model on
the part of an AFM image that has been scanned and let it draw the rest
of the molecule. This module holds what both share: the network, the
conditioning, the EDM training loss and sampler, and the filter that
accepts a drawn configuration only if it traces to a single closed
molecule.

The model works on a square canvas. Its state has two channels, the
height (``height_nm / height_scale_nm - 1``) and a signed distance
function (SDF) of the DNA mask; the condition has four channels:
measured height, observation mask, in-scan flag (``box``) and a row-wise
linear interpolation of the measured heights.

Key Features
------------
- **Conditional U-Net**

    A residual U-Net with attention at the bottleneck that denoises the
    (height, SDF) state given the noise level and the condition.

- **EDM objective and sampler**

    The training loss and the deterministic second-order sampler of
    Karras et al. (2022), with the measured pixels pinned to their
    observed values at every step.

- **Single-closed-molecule filter**

    A re-implementation of TopoStats' skeletonisation, crossing
    (NodeStats) and ordered-tracing logic for binary masks, which counts
    the molecules in a configuration and checks that each is closed.

Module Structure
----------------
Classes:

- `TimeEmbedding`: Sinusoidal embedding of the noise level.

- `ResidualBlock`: Two convolutions with a noise-conditioned scale and
  shift.

- `SpatialAttention`: Multi-head self-attention over all positions.

- `ConditionalUNet`: The denoising network.

Functions:

- `count_parameters(model) -> int`

    Number of trainable parameters.

- `load_diffusion_model(path, device) -> tuple[ConditionalUNet, dict]`

    Network with the EMA weights of a checkpoint.

- `interpolate_rows(height, mask, box, method) -> torch.Tensor`,
  `condition_from_observations(sparse_height, mask, box)`,
  `project_state(x, condition)`, `pchip_interpolation(condition)`

    Conditioning and the interpolation baselines.

- `edm_denoise(model, state, condition, sigma, config, clip)`,
  `loss_diffusion(model, target, condition, config, generator)`,
  `loss_regression(model, target, truth, condition)`,
  `sample_diffusion(model, condition, config, samples, ...)`

    EDM denoiser, training losses and sampler.

- `otsu_threshold(values) -> float`

    Otsu threshold of a sample of heights.

- `trace_molecules(mask, config) -> dict`,
  `passes_molecule_filter(mask, config) -> tuple[bool, dict]`,
  `passes_cropped(mask, config) -> bool`,
  `plot_trace(mask, result, ax, title)`, `demo_masks(size, width)`

    The molecule filter, with its building blocks (`neighbour_count`,
    `prune_spurs`, `prepare_skeleton`, `find_nodes`, `order_segment`,
    `pair_branches`, ...).

Attributes:

- `DIFFUSION_CONFIG`: dict[str, Any]

    Default network, noise-schedule and sampler settings.

- `FILTER_CONFIG`: dict[str, Any]

    Default settings of the molecule filter (one closed molecule).

Examples
--------
>>> import numpy as np
>>> import dna_diffusion_helpers as diff

A ring passes the filter, a broken ring does not:

>>> masks = diff.demo_masks()
>>> diff.passes_molecule_filter(masks["ring (1)"])[0]
True
>>> diff.passes_molecule_filter(masks["broken ring (open)"])[0]
False

"""

from __future__ import annotations

import math
from collections.abc import Iterator
from itertools import combinations, product
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator
from skimage.filters import threshold_otsu
from skimage.morphology import skeletonize
from torch import nn
from torch.nn import functional as F

DIFFUSION_CONFIG = dict(
    resolution=128,
    base_channels=32,
    channel_mults=[1, 2, 3, 4],
    time_dim=128,
    sigma_data=0.5,
    sigma_min=0.002,
    sigma_max=40.0,
    rho=7.0,
    log_sigma_mean=-1.2,
    log_sigma_std=1.2,
    sdf_scale_px=4.0,
    height_scale_nm=2.5,
    box_margin_native_px=16,
    batch_size=12,
    train_steps=8000,
    regression_steps=8000,
    learning_rate=2e-4,
    seed=260918,
    sample_steps=24,
    test_samples=16,
    calibration_samples=16,
)

FILTER_CONFIG = dict(
    # Connected mask blobs smaller than this are noise.
    min_component_px=8,
    # Pin-holes up to this area are filled before skeletonizing.
    max_hole_px=6,
    # Spur length removed; None = 1 x strand width (min 3 px). Short:
    # pruning a long spur would turn an open chain into a closed one.
    prune_length=None,
    # Junctions joined into one crossing; None = 1.5 x strand width.
    node_joining_length=None,
    # Odd-branch crossings joined; None = width / sin(angle / 2).
    node_extend_dist=None,
    # Shallowest crossing (degrees) the automatic extension must bridge.
    min_crossing_angle=30,
    # Pixels used to measure each branch direction (< l_p / 2).
    branch_pairing_length=10,
    # A strand may not bend more than this inside a crossing; every
    # pairing that respects it is a plausible reading of the crossing.
    max_turn_deg=60,
    # Pairings within this cost of the best are also plausible readings.
    ambiguity_margin=0.3,
    # More plausible readings than this: reject (too ambiguous to check).
    max_readings=256,
    # A configuration passes if 1 <= molecules <= max_molecules.
    max_molecules=1,
    # Every molecule must be a closed loop: no endpoints, no unpaired
    # branches, and the trace must return to its start. Counting
    # molecules alone does not test closure - an open chain is one
    # molecule - so this is what rejects broken or dangling draws.
    require_closed=True,
)

EIGHT = np.ones((3, 3), bool)


# ────────────────────────────────────────────────────────────────────────────
# Network
# ────────────────────────────────────────────────────────────────────────────


class TimeEmbedding(nn.Module):
    """Sinusoidal embedding of the (log-transformed) noise level.

    The noise level is expanded into sines and cosines of geometrically
    spaced frequencies and passed through a two-layer MLP.

    Parameters
    ----------
    dim: int
        Size of the embedding (even).

    Attributes
    ----------
    dim: int
        Size of the embedding.
    mlp: nn.Sequential
        The two-layer MLP applied to the sines and cosines.

    Methods
    -------
    `forward(t) -> torch.Tensor`
        Embedding of a batch of noise levels.

    Examples
    --------
    >>> import torch
    >>> import dna_diffusion_helpers as diff

    >>> embedding = diff.TimeEmbedding(16)
    >>> tuple(embedding(torch.zeros(3)).shape)
    (3, 16)

    """

    dim: int
    mlp: nn.Sequential

    def __init__(self: TimeEmbedding, dim: int) -> None:
        """Create the MLP.

        Parameters
        ----------
        dim: int
            Size of the embedding (even).

        """

        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim)
        )

    def forward(self: TimeEmbedding, t: torch.Tensor) -> torch.Tensor:
        """Embed a batch of noise levels.

        Parameters
        ----------
        t: torch.Tensor
            Noise levels of shape ``(B,)`` (``log(sigma) / 4``).

        Returns
        -------
        torch.Tensor
            Embeddings of shape ``(B, dim)``.

        Examples
        --------
        >>> import torch
        >>> import dna_diffusion_helpers as diff

        >>> tuple(diff.TimeEmbedding(8)(torch.ones(2)).shape)
        (2, 8)

        """

        freq = torch.exp(
            torch.arange(self.dim // 2, device=t.device)
            * (-math.log(10000) / (self.dim // 2 - 1))
        )
        angles = t[:, None] * freq[None]
        return self.mlp(torch.cat([angles.cos(), angles.sin()], 1))


class ResidualBlock(nn.Module):
    """GroupNorm, SiLU and convolution, twice, conditioned on the noise.

    The noise embedding sets a scale and shift applied after the second
    normalisation; the input is added back through a 1x1 convolution
    when the channel count changes, and the sum is divided by sqrt(2).

    Parameters
    ----------
    cin: int
        Input channels.
    cout: int
        Output channels.
    time_dim: int
        Size of the noise embedding.

    Attributes
    ----------
    norm1: nn.GroupNorm
        First normalisation.
    conv1: nn.Conv2d
        First 3x3 convolution.
    norm2: nn.GroupNorm
        Second normalisation.
    conv2: nn.Conv2d
        Second 3x3 convolution.
    time: nn.Linear
        Map from the noise embedding to scale and shift.
    skip: nn.Module
        Identity or 1x1 convolution.

    Methods
    -------
    `forward(x, t) -> torch.Tensor`
        Apply the block.

    Examples
    --------
    >>> import torch
    >>> import dna_diffusion_helpers as diff

    >>> block = diff.ResidualBlock(8, 16, 32)
    >>> out = block(torch.rand(2, 8, 12, 12), torch.rand(2, 32))
    >>> tuple(out.shape)
    (2, 16, 12, 12)

    """

    norm1: nn.GroupNorm
    conv1: nn.Conv2d
    norm2: nn.GroupNorm
    conv2: nn.Conv2d
    time: nn.Linear
    skip: nn.Module

    def __init__(
        self: ResidualBlock,
        cin: int,
        cout: int,
        time_dim: int,
    ) -> None:
        """Create the layers.

        Parameters
        ----------
        cin: int
            Input channels.
        cout: int
            Output channels.
        time_dim: int
            Size of the noise embedding.

        """

        super().__init__()
        self.norm1 = nn.GroupNorm(8, cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.time = nn.Linear(time_dim, cout * 2)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(
        self: ResidualBlock,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the block.

        Parameters
        ----------
        x: torch.Tensor
            Input of shape ``(B, cin, H, W)``.
        t: torch.Tensor
            Noise embedding of shape ``(B, time_dim)``.

        Returns
        -------
        torch.Tensor
            Output of shape ``(B, cout, H, W)``.

        Examples
        --------
        >>> import torch
        >>> import dna_diffusion_helpers as diff

        >>> block = diff.ResidualBlock(8, 8, 4)
        >>> tuple(block(torch.rand(1, 8, 6, 6), torch.rand(1, 4)).shape)
        (1, 8, 6, 6)

        """

        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.time(F.silu(t))[:, :, None, None].chunk(2, 1)
        h = self.conv2(F.silu(self.norm2(h) * (1 + scale) + shift))
        return (h + self.skip(x)) / math.sqrt(2)


class SpatialAttention(nn.Module):
    """Multi-head self-attention over all spatial positions.

    Used once, at the lowest resolution of the U-Net, so that distant
    parts of the molecule can inform each other.

    Parameters
    ----------
    channels: int
        Number of channels (divisible by ``heads`` and by 8).
    heads: int, optional
        Number of attention heads. Defaults to 4.

    Attributes
    ----------
    heads: int
        Number of attention heads.
    norm: nn.GroupNorm
        Normalisation before attention.
    qkv: nn.Conv2d
        Projection to queries, keys and values.
    proj: nn.Conv2d
        Output projection.

    Methods
    -------
    `forward(x) -> torch.Tensor`
        Apply attention with a residual connection.

    Examples
    --------
    >>> import torch
    >>> import dna_diffusion_helpers as diff

    >>> attention = diff.SpatialAttention(16)
    >>> tuple(attention(torch.rand(2, 16, 5, 5)).shape)
    (2, 16, 5, 5)

    """

    heads: int
    norm: nn.GroupNorm
    qkv: nn.Conv2d
    proj: nn.Conv2d

    def __init__(
        self: SpatialAttention,
        channels: int,
        heads: int = 4,
    ) -> None:
        """Create the layers.

        Parameters
        ----------
        channels: int
            Number of channels.
        heads: int, optional
            Number of attention heads. Defaults to 4.

        """

        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self: SpatialAttention, x: torch.Tensor) -> torch.Tensor:
        """Apply attention with a residual connection.

        Parameters
        ----------
        x: torch.Tensor
            Input of shape ``(B, C, H, W)``.

        Returns
        -------
        torch.Tensor
            Output of the same shape.

        Examples
        --------
        >>> import torch
        >>> import dna_diffusion_helpers as diff

        >>> x = torch.rand(1, 8, 4, 4)
        >>> tuple(diff.SpatialAttention(8, heads=2)(x).shape)
        (1, 8, 4, 4)

        """

        b, c, h, w = x.shape
        q, k, v = (
            self.qkv(self.norm(x))
            .reshape(b, 3, self.heads, c // self.heads, h * w)
            .unbind(1)
        )
        y = F.scaled_dot_product_attention(
            q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2)
        )
        y = y.transpose(-1, -2).reshape(b, c, h, w)
        return (x + self.proj(y)) / math.sqrt(2)


class ConditionalUNet(nn.Module):
    """Residual U-Net with attention, denoising (height, SDF) states.

    The network takes the 2-channel noisy state concatenated with the
    4-channel condition (measured height, observation mask, in-scan
    flag, linear baseline) and the noise level, and returns the denoised
    (height, SDF) pair. Each resolution level has two residual blocks;
    levels are joined by strided convolutions on the way down and by
    nearest-neighbour upsampling to the skip connection's size on the way
    up. The lowest level has attention between two residual blocks.

    Parameters
    ----------
    config: dict[str, Any] | None, optional
        Settings; missing keys are taken from ``DIFFUSION_CONFIG``.
        ``base_channels`` and ``channel_mults`` set the widths and
        ``time_dim`` the noise embedding. Defaults to `None`.

    Attributes
    ----------
    time: TimeEmbedding
        Noise embedding.
    stem: nn.Conv2d
        Input convolution (6 channels in).
    down: nn.ModuleList
        Residual blocks of the encoder levels.
    reduce: nn.ModuleList
        Strided convolutions between encoder levels.
    mid: nn.ModuleList
        Residual block, attention, residual block.
    up: nn.ModuleList
        Residual blocks of the decoder levels.
    expand: nn.ModuleList
        Convolutions after each upsampling.
    out: nn.Sequential
        Output head (2 channels).

    Methods
    -------
    `forward(state, condition, t) -> torch.Tensor`
        Denoised (height, SDF) prediction.

    Examples
    --------
    >>> import torch
    >>> import dna_diffusion_helpers as diff

    >>> net = diff.ConditionalUNet(dict(base_channels=8))
    >>> state, cond = torch.rand(1, 2, 32, 32), torch.rand(1, 4, 32, 32)
    >>> tuple(net(state, cond, torch.zeros(1)).shape)
    (1, 2, 32, 32)

    """

    time: TimeEmbedding
    stem: nn.Conv2d
    down: nn.ModuleList
    reduce: nn.ModuleList
    mid: nn.ModuleList
    up: nn.ModuleList
    expand: nn.ModuleList
    out: nn.Sequential

    def __init__(
        self: ConditionalUNet,
        config: dict[str, Any] | None = None,
    ) -> None:
        """Create the encoder, bottleneck and decoder.

        Parameters
        ----------
        config: dict[str, Any] | None, optional
            Settings; missing keys from ``DIFFUSION_CONFIG``. Defaults to
            `None`.

        """

        super().__init__()
        cfg = dict(DIFFUSION_CONFIG, **(config or {}))
        widths = [cfg["base_channels"] * m for m in cfg["channel_mults"]]
        td = cfg["time_dim"]
        self.time = TimeEmbedding(td)
        self.stem = nn.Conv2d(6, widths[0], 3, padding=1)
        self.down = nn.ModuleList()
        self.reduce = nn.ModuleList()
        for i, ch in enumerate(widths):
            self.down.append(
                nn.ModuleList(
                    [ResidualBlock(ch, ch, td), ResidualBlock(ch, ch, td)]
                )
            )
            if i < len(widths) - 1:
                self.reduce.append(
                    nn.Conv2d(ch, widths[i + 1], 3, stride=2, padding=1)
                )
        self.mid = nn.ModuleList(
            [
                ResidualBlock(widths[-1], widths[-1], td),
                SpatialAttention(widths[-1]),
                ResidualBlock(widths[-1], widths[-1], td),
            ]
        )
        self.up = nn.ModuleList()
        self.expand = nn.ModuleList()
        for i in range(len(widths) - 2, -1, -1):
            self.expand.append(
                nn.Conv2d(widths[i + 1], widths[i], 3, padding=1)
            )
            self.up.append(
                nn.ModuleList(
                    [
                        ResidualBlock(widths[i] * 2, widths[i], td),
                        ResidualBlock(widths[i], widths[i], td),
                    ]
                )
            )
        self.out = nn.Sequential(
            nn.GroupNorm(8, widths[0]),
            nn.SiLU(),
            nn.Conv2d(widths[0], 2, 3, padding=1),
        )

    def forward(
        self: ConditionalUNet,
        state: torch.Tensor,
        condition: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Predict the denoised (height, SDF) pair.

        Parameters
        ----------
        state: torch.Tensor
            Scaled noisy state of shape ``(B, 2, H, W)``.
        condition: torch.Tensor
            Condition of shape ``(B, 4, H, W)``.
        t: torch.Tensor
            Noise levels of shape ``(B,)`` (``log(sigma) / 4``).

        Returns
        -------
        torch.Tensor
            Network output of shape ``(B, 2, H, W)``.

        Examples
        --------
        >>> import torch
        >>> import dna_diffusion_helpers as diff

        >>> net = diff.ConditionalUNet(dict(base_channels=8))
        >>> x = net(torch.rand(2, 2, 16, 16), torch.rand(2, 4, 16, 16),
        ...         torch.zeros(2))
        >>> tuple(x.shape)
        (2, 2, 16, 16)

        """

        temb = self.time(t)
        h = self.stem(torch.cat([state, condition], 1))
        skip = []
        for i, blocks in enumerate(self.down):
            for block in blocks:
                h = block(h, temb)
            if i < len(self.reduce):
                skip.append(h)
                h = self.reduce[i](h)
        h = self.mid[0](h, temb)
        h = self.mid[1](h)
        h = self.mid[2](h, temb)
        for expand, blocks in zip(self.expand, self.up):
            h = expand(
                F.interpolate(h, size=skip[-1].shape[-2:], mode="nearest")
            )
            h = torch.cat([h, skip.pop()], 1)
            for block in blocks:
                h = block(h, temb)
        return self.out(h)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters of a network.

    Parameters
    ----------
    model: nn.Module
        The network.

    Returns
    -------
    int
        Number of trainable parameters.

    Examples
    --------
    >>> import torch
    >>> import dna_diffusion_helpers as diff

    >>> diff.count_parameters(torch.nn.Linear(4, 2))
    10

    """

    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def load_diffusion_model(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[ConditionalUNet, dict[str, Any]]:
    """Rebuild a `ConditionalUNet` from a checkpoint with its EMA weights.

    Accepts full training checkpoints (``model``, ``ema``, ``optimizer``,
    ``config``, ...) and inference-only files that hold ``ema`` and
    ``config``. The network is put in evaluation mode without gradients.

    Parameters
    ----------
    path: str | Path
        Checkpoint file.
    device: str | torch.device, optional
        Device for the network. Defaults to "cpu".

    Returns
    -------
    tuple[ConditionalUNet, dict[str, Any]]
        The network and the checkpoint without its weight dictionaries.

    Raises
    ------
    KeyError
        If the file holds no ``ema`` weights or no ``config``.

    Examples
    --------
    >>> import tempfile
    >>> import torch
    >>> import dna_diffusion_helpers as diff

    >>> net = diff.ConditionalUNet(dict(base_channels=8))
    >>> path = tempfile.mktemp(suffix=".pt")
    >>> torch.save(dict(ema=net.state_dict(),
    ...                 config=dict(base_channels=8), step=5), path)
    >>> model, info = diff.load_diffusion_model(path)
    >>> info["step"], model.training
    (5, False)

    """

    checkpoint = torch.load(
        Path(path), map_location=device, weights_only=False
    )
    for key in ("ema", "config"):
        if key not in checkpoint:
            raise KeyError(f"The checkpoint has no '{key}' entry: {path}")
    model = ConditionalUNet(checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["ema"])
    model.eval().requires_grad_(False)
    info = {
        k: v
        for k, v in checkpoint.items()
        if k not in ("ema", "model", "optimizer")
    }
    return model, info


# ────────────────────────────────────────────────────────────────────────────
# Conditioning
# ────────────────────────────────────────────────────────────────────────────


def interpolate_rows(
    height: torch.Tensor,
    mask: torch.Tensor,
    box: torch.Tensor,
    method: Literal["linear", "nearest"] = "linear",
) -> torch.Tensor:
    """Column-wise interpolation between observed rows, inside the box.

    Observed rows keep their measured values. Each hidden row takes the
    values of the nearest observed rows above and below (linear blend or
    nearest of the two); rows beyond the last observed row repeat it.
    Pixels outside the box are set to -1.

    Parameters
    ----------
    height: torch.Tensor
        Heights on the model scale, shape ``(B, 1, H, W)``.
    mask: torch.Tensor
        Observation mask (1 = measured), same shape.
    box: torch.Tensor
        In-scan flag (1 = pixel exists), same shape.
    method: "linear" | "nearest", optional
        Interpolation between the two neighbouring observed rows.
        Defaults to "linear".

    Returns
    -------
    torch.Tensor
        Interpolated heights, same shape.

    Raises
    ------
    ValueError
        If ``method`` is neither "linear" nor "nearest".

    Examples
    --------
    >>> import torch
    >>> import dna_diffusion_helpers as diff

    Rows 0 and 3 are observed; rows 1 and 2 are interpolated:

    >>> height = torch.zeros(1, 1, 4, 1)
    >>> height[0, 0, 3] = 3.0
    >>> mask = torch.zeros(1, 1, 4, 1)
    >>> mask[0, 0, [0, 3]] = 1
    >>> box = torch.ones(1, 1, 4, 1)
    >>> diff.interpolate_rows(height, mask, box).flatten().tolist()
    [0.0, 1.0, 2.0, 3.0]

    """

    b, c, h, w = height.shape
    # Acquired portions have constant x extent, so a row has either zero
    # or full box-width acquisition. Masked heights outside the box do
    # not enter the data.
    known = mask.amax(-1).squeeze(1) > 0.5
    r = torch.arange(h, device=height.device)[None].expand(b, -1)
    left = torch.cummax(
        torch.where(known, r, -torch.ones_like(r)), dim=1
    ).values
    right = torch.flip(
        torch.cummin(
            torch.flip(torch.where(known, r, torch.full_like(r, h)), [1]),
            dim=1,
        ).values,
        [1],
    )
    left = torch.where(left < 0, right, left).clamp(0, h - 1)
    right = torch.where(right >= h, left, right).clamp(0, h - 1)
    left_values = height.gather(2, left[:, None, :, None].expand(b, c, h, w))
    right_values = height.gather(
        2, right[:, None, :, None].expand(b, c, h, w)
    )
    frac = ((r - left) / (right - left).clamp_min(1))[:, None, :, None]
    if method == "nearest":
        frac = (frac > 0.5).float()
    elif method != "linear":
        raise ValueError("method must be linear or nearest")
    result = left_values * (1 - frac) + right_values * frac
    return box * (mask * height + (1 - mask) * result) - (1 - box)


def condition_from_observations(
    sparse_height: torch.Tensor,
    mask: torch.Tensor,
    box: torch.Tensor,
) -> torch.Tensor:
    """Build the 4-channel condition from the measured heights.

    Hidden heights are ignored (set to 0) before the linear row
    interpolation is computed, so nothing unobserved leaks into the
    condition.

    Parameters
    ----------
    sparse_height: torch.Tensor
        Heights on the model scale, shape ``(B, 1, H, W)``.
    mask: torch.Tensor
        Observation mask, same shape.
    box: torch.Tensor
        In-scan flag, same shape.

    Returns
    -------
    torch.Tensor
        Condition of shape ``(B, 4, H, W)``: measured height, mask, box
        and linear baseline.

    Examples
    --------
    >>> import torch
    >>> import dna_diffusion_helpers as diff

    >>> h = torch.rand(2, 1, 8, 8)
    >>> mask, box = torch.ones_like(h), torch.ones_like(h)
    >>> tuple(diff.condition_from_observations(h, mask, box).shape)
    (2, 4, 8, 8)

    """

    measured = torch.where(
        mask > 0.5, sparse_height, torch.zeros_like(sparse_height)
    )
    interp = interpolate_rows(measured, mask, box)
    return torch.cat([measured, mask, box, interp], dim=1)


def project_state(x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
    """Pin measured pixels to their values and blank pixels outside.

    Measured heights replace the state's height channel; outside the box
    both channels are set to -1 (no DNA, background height).

    Parameters
    ----------
    x: torch.Tensor
        State of shape ``(B, 2, H, W)``.
    condition: torch.Tensor
        Condition of shape ``(B, 4, H, W)``.

    Returns
    -------
    torch.Tensor
        Projected state, same shape as ``x``.

    Examples
    --------
    >>> import torch
    >>> import dna_diffusion_helpers as diff

    >>> cond = torch.zeros(1, 4, 2, 2)
    >>> cond[:, 0] = 0.7          # measured height
    >>> cond[:, 1, 0] = 1         # first row measured
    >>> cond[:, 2] = 1            # all pixels in the scan
    >>> out = diff.project_state(torch.full((1, 2, 2, 2), 0.2), cond)
    >>> [[round(v, 2) for v in row] for row in out[0, 0].tolist()]
    [[0.7, 0.7], [0.2, 0.2]]

    """

    height, mask, box = condition[:, :1], condition[:, 1:2], condition[:, 2:3]
    out_height = mask * height + (box - mask) * x[:, :1] - (1 - box)
    out_sdf = box * x[:, 1:2] - (1 - box)
    return torch.cat([out_height, out_sdf], 1)


def pchip_interpolation(condition: torch.Tensor) -> np.ndarray:
    """Column-wise PCHIP extrapolation of the observed heights.

    A baseline for the hidden part: every column inside the box is
    extended from its observed rows with monotone cubic (PCHIP)
    interpolation and extrapolation, clipped to the model range.

    Parameters
    ----------
    condition: torch.Tensor
        Condition of one case, shape ``(1, 4, H, W)``.

    Returns
    -------
    np.ndarray
        Heights on the model scale, shape ``(H, W)``; observed pixels
        keep their values, pixels outside the box are -1.

    Examples
    --------
    >>> import numpy as np
    >>> import torch
    >>> import dna_diffusion_helpers as diff

    >>> cond = torch.zeros(1, 4, 6, 3)
    >>> cond[0, 0, 3:] = torch.tensor([0.1, 0.2, 0.3])[:, None]
    >>> cond[0, 1, 3:] = 1
    >>> cond[0, 2] = 1
    >>> out = diff.pchip_interpolation(cond)
    >>> bool(np.allclose(out[3:, 0], [0.1, 0.2, 0.3]))
    True
    >>> round(float(out[0, 0]), 2)
    -0.2

    """

    c = condition.detach().float().cpu().numpy()[0]
    height, mask, box = c[0], c[1] > 0.5, c[2] > 0.5
    observed = np.flatnonzero(mask.any(1))
    rows = np.arange(len(height))
    output = np.full_like(height, -1)
    cols = np.flatnonzero(box.any(0))
    values = PchipInterpolator(
        observed, height[observed][:, cols], axis=0, extrapolate=True
    )(rows)
    output[:, cols] = np.clip(values, -1.2, 1.2)
    output[~box] = -1
    output[mask] = height[mask]
    return output


def otsu_threshold(values: np.ndarray) -> float:
    """Otsu threshold of a sample of heights.

    Parameters
    ----------
    values: np.ndarray
        Heights (any shape); non-finite values are ignored.

    Returns
    -------
    float
        The threshold, or NaN if fewer than two distinct values remain.

    Examples
    --------
    >>> import numpy as np
    >>> import dna_diffusion_helpers as diff

    >>> values = np.r_[np.zeros(50), np.full(50, 2.0)]
    >>> 0.0 < diff.otsu_threshold(values) < 2.0
    True
    >>> diff.otsu_threshold(np.ones(5))
    nan

    """

    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if values.size < 2 or np.ptp(values) == 0:
        return np.nan
    return float(threshold_otsu(values))


# ────────────────────────────────────────────────────────────────────────────
# EDM objective and sampler
# ────────────────────────────────────────────────────────────────────────────


def edm_denoise(
    model: nn.Module,
    state: torch.Tensor,
    condition: torch.Tensor,
    sigma: torch.Tensor,
    config: dict[str, Any],
    clip: bool = False,
) -> torch.Tensor:
    """EDM-preconditioned denoised estimate of a noisy state.

    With ``s = sigma_data``, the estimate is
    ``c_skip * x + c_out * F(c_in * x, log(sigma) / 4)``, where
    ``c_skip = s^2 / (sigma^2 + s^2)``, ``c_out = sigma s / sqrt(sigma^2
    + s^2)`` and ``c_in = 1 / sqrt(sigma^2 + s^2)``; the result is
    projected onto the observations.

    Parameters
    ----------
    model: nn.Module
        The `ConditionalUNet`.
    state: torch.Tensor
        Noisy state of shape ``(B, 2, H, W)``.
    condition: torch.Tensor
        Condition of shape ``(B, 4, H, W)``.
    sigma: torch.Tensor
        Noise levels of shape ``(B,)``.
    config: dict[str, Any]
        Settings with ``sigma_data``.
    clip: bool, optional
        Clip heights to [-1.2, 1.2] and SDF to [-1, 1]. Defaults to
        `False`.

    Returns
    -------
    torch.Tensor
        Denoised state of shape ``(B, 2, H, W)``.

    Examples
    --------
    >>> import torch
    >>> import dna_diffusion_helpers as diff

    >>> net = diff.ConditionalUNet(dict(base_channels=8))
    >>> x, c = torch.rand(1, 2, 16, 16), torch.ones(1, 4, 16, 16)
    >>> out = diff.edm_denoise(net, x, c, torch.ones(1),
    ...                        diff.DIFFUSION_CONFIG, clip=True)
    >>> tuple(out.shape)
    (1, 2, 16, 16)

    """

    sigma = sigma.reshape(-1, 1, 1, 1)
    sd = config["sigma_data"]
    den = sigma * sigma + sd * sd
    cskip = sd * sd / den
    cout = sigma * sd / den.sqrt()
    cin = den.rsqrt()
    output = model(cin * state, condition, sigma[:, 0, 0, 0].log() / 4)
    denoised = cskip * state + cout * output.float()
    if clip:
        denoised = torch.cat(
            [denoised[:, :1].clamp(-1.2, 1.2), denoised[:, 1:2].clamp(-1, 1)],
            1,
        )
    return project_state(denoised, condition)


def loss_diffusion(
    model: nn.Module,
    target: torch.Tensor,
    condition: torch.Tensor,
    config: dict[str, Any],
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """EDM training loss on the hidden heights and the whole SDF.

    A noise level is drawn per sample from a log-normal distribution
    (``log_sigma_mean``, ``log_sigma_std``); the target plus noise is
    projected onto the observations and denoised. The squared error is
    averaged over the hidden in-scan pixels (height channel) and all
    in-scan pixels (SDF channel), weighted by
    ``(sigma^2 + s^2) / (sigma s)^2``.

    Parameters
    ----------
    model: nn.Module
        The `ConditionalUNet`.
    target: torch.Tensor
        Clean (height, SDF) targets of shape ``(B, 2, H, W)``.
    condition: torch.Tensor
        Condition of shape ``(B, 4, H, W)``.
    config: dict[str, Any]
        Settings with ``sigma_data``, ``log_sigma_mean`` and
        ``log_sigma_std``.
    generator: torch.Generator | None, optional
        Random generator for the noise. Defaults to `None`.

    Returns
    -------
    torch.Tensor
        The mean loss (scalar).

    Examples
    --------
    >>> import torch
    >>> import dna_diffusion_helpers as diff

    >>> net = diff.ConditionalUNet(dict(base_channels=8))
    >>> target = torch.rand(2, 2, 16, 16) * 2 - 1
    >>> cond = torch.ones(2, 4, 16, 16)
    >>> cond[:, 1, :8] = 0
    >>> loss = diff.loss_diffusion(net, target, cond, diff.DIFFUSION_CONFIG)
    >>> loss.ndim, bool(loss > 0)
    (0, True)

    """

    b = len(target)
    dev = target.device
    sigma = (
        torch.randn(b, device=dev, generator=generator)
        * config["log_sigma_std"]
        + config["log_sigma_mean"]
    ).exp()
    noise = torch.randn(target.shape, device=dev, generator=generator)
    state = project_state(
        target + noise * sigma[:, None, None, None], condition
    )
    predicted = edm_denoise(model, state, condition, sigma, config)
    sd = config["sigma_data"]
    weight = (sigma * sigma + sd * sd) / (sigma * sd) ** 2
    mask, box = condition[:, 1:2], condition[:, 2:3]
    active = torch.cat([box - mask, box], 1)
    error = (predicted - target).square() * active
    return (
        error.sum((1, 2, 3)) / active.sum((1, 2, 3)).clamp_min(1) * weight
    ).mean()


def loss_regression(
    model: nn.Module,
    target: torch.Tensor,
    truth: torch.Tensor,
    condition: torch.Tensor,
) -> torch.Tensor:
    """Loss of the deterministic U-Net control (same architecture).

    The network sees a zero state and noise level 0 and predicts the
    hidden heights directly (squared error) and the DNA mask through the
    sign of its SDF channel (binary cross-entropy inside the box).

    Parameters
    ----------
    model: nn.Module
        The `ConditionalUNet`.
    target: torch.Tensor
        Clean (height, SDF) targets of shape ``(B, 2, H, W)``.
    truth: torch.Tensor
        Binary DNA masks of shape ``(B, 1, H, W)``.
    condition: torch.Tensor
        Condition of shape ``(B, 4, H, W)``.

    Returns
    -------
    torch.Tensor
        The loss (scalar).

    Examples
    --------
    >>> import torch
    >>> import dna_diffusion_helpers as diff

    >>> net = diff.ConditionalUNet(dict(base_channels=8))
    >>> target, cond = torch.zeros(1, 2, 16, 16), torch.ones(1, 4, 16, 16)
    >>> truth = torch.zeros(1, 1, 16, 16)
    >>> bool(diff.loss_regression(net, target, truth, cond) > 0)
    True

    """

    prediction = model(
        torch.zeros_like(target),
        condition,
        torch.zeros(len(target), device=target.device),
    )
    box = condition[:, 2:3]
    missing = box - condition[:, 1:2]
    height = ((prediction[:, :1] - target[:, :1]).square() * missing).sum()
    height = height / missing.sum().clamp_min(1)
    binary = F.binary_cross_entropy_with_logits(
        prediction[:, 1:2], truth, reduction="none"
    )
    geometry = (binary * box).sum() / box.sum().clamp_min(1)
    return height + geometry


@torch.no_grad()
def sample_diffusion(
    model: nn.Module,
    condition: torch.Tensor,
    config: dict[str, Any],
    samples: int = 16,
    steps: int | None = None,
    seed: int = 123,
    initial_noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Draw configurations for one observation with the EDM sampler.

    Heun's second-order method on the noise schedule
    ``sigma_i = (sigma_max^(1/rho) + i / (N - 1) (sigma_min^(1/rho) -
    sigma_max^(1/rho)))^rho``, with the measured pixels pinned after
    every step. The same ``seed`` gives the same draws.

    Parameters
    ----------
    model: nn.Module
        The `ConditionalUNet`.
    condition: torch.Tensor
        Condition of one observation, shape ``(1, 4, H, W)``.
    config: dict[str, Any]
        Settings with ``sigma_min``, ``sigma_max``, ``rho``,
        ``sigma_data`` and ``sample_steps``.
    samples: int, optional
        Number of draws. Defaults to 16.
    steps: int | None, optional
        Sampler steps. Defaults to `None` (``config["sample_steps"]``).
    seed: int, optional
        Seed of the initial noise. Defaults to 123.
    initial_noise: torch.Tensor | None, optional
        Initial noise of shape ``(samples, 2, H, W)``, replacing the
        seeded noise. Defaults to `None`.

    Returns
    -------
    torch.Tensor
        Draws of shape ``(samples, 2, H, W)``: height and SDF on the
        model scale (DNA where the SDF is positive).

    Raises
    ------
    ValueError
        If ``condition`` holds more than one observation or fewer than
        two steps are requested.

    Examples
    --------
    >>> import torch
    >>> import dna_diffusion_helpers as diff

    >>> net = diff.ConditionalUNet(dict(base_channels=8))
    >>> cond = torch.ones(1, 4, 16, 16)
    >>> x = diff.sample_diffusion(net, cond, diff.DIFFUSION_CONFIG,
    ...                           samples=3, steps=2, seed=1)
    >>> tuple(x.shape)
    (3, 2, 16, 16)

    """

    if condition.shape[0] != 1:
        raise ValueError("Pass one acquisition at a time")
    steps = config["sample_steps"] if steps is None else int(steps)
    if steps < 2:
        raise ValueError("At least two sampling steps are required")
    condition = condition.expand(samples, -1, -1, -1)
    generator = torch.Generator(device=condition.device).manual_seed(
        int(seed)
    )
    rho = config["rho"]
    lo = config["sigma_min"]
    hi = config["sigma_max"]
    ramp = torch.linspace(0, 1, steps, device=condition.device)
    schedule = (
        hi ** (1 / rho) + ramp * (lo ** (1 / rho) - hi ** (1 / rho))
    ) ** rho
    schedule = torch.cat([schedule, torch.zeros_like(schedule[:1])])
    if initial_noise is None:
        noise = torch.randn(
            (samples, 2, *condition.shape[-2:]),
            device=condition.device,
            generator=generator,
        )
    else:
        noise = initial_noise
    x = project_state(noise * schedule[0], condition)
    for i in range(steps):
        current, next_sigma = schedule[i], schedule[i + 1]
        denoised = edm_denoise(
            model, x, condition, current.expand(samples), config, clip=True
        )
        derivative = (x - denoised) / current
        proposal = project_state(
            x + (next_sigma - current) * derivative, condition
        )
        if next_sigma > 0:
            corrected = edm_denoise(
                model,
                proposal,
                condition,
                next_sigma.expand(samples),
                config,
                clip=True,
            )
            derivative2 = (proposal - corrected) / next_sigma
            proposal = project_state(
                x + (next_sigma - current) * 0.5 * (derivative + derivative2),
                condition,
            )
        x = proposal
    return x


# ────────────────────────────────────────────────────────────────────────────
# Molecule filter: skeleton preparation
# ────────────────────────────────────────────────────────────────────────────


def resolve_lengths(
    mask: np.ndarray,
    skeleton: np.ndarray,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Fill in the width-dependent lengths of the filter settings.

    The strand width is twice the median distance-to-background along
    the skeleton. Unset lengths become: ``prune_length`` = width (at
    least 3 px), ``node_joining_length`` = 1.5 x width and
    ``node_extend_dist`` = width / sin(min_crossing_angle / 2).

    Parameters
    ----------
    mask: np.ndarray
        Binary configuration.
    skeleton: np.ndarray
        Its skeleton.
    config: dict[str, Any]
        Filter settings.

    Returns
    -------
    dict[str, Any]
        A copy of the settings with the lengths and ``strand_width`` set.

    Examples
    --------
    >>> import numpy as np
    >>> from skimage.morphology import skeletonize
    >>> import dna_diffusion_helpers as diff

    >>> mask = np.zeros((20, 40), bool)
    >>> mask[8:13, 5:35] = True
    >>> cfg = diff.resolve_lengths(mask, skeletonize(mask),
    ...                            diff.FILTER_CONFIG)
    >>> cfg["strand_width"], cfg["prune_length"], cfg["node_joining_length"]
    (6.0, 6, 9)

    """

    cfg = dict(config)
    if skeleton.any():
        width = 2 * float(
            np.median(ndi.distance_transform_edt(mask)[skeleton])
        )
    else:
        width = 3.0
    width = max(width, 1.0)
    cfg["strand_width"] = width
    if cfg["prune_length"] is None:
        cfg["prune_length"] = max(3, int(np.ceil(width)))
    if cfg["node_joining_length"] is None:
        cfg["node_joining_length"] = int(np.ceil(1.5 * width))
    if cfg["node_extend_dist"] is None:
        angle = np.radians(cfg["min_crossing_angle"])
        cfg["node_extend_dist"] = int(np.ceil(width / np.sin(angle / 2)))
    return cfg


def neighbour_count(skeleton: np.ndarray) -> np.ndarray:
    """Number of 8-neighbours of each skeleton pixel.

    Parameters
    ----------
    skeleton: np.ndarray
        Binary skeleton.

    Returns
    -------
    np.ndarray
        Neighbour counts (0 off the skeleton).

    Examples
    --------
    >>> import numpy as np
    >>> import dna_diffusion_helpers as diff

    >>> line = np.zeros((3, 5), bool)
    >>> line[1] = True
    >>> diff.neighbour_count(line)[1].tolist()
    [1, 2, 2, 2, 1]

    """

    s = skeleton.astype(np.int16)
    counts = ndi.convolve(s, EIGHT.astype(np.int16), mode="constant") - s
    return np.where(skeleton, counts, 0)


def prune_spurs(skeleton: np.ndarray, prune_length: int) -> np.ndarray:
    """Remove short branches that run from a junction to a free end.

    Repeated (at most 20 times) until no spur shorter than
    ``prune_length`` pixels is left; the skeleton is re-thinned after
    every pass.

    Parameters
    ----------
    skeleton: np.ndarray
        Binary skeleton.
    prune_length: int
        Spurs with fewer pixels than this are removed.

    Returns
    -------
    np.ndarray
        The pruned skeleton.

    Examples
    --------
    >>> import numpy as np
    >>> import dna_diffusion_helpers as diff

    A line with a 2-pixel spur:

    >>> sk = np.zeros((7, 11), bool)
    >>> sk[3, 1:10] = True
    >>> sk[1:3, 5] = True
    >>> int(diff.prune_spurs(sk, 3).sum())
    9

    """

    skeleton = skeleton.copy()
    for _ in range(20):
        degree = neighbour_count(skeleton)
        junction = skeleton & (degree >= 3)
        if not junction.any():
            break
        endpoint = skeleton & (degree == 1)
        labels, _ = ndi.label(skeleton & ~junction, EIGHT)
        near_junction = ndi.binary_dilation(junction, EIGHT)
        changed = False
        for index, sl in enumerate(ndi.find_objects(labels), start=1):
            segment = labels[sl] == index
            if segment.sum() >= prune_length:
                continue
            if (segment & endpoint[sl]).any() and (
                segment & near_junction[sl]
            ).any():
                skeleton[sl][segment] = False
                changed = True
        if not changed:
            break
        skeleton = skeletonize(skeleton)
    return skeleton


def _drop_small(
    mask: np.ndarray,
    min_size: int,
    structure: np.ndarray | None,
) -> np.ndarray:
    """Remove connected components smaller than ``min_size`` pixels.

    Parameters
    ----------
    mask: np.ndarray
        Binary mask.
    min_size: int
        Smallest component kept (pixels).
    structure: np.ndarray | None
        Connectivity for `scipy.ndimage.label` (`None` = 4-connected).

    Returns
    -------
    np.ndarray
        The mask without small components.

    Examples
    --------
    >>> import numpy as np
    >>> import dna_diffusion_helpers as diff

    >>> m = np.zeros((5, 5), bool)
    >>> m[0, 0] = m[2:5, 2:5] = True
    >>> int(diff._drop_small(m, 2, None).sum())
    9

    """

    labels, n = ndi.label(mask, structure)
    if n == 0:
        return mask
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return keep[labels]


def prepare_skeleton(
    mask: np.ndarray,
    config: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Clean a configuration and reduce it to a pruned skeleton.

    Specks below ``min_component_px`` are dropped, enclosed pin-holes up
    to ``max_hole_px`` are filled (large holes are the DNA loops), the
    mask is skeletonised, skeleton pieces under 3 px are dropped and
    short spurs are pruned.

    Parameters
    ----------
    mask: np.ndarray
        Binary configuration.
    config: dict[str, Any]
        Filter settings.

    Returns
    -------
    tuple[np.ndarray, dict[str, Any]]
        The skeleton and the settings with resolved lengths.

    Examples
    --------
    >>> import dna_diffusion_helpers as diff

    >>> ring = diff.demo_masks()["ring (1)"]
    >>> skeleton, cfg = diff.prepare_skeleton(ring, diff.FILTER_CONFIG)
    >>> int(diff.neighbour_count(skeleton).max())
    2

    """

    mask = np.asarray(mask, bool)
    mask = _drop_small(mask, config["min_component_px"], EIGHT)
    background = ~mask
    small_holes = background & ~_drop_small(
        background, config["max_hole_px"] + 1, None
    )
    border = ndi.label(background)[0]
    edge_labels = np.unique(
        np.r_[border[0], border[-1], border[:, 0], border[:, -1]]
    )
    mask = mask | (
        small_holes & ~np.isin(border, edge_labels[edge_labels > 0])
    )
    skeleton = _drop_small(skeletonize(mask), 3, EIGHT)
    config = resolve_lengths(mask, skeleton, config)
    return prune_spurs(skeleton, config["prune_length"]), config


# ────────────────────────────────────────────────────────────────────────────
# Molecule filter: crossing regions (NodeStats)
# ────────────────────────────────────────────────────────────────────────────


def _segments_touching(labels: np.ndarray, region: np.ndarray) -> set[int]:
    """Labels of the segments 8-adjacent to a region.

    Parameters
    ----------
    labels: np.ndarray
        Labelled skeleton segments.
    region: np.ndarray
        Binary region.

    Returns
    -------
    set[int]
        The touching segment labels.

    Examples
    --------
    >>> import numpy as np
    >>> import dna_diffusion_helpers as diff

    >>> labels = np.array([[1, 0, 0], [0, 0, 2]])
    >>> region = np.array([[0, 1, 0], [0, 0, 0]], bool)
    >>> sorted(diff._segments_touching(labels, region))
    [1, 2]

    """

    touched = labels[ndi.binary_dilation(region, EIGHT) & ~region]
    return set(np.unique(touched[touched > 0]).tolist())


def _branch_vectors(
    seg_labels: np.ndarray,
    region: np.ndarray,
    length: int,
) -> dict[tuple[int, int], np.ndarray]:
    """Outward unit vectors of the segment ends attached to a region.

    Parameters
    ----------
    seg_labels: np.ndarray
        Labelled skeleton segments.
    region: np.ndarray
        Binary crossing region.
    length: int
        Pixels along the segment used to measure the direction.

    Returns
    -------
    dict[tuple[int, int], np.ndarray]
        Unit vector per (segment, end) key, end 0 or 1.

    Examples
    --------
    >>> import numpy as np
    >>> import dna_diffusion_helpers as diff

    >>> seg = np.zeros((5, 9), int)
    >>> seg[2, 5:9] = 1
    >>> region = np.zeros((5, 9), bool)
    >>> region[2, 4] = True
    >>> diff._branch_vectors(seg, region, 3)[(1, 0)].tolist()
    [0.0, 1.0]

    """

    ring = ndi.binary_dilation(region, EIGHT) & ~region
    vectors = {}
    for sgm in np.unique(seg_labels[ring]):
        if sgm == 0:
            continue
        path, has_ends = order_segment(seg_labels == sgm)
        if not has_ends:
            continue
        for e, pp in ((0, path), (1, path[::-1])):
            if ring[pp[0]]:
                v = np.array(pp[min(len(pp) - 1, length)], float) - np.array(
                    pp[0], float
                )
                if np.any(v):
                    vectors[(int(sgm), e)] = v / np.linalg.norm(v)
    return vectors


def _is_split_crossing(
    seg_labels: np.ndarray,
    region: np.ndarray,
    link: int,
    length: int,
    min_cos: float = 0.2,
) -> bool:
    """Is ``link`` the shared stretch of a shallow crossing?

    At a 3-branch junction of a split crossing, the two other branches
    point back, away from the link (outward vectors roughly opposite to
    the link's); at a bridge or T-junction they are roughly
    perpendicular to it.

    Parameters
    ----------
    seg_labels: np.ndarray
        Labelled skeleton segments.
    region: np.ndarray
        Binary junction region.
    link: int
        Label of the candidate linking segment.
    length: int
        Pixels used to measure branch directions.
    min_cos: float, optional
        Minimum cosine between the other branches and the reversed link.
        Defaults to 0.2.

    Returns
    -------
    bool
        `True` for a split crossing.

    Examples
    --------
    >>> import numpy as np
    >>> import dna_diffusion_helpers as diff

    A T-junction is not a split crossing:

    >>> seg = np.zeros((11, 11), int)
    >>> seg[5, 0:5] = 1
    >>> seg[5, 6:11] = 2
    >>> seg[6:11, 5] = 3
    >>> region = np.zeros((11, 11), bool)
    >>> region[5, 5] = True
    >>> diff._is_split_crossing(seg, region, 3, 4)
    False

    """

    vectors = _branch_vectors(seg_labels, region, length)
    link_vectors = [v for (sgm, _), v in vectors.items() if sgm == link]
    others = [v for (sgm, _), v in vectors.items() if sgm != link]
    if len(link_vectors) != 1 or len(others) != 2:
        return False
    return all(o @ link_vectors[0] <= -min_cos for o in others)


def _merge_clusters(
    skeleton: np.ndarray,
    cluster_labels: np.ndarray,
    n_clusters: int,
    max_length: int,
    only_odd: bool = False,
    pairing_length: int = 10,
) -> np.ndarray:
    """Join junction clusters linked by a short skeleton segment.

    With ``only_odd``, each odd-branch cluster is joined to at most one
    other odd-branch cluster (its nearest along the skeleton), as
    NodeStats joins a 3-branch node to another 3-branch node, and only
    when the link looks like the shared stretch of a shallow crossing at
    both ends; otherwise joins are transitive.

    Parameters
    ----------
    skeleton: np.ndarray
        Binary skeleton.
    cluster_labels: np.ndarray
        Labelled junction clusters.
    n_clusters: int
        Number of clusters.
    max_length: int
        Longest linking segment that is absorbed (pixels).
    only_odd: bool, optional
        Join only pairs of 3-branch clusters. Defaults to `False`.
    pairing_length: int, optional
        Pixels used to measure branch directions. Defaults to 10.

    Returns
    -------
    np.ndarray
        Node mask: the clusters plus the absorbed linking segments.

    Examples
    --------
    >>> import numpy as np
    >>> import dna_diffusion_helpers as diff

    >>> sk = np.zeros((5, 9), bool)
    >>> sk[2] = True
    >>> clusters = np.zeros((5, 9), int)
    >>> clusters[2, 2], clusters[2, 5] = 1, 2
    >>> int(diff._merge_clusters(sk, clusters, 2, 3).sum())
    4

    """

    node_mask = cluster_labels > 0
    seg_labels, _ = ndi.label(skeleton & ~node_mask, EIGHT)
    seg_sizes = np.bincount(seg_labels.ravel())
    touches = {
        c: _segments_touching(seg_labels, cluster_labels == c)
        for c in range(1, n_clusters + 1)
    }
    if only_odd:
        eligible = {
            c
            for c in touches
            if _branch_count(seg_labels, cluster_labels == c) == 3
        }
    else:
        eligible = set(touches)
    owners: dict[int, set[int]] = {}
    for c in eligible:
        for sgm in touches[c]:
            owners.setdefault(sgm, set()).add(c)
    links = sorted(
        (seg_sizes[sgm], sgm, tuple(sorted(cs)))
        for sgm, cs in owners.items()
        if len(cs) == 2 and seg_sizes[sgm] <= max_length
    )
    absorbed = np.zeros_like(node_mask)
    used: set[int] = set()
    for _, sgm, (a, b) in links:
        if only_odd:
            if a in used or b in used:
                continue
            if not all(
                _is_split_crossing(
                    seg_labels, cluster_labels == c, sgm, pairing_length
                )
                for c in (a, b)
            ):
                continue
        used.update((a, b))
        absorbed |= seg_labels == sgm
    return node_mask | absorbed


def _branch_count(seg_labels: np.ndarray, region: np.ndarray) -> int:
    """Number of segment ends attached to a region.

    A segment attached at both ends counts twice; a loop touching the
    region along its length counts as two ends.

    Parameters
    ----------
    seg_labels: np.ndarray
        Labelled skeleton segments.
    region: np.ndarray
        Binary region.

    Returns
    -------
    int
        Number of attached ends.

    Examples
    --------
    >>> import numpy as np
    >>> import dna_diffusion_helpers as diff

    >>> seg = np.zeros((11, 11), int)
    >>> seg[5, 0:5], seg[5, 6:11], seg[6:11, 5] = 1, 2, 3
    >>> region = np.zeros((11, 11), bool)
    >>> region[5, 5] = True
    >>> int(diff._branch_count(seg, region))
    3

    """

    ring = ndi.binary_dilation(region, EIGHT) & ~region
    count = 0
    for s in np.unique(seg_labels[ring]):
        if s == 0:
            continue
        segment = seg_labels == s
        ends = _segment_end_pixels(segment)
        if not ends:
            count += 2
            continue
        count += sum(ring[e] for e in ends) or 1
    return count


def find_nodes(
    skeleton: np.ndarray,
    config: dict[str, Any],
) -> tuple[np.ndarray, int]:
    """Labelled crossing regions on a skeleton (NodeStats steps 1 and 3).

    Junction pixels (3 or more neighbours) are grouped, clusters joined
    by segments up to ``node_joining_length`` are merged, then pairs of
    odd-branch clusters up to ``node_extend_dist`` apart that form a
    shallow crossing are merged, repeatedly until stable.

    Parameters
    ----------
    skeleton: np.ndarray
        Binary skeleton.
    config: dict[str, Any]
        Filter settings with resolved lengths.

    Returns
    -------
    tuple[np.ndarray, int]
        Labelled crossing regions and their number.

    Examples
    --------
    >>> import dna_diffusion_helpers as diff

    >>> mask = diff.demo_masks()["figure eight (1)"]
    >>> skeleton, cfg = diff.prepare_skeleton(mask, diff.FILTER_CONFIG)
    >>> diff.find_nodes(skeleton, cfg)[1]
    1

    """

    junction = skeleton & (neighbour_count(skeleton) >= 3)
    labels, n = ndi.label(junction, EIGHT)
    if n == 0:
        return np.zeros(skeleton.shape, np.int32), 0
    node_mask = _merge_clusters(
        skeleton, labels, n, config["node_joining_length"]
    )
    labels, n = ndi.label(node_mask, EIGHT)
    for _ in range(5):
        extended = _merge_clusters(
            skeleton,
            labels,
            n,
            config["node_extend_dist"],
            only_odd=True,
            pairing_length=config["branch_pairing_length"],
        )
        new_labels, new_n = ndi.label(extended, EIGHT)
        if new_n == n:
            break
        labels, n = new_labels, new_n
    return labels.astype(np.int32), n


# ────────────────────────────────────────────────────────────────────────────
# Molecule filter: segments, branch pairing and tracing
# ────────────────────────────────────────────────────────────────────────────


def _segment_end_pixels(segment: np.ndarray) -> list[tuple[int, int]]:
    """End pixels (at most one neighbour) of a skeleton segment.

    Parameters
    ----------
    segment: np.ndarray
        Binary segment.

    Returns
    -------
    list[tuple[int, int]]
        (row, column) of each end; empty for a loop.

    Examples
    --------
    >>> import numpy as np
    >>> import dna_diffusion_helpers as diff

    >>> seg = np.zeros((3, 5), bool)
    >>> seg[1, 1:4] = True
    >>> [tuple(map(int, p)) for p in diff._segment_end_pixels(seg)]
    [(1, 1), (1, 3)]

    """

    degree = neighbour_count(segment)
    return [tuple(p) for p in np.argwhere(segment & (degree <= 1))]


def order_segment(segment: np.ndarray) -> tuple[list[tuple[int, int]], bool]:
    """Order the pixels of a simple skeleton path or loop.

    The walk starts at the smallest end pixel (or pixel, for a loop) and
    prefers 4-connected steps so that staircase corners are not skipped.

    Parameters
    ----------
    segment: np.ndarray
        Binary path or loop.

    Returns
    -------
    tuple[list[tuple[int, int]], bool]
        The ordered pixels and whether the segment has ends (`False`
        for a loop).

    Examples
    --------
    >>> import numpy as np
    >>> import dna_diffusion_helpers as diff

    >>> seg = np.zeros((3, 5), bool)
    >>> seg[1, 1:4] = True
    >>> path, has_ends = diff.order_segment(seg)
    >>> [tuple(map(int, p)) for p in path], has_ends
    ([(1, 1), (1, 2), (1, 3)], True)

    """

    pixels = {tuple(p) for p in np.argwhere(segment)}
    ends = _segment_end_pixels(segment)
    start = min(ends) if ends else min(pixels)
    path = [start]
    visited = {start}
    while True:
        r, c = path[-1]
        options = [
            (r + dr, c + dc)
            for dr in (-1, 0, 1)
            for dc in (-1, 0, 1)
            if (dr or dc)
            and (r + dr, c + dc) in pixels
            and (r + dr, c + dc) not in visited
        ]
        if not options:
            break
        options.sort(key=lambda p: abs(p[0] - r) + abs(p[1] - c))
        path.append(options[0])
        visited.add(options[0])
    return path, bool(ends)


def _perfect_matchings(
    items: list[Any],
) -> Iterator[tuple[list[tuple[Any, Any]], list[Any]]]:
    """All ways to pair up items; with an odd count one is left over.

    Parameters
    ----------
    items: list[Any]
        The items (branch keys).

    Returns
    -------
    Iterator[tuple[list[tuple[Any, Any]], list[Any]]]
        Pairs and the unpaired items, for every pairing.

    Examples
    --------
    >>> import dna_diffusion_helpers as diff

    >>> len(list(diff._perfect_matchings([1, 2, 3, 4])))
    3
    >>> len(list(diff._perfect_matchings([1, 2, 3])))
    3

    """

    items = list(items)
    if len(items) < 2:
        yield [], items
        return
    if len(items) % 2 == 1:
        for i in range(len(items)):
            rest = items[:i] + items[i + 1 :]
            for pairs, _ in _perfect_matchings(rest):
                yield pairs, [items[i]]
        return
    first = items[0]
    for j in range(1, len(items)):
        rest = items[1:j] + items[j + 1 :]
        for pairs, left in _perfect_matchings(rest):
            yield [(first, items[j])] + pairs, left


def pair_branches(
    directions: dict[Any, np.ndarray],
    margin: float = 0.0,
    max_turn_deg: float | None = None,
) -> list[tuple[list[tuple[Any, Any]], list[Any]]]:
    """Plausible ways to pair the branches at one crossing.

    The cost of a pairing is the sum of cosines between paired outward
    vectors (straight continuation has cosine -1). The cheapest pairing
    comes first, followed by every other plausible reading: those within
    ``margin`` of the cheapest and (with ``max_turn_deg``) every pairing
    in which no strand bends more than that angle. More than 8 branches
    are paired greedily (straightest first) only.

    Parameters
    ----------
    directions: dict[Any, np.ndarray]
        Outward unit vector per branch key.
    margin: float, optional
        Cost margin for alternative readings. Defaults to 0.0.
    max_turn_deg: float | None, optional
        Largest bend inside a crossing. Defaults to `None`.

    Returns
    -------
    list[tuple[list[tuple[Any, Any]], list[Any]]]
        Readings: pairs and unpaired branches.

    Examples
    --------
    >>> import numpy as np
    >>> import dna_diffusion_helpers as diff

    Two straight strands crossing at right angles:

    >>> d = {"n": np.array([1.0, 0]), "s": np.array([-1.0, 0]),
    ...      "e": np.array([0, 1.0]), "w": np.array([0, -1.0])}
    >>> pairs, left = diff.pair_branches(d)[0]
    >>> sorted(tuple(sorted(p)) for p in pairs), left
    ([('e', 'w'), ('n', 's')], [])

    """

    keys = list(directions)
    if len(keys) > 8:
        remaining, pairs = keys[:], []
        while len(remaining) >= 2:
            x, y = min(
                combinations(remaining, 2),
                key=lambda ab: directions[ab[0]] @ directions[ab[1]],
            )
            pairs.append((x, y))
            remaining.remove(x)
            remaining.remove(y)
        return [(pairs, remaining)]
    scored = sorted(
        (
            (
                sum(directions[x] @ directions[y] for x, y in pairs),
                pairs,
                left,
            )
            for pairs, left in _perfect_matchings(keys)
        ),
        key=lambda t: t[0],
    )
    if not scored:
        return [([], keys)]
    best = scored[0][0]
    limit = (
        -np.cos(np.radians(max_turn_deg))
        if max_turn_deg is not None
        else None
    )
    readings = []
    for cost, pairs, left in scored:
        plausible = cost <= best + margin + 1e-9
        if not plausible and limit is not None and pairs:
            plausible = all(
                directions[x] @ directions[y] <= limit + 1e-9
                for x, y in pairs
            )
        if plausible:
            readings.append((pairs, left))
    return readings or [(scored[0][1], scored[0][2])]


def trace_molecules(
    mask: np.ndarray,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Count the molecules in a binary configuration by tracing.

    NodeStats-style ordered tracing: walk segment, crossing, paired
    segment, until the trace ends (free end or unpaired branch) or
    closes on itself; restart on any unvisited segment. Each restart is
    another molecule. Ambiguous crossings are traced under every
    plausible reading (up to ``max_readings``).

    Parameters
    ----------
    mask: np.ndarray
        Binary configuration.
    config: dict[str, Any] | None, optional
        Filter settings; missing keys from ``FILTER_CONFIG``. Defaults to
        `None`.

    Returns
    -------
    dict[str, Any]
        ``num_molecules``, ``closed`` (one flag per molecule),
        ``num_crossings``, ``endpoints``, ``unpaired_branches``,
        ``max_molecules_over_readings``, ``num_readings``, the images
        ``skeleton``, ``nodes``, ``segments`` and ``molecules``, and the
        resolved ``config``.

    Examples
    --------
    >>> import dna_diffusion_helpers as diff

    >>> masks = diff.demo_masks()
    >>> r = diff.trace_molecules(masks["two overlapping rings (2)"])
    >>> r["num_molecules"], r["closed"]
    (2, [True, True])

    """

    cfg = dict(FILTER_CONFIG, **(config or {}))
    skeleton, cfg = prepare_skeleton(mask, cfg)
    empty = dict(
        num_molecules=0,
        closed=[],
        num_crossings=0,
        unpaired_branches=0,
        endpoints=0,
        max_molecules_over_readings=0,
        num_readings=1,
        config=cfg,
        skeleton=skeleton,
        nodes=np.zeros(skeleton.shape, np.int32),
        segments=np.zeros(skeleton.shape, np.int32),
        molecules=np.zeros(skeleton.shape, np.int32),
    )
    if not skeleton.any():
        return empty

    # TopoStats' circularity test: a closed molecule has no skeleton
    # pixel with exactly one neighbour.
    n_endpoints = int((skeleton & (neighbour_count(skeleton) == 1)).sum())
    node_labels, n_nodes = find_nodes(skeleton, cfg)
    seg_labels, n_segs = ndi.label(skeleton & (node_labels == 0), EIGHT)
    if n_segs == 0:
        return dict(
            empty,
            num_molecules=1,
            closed=[False],
            num_crossings=n_nodes,
            endpoints=n_endpoints,
            max_molecules_over_readings=None,
            nodes=node_labels,
            molecules=skeleton.astype(np.int32),
        )

    near_node = ndi.grey_dilation(node_labels, footprint=EIGHT)
    paths, end_node, loops = {}, {}, set()
    for s in range(1, n_segs + 1):
        path, has_ends = order_segment(seg_labels == s)
        paths[s] = path
        if has_ends:
            for e, pixel in ((0, path[0]), (1, path[-1])):
                end_node[(s, e)] = int(near_node[pixel]) or None
        else:
            end_node[(s, 0)] = end_node[(s, 1)] = None
            loops.add(s)

    readings_per_node = []
    for node in range(1, n_nodes + 1):
        directions = {}
        for (s, e), owner in end_node.items():
            if owner != node:
                continue
            path = paths[s] if e == 0 else paths[s][::-1]
            tip = np.array(
                path[min(len(path) - 1, cfg["branch_pairing_length"])], float
            )
            vector = tip - np.array(path[0], float)
            if not np.any(vector):
                vector = np.array(path[0], float) - np.argwhere(
                    node_labels == node
                ).mean(0)
            directions[(s, e)] = vector / (np.linalg.norm(vector) + 1e-9)
        readings_per_node.append(
            pair_branches(
                directions, cfg["ambiguity_margin"], cfg["max_turn_deg"]
            )
        )

    n_readings = (
        int(np.prod([len(r) for r in readings_per_node]))
        if readings_per_node
        else 1
    )
    straightest = [r[0] for r in readings_per_node]
    traced = _walk(paths, end_node, loops, straightest)
    counts = [traced["num_molecules"]]
    if 1 < n_readings <= cfg["max_readings"]:
        for choice in product(*readings_per_node):
            counts.append(
                _walk(paths, end_node, loops, choice)["num_molecules"]
            )
    molecule_labels = np.zeros(skeleton.shape, np.int32)
    for s, m in traced["segment_molecule"].items():
        molecule_labels[seg_labels == s] = m
    return dict(
        num_molecules=traced["num_molecules"],
        closed=traced["closed"],
        max_molecules_over_readings=(
            max(counts) if n_readings <= cfg["max_readings"] else None
        ),
        num_readings=n_readings,
        num_crossings=n_nodes,
        endpoints=n_endpoints,
        unpaired_branches=sum(len(r[1]) for r in straightest),
        skeleton=skeleton,
        nodes=node_labels,
        segments=seg_labels,
        molecules=molecule_labels,
        config=cfg,
    )


def _walk(
    paths: dict[int, list[tuple[int, int]]],
    end_node: dict[tuple[int, int], int | None],
    loops: set[int],
    node_pairings: list[tuple[list[tuple[Any, Any]], list[Any]]],
) -> dict[str, Any]:
    """Trace segments through crossings; each restart is a new molecule.

    Segments with a free end are started first, as TopoStats does.

    Parameters
    ----------
    paths: dict[int, list[tuple[int, int]]]
        Ordered pixels per segment.
    end_node: dict[tuple[int, int], int | None]
        Crossing at each (segment, end), or `None` for a free end.
    loops: set[int]
        Segments that are closed loops without crossings.
    node_pairings: list[tuple[list[tuple[Any, Any]], list[Any]]]
        One reading (pairs, unpaired) per crossing.

    Returns
    -------
    dict[str, Any]
        ``num_molecules``, ``closed`` (per molecule) and
        ``segment_molecule`` (molecule number per segment).

    Examples
    --------
    >>> import dna_diffusion_helpers as diff

    One loop and one open segment:

    >>> paths = {1: [(0, 0)], 2: [(5, 5), (5, 6)]}
    >>> end_node = {(1, 0): None, (1, 1): None,
    ...             (2, 0): None, (2, 1): None}
    >>> out = diff._walk(paths, end_node, {1}, [])
    >>> out["num_molecules"], out["closed"]
    (2, [False, True])

    """

    partner = {}
    for pairs, _ in node_pairings:
        for x, y in pairs:
            partner[x], partner[y] = y, x
    visited, closed, segment_molecule = set(), [], {}
    starts = sorted(
        paths,
        key=lambda s: (
            0
            if s not in loops and None in (end_node[(s, 0)], end_node[(s, 1)])
            else 1
        ),
    )
    for s in starts:
        if s in visited:
            continue
        molecule = len(closed) + 1
        if s in loops:
            visited.add(s)
            segment_molecule[s] = molecule
            closed.append(True)
            continue
        enter = (
            (s, 0)
            if end_node[(s, 0)] is None or end_node[(s, 1)] is not None
            else (s, 1)
        )
        start_key, is_closed = enter, False
        while True:
            seg, e = enter
            visited.add(seg)
            segment_molecule[seg] = molecule
            nxt = partner.get((seg, 1 - e))
            if nxt is None:
                break
            if nxt == start_key:
                is_closed = True
                break
            if nxt[0] in visited:
                break
            enter = nxt
        closed.append(is_closed)
    return dict(
        num_molecules=len(closed),
        closed=closed,
        segment_molecule=segment_molecule,
    )


def passes_molecule_filter(
    mask: np.ndarray,
    config: dict[str, Any] | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Does a configuration trace to 1..max_molecules molecules?

    Every plausible reading of ambiguous crossings must stay within
    ``max_molecules``. With ``require_closed`` (the default), every
    molecule must also be closed: no skeleton end points, no unpaired
    branch at a crossing, and every trace returns to its start. Counting
    molecules alone does not test closure: an open chain, a broken loop
    and a loop with a dangling end all trace as one molecule.

    Parameters
    ----------
    mask: np.ndarray
        Binary configuration.
    config: dict[str, Any] | None, optional
        Filter settings; missing keys from ``FILTER_CONFIG``. Defaults to
        `None`.

    Returns
    -------
    tuple[bool, dict[str, Any]]
        Whether it passes, and the tracing result of
        :func:`trace_molecules`.

    Examples
    --------
    >>> import dna_diffusion_helpers as diff

    >>> masks = diff.demo_masks()
    >>> diff.passes_molecule_filter(masks["figure eight (1)"])[0]
    True
    >>> diff.passes_molecule_filter(masks["two overlapping rings (2)"])[0]
    False
    >>> diff.passes_molecule_filter(masks["two overlapping rings (2)"],
    ...                             dict(max_molecules=2))[0]
    True

    """

    cfg = dict(FILTER_CONFIG, **(config or {}))
    result = trace_molecules(mask, cfg)
    worst = result["max_molecules_over_readings"]
    ok = (
        worst is not None
        and 1 <= result["num_molecules"]
        and worst <= cfg["max_molecules"]
    )
    if cfg["require_closed"]:
        ok = (
            ok
            and all(result["closed"])
            and result["unpaired_branches"] == 0
            and result["endpoints"] == 0
        )
    return ok, result


def passes_cropped(
    mask: np.ndarray,
    config: dict[str, Any] | None = None,
    margin: int = 12,
) -> bool:
    """Apply the filter to a configuration cropped to its bounding box.

    The mask is cropped to the bounding box of its DNA plus ``margin``
    pixels before :func:`passes_molecule_filter` runs, which makes the
    result independent of the canvas size and faster. An empty mask
    fails.

    Parameters
    ----------
    mask: np.ndarray
        Binary configuration.
    config: dict[str, Any] | None, optional
        Filter settings. Defaults to `None` (``FILTER_CONFIG``).
    margin: int, optional
        Margin around the bounding box (pixels). Defaults to 12.

    Returns
    -------
    bool
        Whether the configuration passes.

    Examples
    --------
    >>> import numpy as np
    >>> import dna_diffusion_helpers as diff

    >>> canvas = np.zeros((300, 300), bool)
    >>> canvas[100:228, 50:178] = diff.demo_masks()["ring (1)"]
    >>> diff.passes_cropped(canvas), diff.passes_cropped(canvas * False)
    (True, False)

    """

    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return False
    sl = (
        slice(max(rows.min() - margin, 0), rows.max() + margin + 1),
        slice(max(cols.min() - margin, 0), cols.max() + margin + 1),
    )
    return bool(passes_molecule_filter(np.asarray(mask)[sl], config)[0])


def plot_trace(
    mask: np.ndarray,
    result: dict[str, Any],
    ax: plt.Axes | None = None,
    title: str | None = None,
) -> plt.Axes:
    """Show a configuration and how the filter traced it.

    The mask is grey, the skeleton is coloured by molecule and crossing
    regions are white.

    Parameters
    ----------
    mask: np.ndarray
        Binary configuration.
    result: dict[str, Any]
        Output of :func:`trace_molecules`.
    ax: plt.Axes | None, optional
        Axes to draw on. Defaults to `None` (new figure).
    title: str | None, optional
        Title. Defaults to `None` (molecule and crossing counts).

    Returns
    -------
    plt.Axes
        The axes.

    Examples
    --------
    >>> import dna_diffusion_helpers as diff

    >>> ring = diff.demo_masks()["ring (1)"]
    >>> ax = diff.plot_trace(ring, diff.trace_molecules(ring))
    >>> ax.get_title()
    '1 molecule(s), 0 crossing(s)'

    """

    mask = np.asarray(mask, bool)
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 4))
    rgb = np.zeros(mask.shape + (3,))
    rgb[mask] = 0.25
    palette = plt.get_cmap("tab10")
    for m in range(1, result["num_molecules"] + 1):
        rgb[result["molecules"] == m] = palette((m - 1) % 10)[:3]
    rgb[result["nodes"] > 0] = 1
    ax.imshow(rgb, origin="lower")
    ax.set_title(
        title
        or (
            f"{result['num_molecules']} molecule(s), "
            f"{result['num_crossings']} crossing(s)"
        ),
        fontsize=9,
    )
    ax.axis("off")
    return ax


def demo_masks(size: int = 128, width: int = 2) -> dict[str, np.ndarray]:
    """Hand-made configurations with a known number of molecules.

    Parameters
    ----------
    size: int, optional
        Side of each mask (pixels). Defaults to 128.
    width: int, optional
        Radius of the drawn strands (pixels). Defaults to 2.

    Returns
    -------
    dict[str, np.ndarray]
        Name (with the expected count or defect) to mask: a ring, a
        figure eight, a trefoil projection, two overlapping rings, a
        ring with a bar, a ring with a dangling branch, a broken ring
        and a ring with a dangling end.

    Examples
    --------
    >>> import dna_diffusion_helpers as diff

    >>> masks = diff.demo_masks()
    >>> len(masks), masks["ring (1)"].shape
    (8, (128, 128))

    """

    t = np.linspace(0, 2 * np.pi, 800)

    def raster(curves: list[np.ndarray]) -> np.ndarray:
        m = np.zeros((size, size), bool)
        for pts in curves:
            yi = np.clip(np.round(pts[:, 0]).astype(int), 0, size - 1)
            xi = np.clip(np.round(pts[:, 1]).astype(int), 0, size - 1)
            m[yi, xi] = True
        yy, xx = np.mgrid[-width : width + 1, -width : width + 1]
        return ndi.binary_dilation(m, (yy**2 + xx**2) <= width**2)

    def line(
        p: tuple[float, float], q: tuple[float, float], n: int = 200
    ) -> np.ndarray:
        return np.c_[np.linspace(p[0], q[0], n), np.linspace(p[1], q[1], n)]

    def circle(cy: float, cx: float, r: float) -> np.ndarray:
        return np.c_[cy + r * np.sin(t), cx + r * np.cos(t)]

    return {
        "ring (1)": raster([circle(64, 64, 30)]),
        "figure eight (1)": raster(
            [np.c_[64 + 25 * np.sin(2 * t), 64 + 45 * np.sin(t)]]
        ),
        "trefoil projection (1)": raster(
            [
                np.c_[
                    64 + 20 * (np.sin(t) - 2 * np.sin(2 * t)),
                    64 + 20 * (np.cos(t) + 2 * np.cos(2 * t)),
                ]
            ]
        ),
        "two overlapping rings (2)": raster(
            [circle(55, 64, 25), circle(75, 64, 25)]
        ),
        "ring with a bar (branched)": raster(
            [circle(64, 64, 30), line((64, 34), (64, 94))]
        ),
        "ring with a dangling branch": raster(
            [circle(64, 64, 30), line((34, 64), (64, 64))]
        ),
        "broken ring (open)": raster([circle(64, 64, 30)[:760]]),
        "ring with a dangling end": raster(
            [circle(64, 64, 30), line((64, 94), (64, 112))]
        ),
    }
