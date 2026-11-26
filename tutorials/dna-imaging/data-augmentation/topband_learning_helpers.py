"""Part 2 of the top-band augmentation tutorial: model and augmentation.

The conditional diffusion model sees the top band of a molecule (its
measured heights, which pixels were scanned and which exist) and draws
the hidden rest as a height map and a signed distance function (SDF) of
the DNA mask. Draws that do not trace to one closed molecule are
rejected by the molecule filter; the accepted ones are augmentations of
the real molecule, and TopoStats measures their contour lengths.

The network, EDM loss, sampler and filter are in
``../common-helpers/dna_diffusion_helpers.py``; the segmentation U-Net
and the TopoStats connection used to measure contours are in
``../common-helpers/dna_segmentation_helpers.py``; frames and band
geometry are in ``topband_simulation_helpers.py``.

Key Features
------------
- **DeepTrack data loading**

    Manifest rows (scene file and rotation) form a DeepTrack source; the
    pipeline builds the frame, cuts a band and returns model arrays only
    when a sample is requested (``dt.pytorch.Dataset`` and
    ``dl.DataLoader`` batch them).

- **Training with Deeplay, as in the article**

    A Deeplay application run by ``dl.Trainer``: EDM loss, AdamW with
    warm-up and cosine decay, gradient clipping, exponential moving
    average (EMA) of the weights, validation loss and filter acceptance
    during training.

- **Augmentation of real molecules**

    Draws until a chosen number of configurations pass the filter, then
    measures them with TopoStats and the segmentation Res-U-Net and
    compares their contour lengths with the real molecule's.

Module Structure
----------------
Classes:

- `TopBandDiffusion`: Deeplay application that trains and validates the
  network (EDM loss, EMA, checkpoints).

Functions:

- `device_and_precision() -> tuple[torch.device, torch.dtype | None]`

    Device and autocast type.

- `to_model(case, height_gain)`, `case_tensors(cases, device, gains)`,
  `training_case(frame, band_percent, rng, settings)`,
  `manifest_records(manifest, split, passing_only)`,
  `build_pipeline(source, training, band_percent, ...)`,
  `evaluation_cases(records)`, `plot_samples(training, validation)`

    Model inputs and data.

- `load_model(path, device)`, `build_model(config)`,
  `checkpoint_config(config, info)`, `lightning_precision(dtype)`,
  `resume_checkpoint(run_dir)`,
  `learning_rate(step, total, base, warmup)`,
  `plot_history(history, title)`

    Network, training and curves.

- `draw_configurations(model, case, config, ...)`,
  `draw_until_accepted(model, case, config, ...)`,
  `acceptance_table(model, cases, config, ...)`,
  `plot_preview(case, masks, flags, title)`

    Sampling and previews.

- `find_grains(height, nm_per_pixel, threshold_nm, ...)`,
  `load_real_input(source, ...)`, `upload_file()`,
  `plot_grains(scan)`

    Real data.

- `measure_contours(case, result, checkpoint, yaml_path, ...)`,
  `plot_augmentations(case, result, table)`,
  `plot_contour_lengths(table, tolerance_nm)`

    Contour lengths with TopoStats.

Attributes:

- `TRAINING_DEFAULTS`: dict[str, Any]

    The article's training settings.

- `MODEL_DEFAULTS`: dict[str, Any]

    The article model's network and sampler settings.

Examples
--------
>>> import torch
>>> import topband_learning_helpers as tbl

>>> model, info = tbl.load_model("checkpoints/diffusion/topband_ema.pt")
>>> n = sum(p.numel() for p in model.parameters())
>>> info["step"], round(n / 1e6, 2)
(39000, 11.97)

"""

from __future__ import annotations

import copy
import functools
import json
import logging
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi

try:
    # torchvision registers its operators by inspecting every loaded
    # module; loaded after DeepTrack's lazy modules, that inspection
    # fails. Loading it first avoids this.
    import torchvision  # noqa: F401
except ImportError:
    pass

# Deeplay (and with it Lightning) must be imported before DeepTrack: Lightning
# inspects every loaded module, and DeepTrack's lazy modules fail that check.
# Its import also logs that Triton is missing (Windows) and asks tqdm for
# notebook widgets; neither matters here.
logging.getLogger("torch.utils.flop_counter").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message="IProgress not found")
import deeplay as dl  # noqa: E402

# Lightning notices that do not apply here: the data are built in the main
# process (DeepTrack pipelines), the EMA copy is in evaluation mode on
# purpose, and a CPU run may be chosen although a GPU exists.
for _message in (
    ".*does not have many workers.*",
    ".*module\(s\) in eval mode.*",
    "GPU available but not used.*",
    ".*isinstance\(treespec, LeafSpec\).*",
):
    warnings.filterwarnings("ignore", message=_message)

# DeepTrack warns that TensorFlow is installed (Colab has it) and pint, which
# it loads, logs a unit redefinition; neither matters here.
logging.getLogger("pint.util").setLevel(logging.ERROR)
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="TensorFlow is detected")
    import deeptrack as dt
    import deeptrack.pytorch  # noqa: F401  (dt.pytorch.Dataset)

_COMMON = Path(__file__).resolve().parents[1] / "common-helpers"
for _folder in (_COMMON, Path(__file__).resolve().parent):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

import dna_diffusion_helpers as diff  # noqa: E402
import dna_segmentation_helpers as seg  # noqa: E402
import topband_simulation_helpers as tbsim  # noqa: E402



def _default_style(function: Any) -> Any:
    """Draw a figure in Matplotlib's default style.

    TopoStats changes the global plotting style when it runs; figures
    made afterwards would otherwise get its fonts and colours.

    Parameters
    ----------
    function: Any
        A plotting function.

    Returns
    -------
    Any
        The function, wrapped.

    """

    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with plt.style.context("default"):
            return function(*args, **kwargs)

    return wrapper


MODEL_DEFAULTS = dict(
    diff.DIFFUSION_CONFIG,
    nm_per_pixel=tbsim.ARTICLE_NM_PER_PIXEL,
    resolution=tbsim.ARTICLE_CANVAS_PX,
    base_channels=64,
    batch_size=16,
    sdf_scale_px=3.2,
    sample_steps=24,
)

TRAINING_DEFAULTS = dict(
    steps=40_000,
    batch_size=16,
    learning_rate=2e-4,
    weight_decay=1e-4,
    warmup_steps=1000,
    ema_decay=0.999,
    grad_clip=1.0,
    top_pad_nm=(0.0, 60.0),
    centre_jitter_nm=(-10.0, 10.0),
    height_gain=(0.85, 1.05),
    flip=True,
    whole_molecule_tries=12,
    validate_every=1000,
    probe_every=5000,
    probe_cases=16,
    probe_draws=8,
)

# Settings a loaded network keeps from its checkpoint (it was trained with
# them) and settings of the sampler that the notebook may change.
NETWORK_KEYS = (
    "nm_per_pixel",
    "resolution",
    "base_channels",
    "channel_mults",
    "time_dim",
    "sigma_data",
    "log_sigma_mean",
    "log_sigma_std",
    "height_scale_nm",
    "sdf_scale_px",
)
SAMPLER_KEYS = ("sample_steps", "sigma_min", "sigma_max", "rho")


# ----------------------------------------------------------------------------
# Model inputs
# ----------------------------------------------------------------------------


def device_and_precision() -> tuple[torch.device, torch.dtype | None]:
    """Device to use and the autocast type for it.

    The article trained and sampled in bfloat16 autocast on a CUDA GPU;
    on the CPU the network runs in float32.

    Returns
    -------
    tuple[torch.device, torch.dtype | None]
        The device and ``torch.bfloat16`` on a GPU that supports it,
        otherwise `None` (no autocast).

    Examples
    --------
    >>> import topband_learning_helpers as tbl

    >>> device, dtype = tbl.device_and_precision()
    >>> device.type in ("cuda", "cpu")
    True

    """

    try:
        usable = torch.cuda.is_available() and torch.cuda.device_count() > 0
        bf16 = usable and torch.cuda.is_bf16_supported()
    except (AssertionError, RuntimeError):
        usable = bf16 = False
    if usable:
        return torch.device("cuda"), torch.bfloat16 if bf16 else None
    return torch.device("cpu"), None


def _autocast(device: torch.device, dtype: torch.dtype | None) -> Any:
    """Autocast context for a device, or a no-op context.

    Parameters
    ----------
    device: torch.device
        The device.
    dtype: torch.dtype | None
        Autocast type, or `None` for none.

    Returns
    -------
    Any
        A context manager.

    Examples
    --------
    >>> import torch
    >>> import topband_learning_helpers as tbl

    >>> with tbl._autocast(torch.device("cpu"), None):
    ...     x = torch.ones(1) + 1
    >>> float(x)
    2.0

    """

    if dtype is None:
        return torch.autocast(device_type=device.type, enabled=False)
    return torch.autocast(device_type=device.type, dtype=dtype)


def to_model(
    case: dict[str, Any],
    height_gain: float = 1.0,
    config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, float]:
    """Model-scale target of one canvas (height and SDF).

    Heights are taken relative to the band's median background,
    multiplied by ``height_gain`` and scaled as ``h / 2.5 - 1`` (clipped
    to [-1.2, 1.2]); the SDF is the signed distance to the DNA mask
    edge divided by ``sdf_scale_px`` (clipped to [-1, 1]). Pixels outside
    the scan are -1 in both channels.

    Parameters
    ----------
    case: dict[str, Any]
        Canvas with ``height_nm``, ``dna``, ``inscene`` and ``observed``.
    height_gain: float, optional
        Height scaling (training augmentation). Defaults to 1.0.
    config: dict[str, Any] | None, optional
        Model settings with ``height_scale_nm`` and ``sdf_scale_px``.
        Defaults to `None` (``MODEL_DEFAULTS``).

    Returns
    -------
    tuple[np.ndarray, float]
        Target of shape ``(2, S, S)`` and the background height in nm.

    Examples
    --------
    >>> import numpy as np
    >>> import topband_learning_helpers as tbl

    >>> case = dict(height_nm=np.full((192, 192), 0.5, np.float32),
    ...             dna=np.zeros((192, 192), bool),
    ...             inscene=np.ones((192, 192), bool),
    ...             observed=np.ones((192, 192), bool))
    >>> target, bg = tbl.to_model(case)
    >>> target.shape, bg, float(target[0, 0, 0]), float(target[1, 0, 0])
    ((2, 192, 192), 0.5, -1.0, -1.0)

    """

    cfg = MODEL_DEFAULTS if config is None else config
    h = case["height_nm"].astype(np.float32).copy()
    obs, ins, dna = case["observed"], case["inscene"], case["dna"]
    bg = float(np.median(h[obs])) if obs.any() else 0.0
    h = (h - bg) * height_gain
    hm = np.clip(h / cfg["height_scale_nm"] - 1, -1.2, 1.2)
    hm[~ins] = -1
    if dna.any():
        sdf = (
            ndi.distance_transform_edt(dna) - ndi.distance_transform_edt(~dna)
        ) / cfg["sdf_scale_px"]
    else:
        sdf = -np.ones(dna.shape)
    sdf = np.clip(sdf, -1, 1)
    sdf[~ins] = -1
    return np.stack([hm, sdf]).astype(np.float32), bg


def case_tensors(
    cases: list[dict[str, Any]],
    device: torch.device | str = "cpu",
    gains: list[float] | np.ndarray | None = None,
    config: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batch tensors of several canvases.

    Parameters
    ----------
    cases: list[dict[str, Any]]
        Canvases (see ``tbsim.extract_canvas``).
    device: torch.device | str, optional
        Device of the tensors. Defaults to "cpu".
    gains: list[float] | np.ndarray | None, optional
        Height gain per canvas. Defaults to `None` (1.0).
    config: dict[str, Any] | None, optional
        Model settings. Defaults to `None` (``MODEL_DEFAULTS``).

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        Targets ``(B, 2, S, S)``, true DNA masks ``(B, 1, S, S)`` and
        conditions ``(B, 4, S, S)``.

    Examples
    --------
    >>> import numpy as np
    >>> import topband_learning_helpers as tbl

    >>> case = dict(height_nm=np.zeros((192, 192), np.float32),
    ...             dna=np.zeros((192, 192), bool),
    ...             inscene=np.ones((192, 192), bool),
    ...             observed=np.ones((192, 192), bool))
    >>> target, truth, cond = tbl.case_tensors([case, case])
    >>> tuple(target.shape), tuple(truth.shape), tuple(cond.shape)
    ((2, 2, 192, 192), (2, 1, 192, 192), (2, 4, 192, 192))

    """

    targets, obs, ins, truth = [], [], [], []
    for k, case in enumerate(cases):
        gain = 1.0 if gains is None else float(gains[k])
        targets.append(to_model(case, gain, config)[0])
        obs.append(case["observed"])
        ins.append(case["inscene"])
        truth.append(case["dna"])

    def as_tensor(arrays: list[np.ndarray]) -> torch.Tensor:
        return torch.as_tensor(
            np.asarray(arrays), dtype=torch.float32, device=device
        )

    target = as_tensor(targets)
    observed = as_tensor(obs)[:, None]
    inscene = as_tensor(ins)[:, None]
    condition = diff.condition_from_observations(
        target[:, :1], observed, inscene
    )
    return target, as_tensor(truth)[:, None], condition


def training_case(
    frame: dict[str, Any],
    band_percent: tbsim.BandSpec,
    rng: np.random.Generator,
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A random training canvas of a frame (the article's augmentation).

    The frame is flipped left-right with probability 0.5; the band
    covers a share of the molecule's own height drawn from
    ``band_percent`` (default 10-90 %), starting ``top_pad_nm`` (0-60
    nm) above the molecule; the canvas is shifted sideways by up to
    ``centre_jitter_nm`` (10 nm). Canvases that cut the molecule are
    redrawn (up to 12 times), because a cut molecule is an open target.

    Parameters
    ----------
    frame: dict[str, Any]
        Frame with ``height``, ``dna`` and ``inscene``.
    band_percent: float | list[float] | tuple[float, float] | None
        Band setting in percent; `None` uses the article's 10-90 %.
    rng: np.random.Generator
        Random generator.
    settings: dict[str, Any] | None, optional
        Training settings. Defaults to `None` (``TRAINING_DEFAULTS``).

    Returns
    -------
    dict[str, Any]
        The canvas (see ``tbsim.extract_canvas``).

    Examples
    --------
    >>> import numpy as np
    >>> import topband_learning_helpers as tbl

    >>> dna = np.zeros((368, 368), bool)
    >>> dna[150:250, 140:220] = True
    >>> frame = dict(height=dna * 2.0, dna=dna, inscene=np.ones_like(dna))
    >>> case = tbl.training_case(frame, 50, np.random.default_rng(0))
    >>> int(case["dna"].sum()) == int(dna.sum())
    True

    """

    s = TRAINING_DEFAULTS if settings is None else settings
    px = tbsim.FRAME_NM_PER_PIXEL
    pad_lo, pad_hi = (int(round(v / px)) for v in s["top_pad_nm"])
    jitter_range = [v / px for v in s["centre_jitter_nm"]]
    h, d, ins = frame["height"], frame["dna"], frame["inscene"]
    if s["flip"] and rng.random() < 0.5:
        h, d, ins = h[:, ::-1], d[:, ::-1], ins[:, ::-1]
    flipped = dict(height=h, dna=d, inscene=ins)
    rows = np.flatnonzero(d.any(1))
    molecule_height = rows.max() - rows.min() + 1
    total = int(d.sum())
    case = None
    for _ in range(int(s["whole_molecule_tries"])):
        pad = int(rng.integers(pad_lo, pad_hi + 1))
        fraction = tbsim.draw_band_fraction(
            band_percent, rng, tbsim.TRAIN_BAND_PERCENT
        )
        band = max(2, pad + int(round(fraction * molecule_height)))
        jitter = rng.uniform(*jitter_range)
        case = tbsim.extract_canvas(flipped, pad, band, centre_jitter=jitter)
        if int(case["dna"].sum()) == total:
            return case
    return case


@functools.lru_cache(maxsize=64)
def _cached_scene(path: str) -> dict[str, Any]:
    """Load a scene once and keep it in memory (64 most recent).

    Parameters
    ----------
    path: str
        Scene file.

    Returns
    -------
    dict[str, Any]
        The scene (see ``tbsim.load_scene``).

    Examples
    --------
    >>> import topband_learning_helpers as tbl

    >>> path = "assets/reference-scenes/scenes/validation_000.npz"
    >>> tbl._cached_scene(path) is tbl._cached_scene(path)
    True

    """

    return tbsim.load_scene(path)


def manifest_records(
    manifest: pd.DataFrame,
    split: str,
    passing_only: bool = True,
) -> list[dict[str, Any]]:
    """Rows of one split as plain dictionaries for a DeepTrack source.

    Parameters
    ----------
    manifest: pd.DataFrame
        Output of ``tbsim.load_manifest``.
    split: str
        "train", "validation" or "test".
    passing_only: bool, optional
        Keep only frames whose target passes the filter (the article
        trains and validates acceptance on these). Defaults to `True`.

    Returns
    -------
    list[dict[str, Any]]
        One dictionary per frame.

    Raises
    ------
    ValueError
        If no frame is left.

    Examples
    --------
    >>> import topband_simulation_helpers as tbsim
    >>> import topband_learning_helpers as tbl

    >>> m = tbsim.load_manifest("assets/reference-scenes/manifest.csv")
    >>> len(tbl.manifest_records(m, "validation"))
    24

    """

    rows = manifest[manifest.split == split]
    if passing_only:
        rows = rows[rows.target_passes_filter.astype(bool)]
    if rows.empty:
        raise ValueError(
            f"No {split} frames"
            + (" whose target passes the filter" if passing_only else "")
        )
    return rows.to_dict("records")


def _load_frame_case(
    row: dict[str, Any],
    training: bool,
    band_percent: tbsim.BandSpec,
    settings: dict[str, Any],
    config: dict[str, Any],
    seed: int,
) -> dict[str, np.ndarray]:
    """Model tensors of one manifest row (DeepTrack pipeline function).

    Parameters
    ----------
    row: dict[str, Any]
        Manifest row (scene path, rotation angle, band share).
    training: bool
        Random training canvas (`True`) or the row's evaluation band.
    band_percent: float | list[float] | tuple[float, float] | None
        Training band setting.
    settings: dict[str, Any]
        Training settings.
    config: dict[str, Any]
        Model settings.
    seed: int
        Seed of this draw.

    Returns
    -------
    dict[str, np.ndarray]
        ``target`` (2, S, S), ``condition`` (4, S, S) and ``truth``
        (1, S, S), float32.

    Examples
    --------
    >>> import topband_simulation_helpers as tbsim
    >>> import topband_learning_helpers as tbl

    >>> m = tbsim.load_manifest("assets/reference-scenes/manifest.csv")
    >>> row = tbl.manifest_records(m, "validation")[0]
    >>> out = tbl._load_frame_case(row, False, None, tbl.TRAINING_DEFAULTS,
    ...                            tbl.MODEL_DEFAULTS, 0)
    >>> out["condition"].shape
    (4, 192, 192)

    """

    scene = _cached_scene(str(row["scene_path"]))
    frame = tbsim.scene_frame(scene, float(row["theta"]))
    rng = np.random.default_rng(seed)
    if training:
        case = training_case(frame, band_percent, rng, settings)
        gain = rng.uniform(*settings["height_gain"])
    else:
        case = tbsim.evaluation_case(frame, float(row["band_fraction"]))
        gain = 1.0
    target, truth, condition = case_tensors([case], "cpu", [gain], config)
    return dict(
        target=target[0].numpy(),
        condition=condition[0].numpy(),
        truth=truth[0].numpy(),
    )


def build_pipeline(
    source: Any,
    training: bool = False,
    band_percent: tbsim.BandSpec = None,
    settings: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
    seed: int = 260918,
) -> Any:
    """Lazy DeepTrack pipeline from manifest rows to model arrays.

    The pipeline is ``dt.Value(source.samples) >> dt.Lambda(load)``.
    Evaluated on one row of ``source`` (a ``dt.sources.Source`` of
    manifest rows), it reads the scene, builds the rotated frame, cuts a
    band and returns the model's target, condition and true DNA mask,
    channels last as DeepTrack expects; ``dt.pytorch.Dataset`` moves
    the channels first. Nothing is loaded until a row is requested.
    Training rows get a new random band, flip, shift and height gain
    every time; other rows use the row's band share by the real-data
    rule.

    Parameters
    ----------
    source: Any
        ``dt.sources.Source(samples=rows)`` with manifest rows (see
        :func:`manifest_records`).
    training: bool, optional
        Random training canvases. Defaults to `False`.
    band_percent: float | list[float] | tuple[float, float] | None, optional
        Training band setting in percent. Defaults to `None` (10-90 %).
    settings: dict[str, Any] | None, optional
        Training settings. Defaults to `None` (``TRAINING_DEFAULTS``).
    config: dict[str, Any] | None, optional
        Model settings. Defaults to `None` (``MODEL_DEFAULTS``).
    seed: int, optional
        Seed of the random draws. Defaults to 260918.

    Returns
    -------
    Any
        The DeepTrack pipeline; ``pipeline(source[i])`` returns the
        target ``(S, S, 2)``, condition ``(S, S, 4)`` and true mask
        ``(S, S, 1)`` (float32, S the canvas side).

    Examples
    --------
    >>> import deeptrack as dt
    >>> import topband_simulation_helpers as tbsim
    >>> import topband_learning_helpers as tbl

    >>> m = tbsim.load_manifest("assets/reference-scenes/manifest.csv")
    >>> source = dt.sources.Source(samples=tbl.manifest_records(m, "test"))
    >>> pipeline = tbl.build_pipeline(source)
    >>> target, condition, truth = pipeline(source[0])
    >>> target.shape, condition.shape, truth.shape
    ((192, 192, 2), (192, 192, 4), (192, 192, 1))
    >>> data = dt.pytorch.Dataset(pipeline, inputs=source)
    >>> len(data), tuple(data[0][1].shape)
    (7, (4, 192, 192))

    """

    settings = TRAINING_DEFAULTS if settings is None else settings
    config = MODEL_DEFAULTS if config is None else config
    rng = np.random.default_rng(seed)

    def load(row: dict[str, Any]) -> tuple[np.ndarray, ...]:
        draw_seed = int(rng.integers(1, 2**31 - 1)) if training else seed
        arrays = _load_frame_case(
            row, training, band_percent, settings, config, draw_seed
        )
        return tuple(
            np.ascontiguousarray(np.moveaxis(arrays[key], 0, -1))
            for key in ("target", "condition", "truth")
        )

    return dt.Value(source.samples) >> dt.Lambda(function=lambda: load)


def evaluation_cases(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Canvases of manifest rows with their evaluation bands.

    Parameters
    ----------
    records: list[dict[str, Any]]
        Manifest rows (see :func:`manifest_records`).

    Returns
    -------
    list[dict[str, Any]]
        One canvas per row, cut by the real-data rule with the row's
        band share.

    Examples
    --------
    >>> import topband_simulation_helpers as tbsim
    >>> import topband_learning_helpers as tbl

    >>> m = tbsim.load_manifest("assets/reference-scenes/manifest.csv")
    >>> cases = tbl.evaluation_cases(tbl.manifest_records(m, "test")[:2])
    >>> [c["fraction"] for c in cases]
    [0.4, 0.4]

    """

    cases = []
    for row in records:
        frame = tbsim.scene_frame(
            _cached_scene(str(row["scene_path"])), float(row["theta"])
        )
        cases.append(
            tbsim.evaluation_case(frame, float(row["band_fraction"]))
        )
    return cases


@_default_style
def plot_samples(
    training: Any,
    validation: Any,
    index: int = 0,
    repeats: int = 3,
) -> plt.Figure:
    """Show what the data loaders give the network.

    Top row: the same training frame loaded ``repeats`` times, each time
    with a new random band, flip, shift and height gain. Bottom row: a
    validation frame with its fixed band. Each panel shows the measured
    band (heights) over the target DNA (grey).

    Parameters
    ----------
    training: Any
        Training ``dt.pytorch.Dataset`` (random canvases, ``replace``).
    validation: Any
        Validation ``dt.pytorch.Dataset``.
    index: int, optional
        Frame shown. Defaults to 0.
    repeats: int, optional
        Training draws shown. Defaults to 3.

    Returns
    -------
    plt.Figure
        The figure.

    Examples
    --------
    >>> import deeptrack as dt
    >>> import topband_simulation_helpers as tbsim
    >>> import topband_learning_helpers as tbl

    >>> m = tbsim.load_manifest("assets/reference-scenes/manifest.csv")
    >>> source = dt.sources.Source(samples=tbl.manifest_records(m, "test"))
    >>> train = dt.pytorch.Dataset(tbl.build_pipeline(source, training=True),
    ...                            inputs=source, replace=True)
    >>> valid = dt.pytorch.Dataset(tbl.build_pipeline(source), inputs=source)
    >>> fig = tbl.plot_samples(train, valid, repeats=2)
    >>> len(fig.axes)
    4

    """

    fig, axes = plt.subplots(
        2, repeats, figsize=(3.2 * repeats, 6.4), squeeze=False
    )
    extent = (0, tbsim.CANVAS_PX * tbsim.FRAME_NM_PER_PIXEL) * 2
    for row, (data, label) in enumerate(
        ((training, "Training draw"), (validation, "Validation"))
    ):
        for k in range(repeats):
            ax = axes[row, k]
            if row == 1 and k > 0:
                ax.axis("off")
                continue
            target, condition, _ = (x.numpy() for x in data[index])
            observed = condition[1] > 0.5
            ax.imshow(
                target[1] > 0,
                cmap="Greys",
                vmin=0,
                vmax=2.5,
                origin="lower",
                extent=extent,
            )
            height = np.where(observed, condition[0], np.nan)
            ax.imshow(
                height,
                cmap="afmhot",
                vmin=-1.2,
                vmax=0.6,
                origin="lower",
                extent=extent,
            )
            band_nm = int(observed.any(1).sum()) * tbsim.FRAME_NM_PER_PIXEL
            name = f"{label} {k + 1}" if row == 0 else label
            ax.set_title(f"{name}: band {band_nm:.0f} nm", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# Model, training and curves
# ----------------------------------------------------------------------------


def build_model(config: dict[str, Any] | None = None) -> torch.nn.Module:
    """A new top-band network (``diff.ConditionalUNet``).

    Parameters
    ----------
    config: dict[str, Any] | None, optional
        Model settings. Defaults to `None` (``MODEL_DEFAULTS``: 12 M
        parameters at 192 x 192 pixels).

    Returns
    -------
    torch.nn.Module
        The untrained network.

    Raises
    ------
    ValueError
        If the canvas size differs from the current model grid
        (``tbsim.configure_frames``).

    Examples
    --------
    >>> import topband_learning_helpers as tbl

    >>> small = dict(tbl.MODEL_DEFAULTS, base_channels=8)
    >>> sum(p.numel() for p in tbl.build_model(small).parameters()) < 1e6
    True

    """

    config = dict(MODEL_DEFAULTS if config is None else config)
    if int(config["resolution"]) != tbsim.CANVAS_PX:
        raise ValueError(
            f"resolution {config['resolution']} differs from the canvas "
            f"({tbsim.CANVAS_PX} px, section 1.2)"
        )
    return diff.ConditionalUNet(config)


def load_model(
    path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load the top-band network with its EMA weights.

    Parameters
    ----------
    path: str | Path
        Checkpoint (``checkpoints/diffusion/topband_ema.pt`` or a
        ``best_ema.pt`` saved by :class:`TopBandDiffusion`).
    device: torch.device | str, optional
        Device of the network. Defaults to "cpu".

    Returns
    -------
    tuple[torch.nn.Module, dict[str, Any]]
        The network (evaluation mode) and the checkpoint's other entries
        (``config``, ``step``, ``val_loss``, ...).

    Raises
    ------
    FileNotFoundError
        If the checkpoint does not exist.

    Examples
    --------
    >>> import topband_learning_helpers as tbl

    >>> model, info = tbl.load_model("checkpoints/diffusion/topband_ema.pt")
    >>> info["config"]["resolution"], round(info["val_loss"], 4)
    (192, 0.0286)

    """

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No checkpoint at {path.as_posix()}")
    return diff.load_diffusion_model(path, device)


def checkpoint_config(
    config: dict[str, Any],
    info: dict[str, Any],
) -> dict[str, Any]:
    """Settings to use with a loaded network.

    The network keeps the settings it was trained with
    (``NETWORK_KEYS``: grid, architecture, noise distribution and
    scales; a checkpoint without ``nm_per_pixel`` is the article's
    2 nm per pixel); the sampler settings (``SAMPLER_KEYS``) come from
    ``config``. Settings of ``config`` that the checkpoint overrides
    are printed.

    Parameters
    ----------
    config: dict[str, Any]
        The notebook's model settings.
    info: dict[str, Any]
        Checkpoint entries from :func:`load_model`.

    Returns
    -------
    dict[str, Any]
        The merged settings.

    Raises
    ------
    ValueError
        If the checkpoint's grid differs from the current model grid.

    Examples
    --------
    >>> import topband_learning_helpers as tbl

    >>> _, info = tbl.load_model("checkpoints/diffusion/topband_ema.pt")
    >>> merged = tbl.checkpoint_config(
    ...     dict(tbl.MODEL_DEFAULTS, sample_steps=32), info)
    >>> merged["sample_steps"], merged["nm_per_pixel"]
    (32, 2.0)

    """

    saved = dict(info["config"])
    saved.setdefault("nm_per_pixel", tbsim.ARTICLE_NM_PER_PIXEL)
    grid = (float(saved["nm_per_pixel"]), int(saved["resolution"]))
    if grid != (tbsim.FRAME_NM_PER_PIXEL, tbsim.CANVAS_PX):
        raise ValueError(
            f"The checkpoint works at {grid[0]:g} nm/px on a {grid[1]} px "
            f"canvas; set MODEL_NM_PER_PIXEL and CANVAS_PX (section 1.2) "
            f"to these values, or train a new model."
        )
    changed = [
        k for k in NETWORK_KEYS if k in config and config[k] != saved.get(k)
    ]
    if changed:
        print(
            "Using the checkpoint's values of " + ", ".join(changed)
            + " (the network was trained with them)."
        )
    merged = dict(saved)
    merged.update({k: config[k] for k in SAMPLER_KEYS if k in config})
    return merged


def lightning_precision(
    dtype: torch.dtype | None,
) -> Literal["bf16-mixed", "32-true"]:
    """Lightning precision setting for an autocast type.

    Parameters
    ----------
    dtype: torch.dtype | None
        Autocast type from :func:`device_and_precision`.

    Returns
    -------
    "bf16-mixed" | "32-true"
        bfloat16 autocast (as in the article) or float32.

    Examples
    --------
    >>> import torch
    >>> import topband_learning_helpers as tbl

    >>> tbl.lightning_precision(torch.bfloat16), tbl.lightning_precision(None)
    ('bf16-mixed', '32-true')

    """

    return "bf16-mixed" if dtype == torch.bfloat16 else "32-true"


def resume_checkpoint(run_dir: str | Path) -> str | None:
    """The Lightning checkpoint to resume a training run from.

    Parameters
    ----------
    run_dir: str | Path
        Folder of the run.

    Returns
    -------
    str | None
        Path of ``last.ckpt`` if it exists, otherwise `None` (start a
        new run).

    Examples
    --------
    >>> import topband_learning_helpers as tbl

    >>> tbl.resume_checkpoint("no_such_run") is None
    True

    """

    last = Path(run_dir) / "last.ckpt"
    return str(last) if last.is_file() else None


def learning_rate(step: int, total: int, base: float, warmup: int) -> float:
    """Learning rate with linear warm-up and cosine decay to 10 %.

    Parameters
    ----------
    step: int
        Current step (from 0).
    total: int
        Total number of steps.
    base: float
        Peak learning rate.
    warmup: int
        Warm-up steps.

    Returns
    -------
    float
        The learning rate.

    Examples
    --------
    >>> import topband_learning_helpers as tbl

    >>> [round(tbl.learning_rate(s, 100, 1.0, 10), 3) for s in (0, 9, 100)]
    [0.1, 1.0, 0.1]

    """

    if step < warmup:
        return base * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(total - warmup, 1))
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


class TopBandDiffusion(dl.Application):
    """Deeplay application that trains the top-band network (EDM).

    The article's recipe as a Lightning module run by ``dl.Trainer``:
    the EDM loss on the hidden heights and the whole SDF
    (``diff.loss_diffusion``), AdamW with linear warm-up and cosine
    decay to 10 % (per step), and an exponential moving average (EMA)
    of the weights with decay ``min(ema_decay, (step + 1) / (step +
    10))``. Gradient clipping and bfloat16 autocast are set on the
    trainer (``gradient_clip_val``, ``precision``). Each validation run
    computes the EMA network's loss with fixed noise; during
    ``trainer.fit`` it also records a row of ``training_history``,
    measures the filter acceptance of ``probe_cases`` every
    ``probe_every`` steps, saves the EMA weights with the lowest
    validation loss as ``run_dir/best_ema.pt`` (the format of
    :func:`load_model`) and the full state as ``run_dir/last.ckpt``
    (resume with ``trainer.fit(..., ckpt_path=...)``). Validation runs
    every ``validate_every`` steps, so ``steps`` should be a multiple of
    it (article: 40,000 and 1,000). ``trainer.test`` gives the same loss
    on test data.

    Parameters
    ----------
    model: torch.nn.Module
        The network (``diff.ConditionalUNet``), new or loaded.
    config: dict[str, Any]
        Model settings.
    settings: dict[str, Any] | None, optional
        Training settings. Defaults to `None` (``TRAINING_DEFAULTS``).
    run_dir: str | Path | None, optional
        Folder for checkpoints and ``training_history.json``. Defaults
        to `None` (nothing is saved).
    probe_cases: list[dict[str, Any]] | None, optional
        Validation canvases for the acceptance probe. Defaults to `None`
        (no probe).
    filter_config: dict[str, Any] | None, optional
        Molecule-filter settings. Defaults to `None` (article).
    optimizer: Any, optional
        Deeplay optimizer. Defaults to `None` (``dl.AdamW`` with the
        settings' learning rate and weight decay).
    **kwargs: Any
        Passed to ``dl.Application``.

    Attributes
    ----------
    model: torch.nn.Module
        The trained network.
    ema: torch.nn.Module
        Its exponential moving average, used for validation and sampling.
    model_config: dict[str, Any]
        Model settings.
    training_settings: dict[str, Any]
        Training settings.
    training_history: list[dict[str, Any]]
        One row per validation: step, training and validation loss,
        learning rate, minutes and (when probed) acceptance.
    best_val_loss: float
        Lowest validation loss so far.

    Methods
    -------
    `forward(state, condition, sigma) -> torch.Tensor`
        EDM denoiser output of the network.
    `configure_optimizers() -> dict[str, Any]`
        AdamW and the per-step learning-rate schedule.
    `training_step(batch, batch_idx) -> torch.Tensor`
        EDM loss of one batch.
    `validation_step(batch, batch_idx) -> torch.Tensor`
        EDM loss of the EMA network, fixed noise.
    `test_step(batch, batch_idx) -> torch.Tensor`
        The same on test data (``trainer.test``).
    `on_train_start()`, `on_train_batch_end(...)`,
    `on_validation_epoch_start()`, `on_validation_epoch_end()`,
    `on_validation_end()`, `on_test_epoch_start()`,
    `on_test_epoch_end()`, `on_save_checkpoint(checkpoint)`,
    `on_load_checkpoint(checkpoint)`
        Lightning hooks: noise seeds, EMA, history, checkpoints.

    Examples
    --------
    >>> import deeplay as dl
    >>> import deeptrack as dt
    >>> import topband_simulation_helpers as tbsim
    >>> import topband_learning_helpers as tbl

    Two training steps of a small network on CPU:

    >>> m = tbsim.load_manifest("assets/reference-scenes/manifest.csv")
    >>> source = dt.sources.Source(samples=tbl.manifest_records(m, "test"))
    >>> data = dt.pytorch.Dataset(tbl.build_pipeline(source), inputs=source)
    >>> loader = dl.DataLoader(data, batch_size=2)
    >>> config = dict(tbl.MODEL_DEFAULTS, base_channels=8)
    >>> settings = dict(tbl.TRAINING_DEFAULTS, steps=2, validate_every=2)
    >>> app = tbl.TopBandDiffusion(tbl.build_model(config), config,
    ...                            settings).create()
    >>> trainer = dl.Trainer(max_steps=2, val_check_interval=2,
    ...                      check_val_every_n_epoch=None,
    ...                      limit_val_batches=1, accelerator="cpu",
    ...                      logger=False, enable_checkpointing=False,
    ...                      enable_progress_bar=False,
    ...                      enable_model_summary=False)
    >>> trainer.fit(app, loader, loader)  # doctest: +ELLIPSIS
    step 2: ...
    >>> len(app.training_history), int(app.global_step)
    (1, 2)

    """

    model: torch.nn.Module
    ema: torch.nn.Module
    model_config: dict[str, Any]
    training_settings: dict[str, Any]
    training_history: list[dict[str, Any]]
    best_val_loss: float

    def __init__(
        self: TopBandDiffusion,
        model: torch.nn.Module,
        config: dict[str, Any],
        settings: dict[str, Any] | None = None,
        run_dir: str | Path | None = None,
        probe_cases: list[dict[str, Any]] | None = None,
        filter_config: dict[str, Any] | None = None,
        optimizer: Any = None,
        **kwargs: Any,
    ) -> None:
        """Set up the application.

        Parameters
        ----------
        model: torch.nn.Module
            The network.
        config: dict[str, Any]
            Model settings.
        settings: dict[str, Any] | None, optional
            Training settings. Defaults to `None`.
        run_dir: str | Path | None, optional
            Output folder. Defaults to `None`.
        probe_cases: list[dict[str, Any]] | None, optional
            Canvases of the acceptance probe. Defaults to `None`.
        filter_config: dict[str, Any] | None, optional
            Molecule-filter settings. Defaults to `None`.
        optimizer: Any, optional
            Deeplay optimizer. Defaults to `None` (AdamW).
        **kwargs: Any
            Passed to ``dl.Application``.

        """

        settings = dict(TRAINING_DEFAULTS if settings is None else settings)
        super().__init__(
            optimizer=optimizer
            or dl.AdamW(
                lr=float(settings["learning_rate"]),
                weight_decay=float(settings["weight_decay"]),
            ),
            **kwargs,
        )
        self.model = model
        self.ema = copy.deepcopy(model).eval().requires_grad_(False)
        self.model_config = dict(config)
        self.training_settings = settings
        self.run_dir = None if run_dir is None else Path(run_dir)
        self.probe_cases = probe_cases
        self.filter_config = filter_config
        self.training_history = []
        self.best_val_loss = float("inf")
        self._running: list[float] = []
        self._val_losses: list[float] = []
        self._started = time.time()
        self._generator: torch.Generator | None = None
        self._val_generator: torch.Generator | None = None
        if int(settings["steps"]) % int(settings["validate_every"]):
            print(
                "Note: steps is not a multiple of validate_every; the last "
                "steps after the final validation are not validated."
            )

    def forward(
        self: TopBandDiffusion,
        state: torch.Tensor,
        condition: torch.Tensor,
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        """EDM denoiser output of the network.

        Parameters
        ----------
        state: torch.Tensor
            Noisy state ``(B, 2, S, S)``.
        condition: torch.Tensor
            Condition ``(B, 4, S, S)``.
        sigma: torch.Tensor
            Noise level per sample ``(B,)``.

        Returns
        -------
        torch.Tensor
            The denoised state ``(B, 2, S, S)``.

        Examples
        --------
    >>> import torch
    >>> import topband_learning_helpers as tbl

    >>> config = dict(tbl.MODEL_DEFAULTS, base_channels=8)
    >>> app = tbl.TopBandDiffusion(tbl.build_model(config), config).create()

        >>> x = torch.zeros(1, 2, 192, 192)
        >>> tuple(app(x, torch.ones(1, 4, 192, 192), torch.ones(1)).shape)
        (1, 2, 192, 192)

        """

        return diff.edm_denoise(
            self.model, state, condition, sigma, self.model_config
        )

    def configure_optimizers(self: TopBandDiffusion) -> dict[str, Any]:
        """AdamW on the network and the per-step learning-rate schedule.

        Returns
        -------
        dict[str, Any]
            Lightning's ``optimizer`` and ``lr_scheduler`` entries; the
            first step uses the warm-up rate of step 1.

        Examples
        --------
    >>> import torch
    >>> import topband_learning_helpers as tbl

    >>> config = dict(tbl.MODEL_DEFAULTS, base_channels=8)
    >>> app = tbl.TopBandDiffusion(tbl.build_model(config), config).create()

        >>> optim = app.configure_optimizers()
        >>> group = optim["optimizer"].param_groups[0]
        >>> type(optim["optimizer"]).__name__, round(group["lr"], 12)
        ('AdamW', 4e-07)

        """

        optimizer = self.create_optimizer_with_params(
            self.optimizer, self.model.parameters()
        )
        s = self.training_settings
        total, base = int(s["steps"]), float(s["learning_rate"])
        warmup = int(s["warmup_steps"])
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda k: learning_rate(k + 1, total, base, warmup) / base,
        )
        return dict(
            optimizer=optimizer,
            lr_scheduler=dict(scheduler=schedule, interval="step"),
        )

    def on_train_start(self: TopBandDiffusion) -> None:
        """Seed the training noise (resumed runs continue the seeds).

        Returns
        -------
        None
            The noise generator is set.

        Examples
        --------
    >>> import torch
    >>> import topband_learning_helpers as tbl

    >>> config = dict(tbl.MODEL_DEFAULTS, base_channels=8)
    >>> app = tbl.TopBandDiffusion(tbl.build_model(config), config).create()

        >>> app.on_train_start()
        >>> app._generator.initial_seed()
        260935

        """

        step = int(self.global_step)
        torch.manual_seed(int(self.model_config["seed"]) + step)
        self._generator = torch.Generator(device=self.device).manual_seed(
            int(self.model_config["seed"]) + 17 + step
        )
        self._started, self._running = time.time(), []

    def training_step(
        self: TopBandDiffusion,
        batch: tuple[torch.Tensor, ...],
        batch_idx: int,
    ) -> torch.Tensor:
        """EDM loss of one batch.

        Parameters
        ----------
        batch: tuple[torch.Tensor, ...]
            Target, condition and true mask.
        batch_idx: int
            Index of the batch.

        Returns
        -------
        torch.Tensor
            The loss.

        Examples
        --------
    >>> import torch
    >>> import topband_learning_helpers as tbl

    >>> config = dict(tbl.MODEL_DEFAULTS, base_channels=8)
    >>> app = tbl.TopBandDiffusion(tbl.build_model(config), config).create()
    >>> batch = (torch.zeros(2, 2, 192, 192), torch.ones(2, 4, 192, 192),
    ...          torch.zeros(2, 1, 192, 192))

        >>> app.on_train_start()
        >>> float(app.training_step(batch, 0).detach()) > 0
        True

        """

        target, condition, _ = batch
        loss = diff.loss_diffusion(
            self.model, target, condition, self.model_config, self._generator
        )
        self._running.append(float(loss.detach()))
        self.log(
            "train_loss", loss, on_step=True, prog_bar=True,
            batch_size=len(target),
        )
        return loss

    def on_train_batch_end(
        self: TopBandDiffusion,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        """Update the EMA after each optimizer step.

        Parameters
        ----------
        outputs: Any
            Output of ``training_step``.
        batch: Any
            The batch.
        batch_idx: int
            Index of the batch.

        Returns
        -------
        None
            The EMA weights move towards the network's.

        Examples
        --------
    >>> import torch
    >>> import topband_learning_helpers as tbl

    >>> config = dict(tbl.MODEL_DEFAULTS, base_channels=8)
    >>> app = tbl.TopBandDiffusion(tbl.build_model(config), config).create()

        At step 0 the EMA moves 90 % of the way (decay 0.1):

        >>> with torch.no_grad():
        ...     for p in app.model.parameters():
        ...         _ = p.add_(1.0)
        >>> app.on_train_batch_end(None, None, 0)
        >>> a, b = next(app.model.parameters()), next(app.ema.parameters())
        >>> round(float((a - b).detach().abs().max()), 3)
        0.1

        """

        step = int(self.global_step)
        decay = min(
            float(self.training_settings["ema_decay"]),
            (step + 1) / (step + 10),
        )
        with torch.no_grad():
            for a, b in zip(self.ema.parameters(), self.model.parameters()):
                a.lerp_(b, 1 - decay)

    def on_validation_epoch_start(self: TopBandDiffusion) -> None:
        """Use the same validation noise every time.

        Returns
        -------
        None
            The validation noise generator is reset.

        Examples
        --------
    >>> import torch
    >>> import topband_learning_helpers as tbl

    >>> config = dict(tbl.MODEL_DEFAULTS, base_channels=8)
    >>> app = tbl.TopBandDiffusion(tbl.build_model(config), config).create()

        >>> app.on_validation_epoch_start()
        >>> app._val_generator.initial_seed()
        904

        """

        self._val_generator = torch.Generator(device=self.device).manual_seed(
            904
        )
        self._val_losses = []

    def validation_step(
        self: TopBandDiffusion,
        batch: tuple[torch.Tensor, ...],
        batch_idx: int,
    ) -> torch.Tensor:
        """EDM loss of the EMA network on one batch (fixed noise).

        Parameters
        ----------
        batch: tuple[torch.Tensor, ...]
            Target, condition and true mask.
        batch_idx: int
            Index of the batch.

        Returns
        -------
        torch.Tensor
            The loss.

        Examples
        --------
    >>> import torch
    >>> import topband_learning_helpers as tbl

    >>> config = dict(tbl.MODEL_DEFAULTS, base_channels=8)
    >>> app = tbl.TopBandDiffusion(tbl.build_model(config), config).create()
    >>> batch = (torch.zeros(2, 2, 192, 192), torch.ones(2, 4, 192, 192),
    ...          torch.zeros(2, 1, 192, 192))

        >>> app.on_validation_epoch_start()
        >>> with torch.no_grad():
        ...     loss = app.validation_step(batch, 0)
        >>> float(loss) > 0, len(app._val_losses)
        (True, 1)

        """

        target, condition, _ = batch
        loss = diff.loss_diffusion(
            self.ema, target, condition, self.model_config,
            self._val_generator,
        )
        self._val_losses.append(float(loss))
        return loss

    def on_validation_epoch_end(self: TopBandDiffusion) -> None:
        """Log the validation loss; while fitting, record and save.

        Returns
        -------
        None
            ``val_loss`` is logged; during ``trainer.fit`` a history row
            is added and ``best_ema.pt`` and the history are saved.

        Examples
        --------
    >>> import deeplay as dl
    >>> import deeptrack as dt
    >>> import topband_simulation_helpers as tbsim
    >>> import topband_learning_helpers as tbl

    >>> m = tbsim.load_manifest("assets/reference-scenes/manifest.csv")
    >>> source = dt.sources.Source(samples=tbl.manifest_records(m, "test"))
    >>> data = dt.pytorch.Dataset(tbl.build_pipeline(source), inputs=source)
    >>> loader = dl.DataLoader(data, batch_size=4)
    >>> config = dict(tbl.MODEL_DEFAULTS, base_channels=8)
    >>> app = tbl.TopBandDiffusion(tbl.build_model(config), config).create()
    >>> trainer = dl.Trainer(accelerator="cpu", logger=False,
    ...                      enable_progress_bar=False,
    ...                      enable_model_summary=False)

        >>> result = trainer.validate(app, loader, verbose=False)
        >>> result[0]["val_loss"] > 0, app.training_history
        (True, [])

        """

        loss = (
            float(np.mean(self._val_losses)) if self._val_losses else math.nan
        )
        self.log("val_loss", loss, prog_bar=True)
        if self.trainer.sanity_checking or self.trainer.state.fn != "fit":
            return
        s, step = self.training_settings, int(self.global_step)
        row = dict(
            step=step,
            train_loss=float(np.mean(self._running)) if self._running
            else math.nan,
            validation_loss=loss,
            lr=learning_rate(
                step, s["steps"], s["learning_rate"], s["warmup_steps"]
            ),
            minutes=round((time.time() - self._started) / 60, 2),
        )
        self._running = []
        if self.probe_cases and (
            step % s["probe_every"] == 0 or step == s["steps"]
        ):
            table = acceptance_table(
                self.ema,
                self.probe_cases,
                self.model_config,
                s["probe_draws"],
                self.filter_config,
                seed=5000,
            )
            row["probe_acceptance"] = float(
                table.accepted.sum() / table.drawn.sum()
            )
        self.training_history.append(row)
        print(
            f"step {step}: "
            + ", ".join(f"{k} {v:.4g}" for k, v in row.items() if k != "step")
        )
        if self.run_dir is None:
            return
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if loss < self.best_val_loss:
            self.best_val_loss = loss
            torch.save(
                dict(
                    ema=self.ema.state_dict(),
                    config=self.model_config,
                    step=step,
                    val_loss=loss,
                    mode="diffusion",
                    protocol=dict(settings=s),
                ),
                self.run_dir / "best_ema.pt",
            )
        (self.run_dir / "training_history.json").write_text(
            json.dumps(self.training_history, indent=1)
        )

    def on_test_epoch_start(self: TopBandDiffusion) -> None:
        """Use the validation noise for the test loss too.

        Returns
        -------
        None
            The noise generator is reset.

        Examples
        --------
    >>> import torch
    >>> import topband_learning_helpers as tbl

    >>> config = dict(tbl.MODEL_DEFAULTS, base_channels=8)
    >>> app = tbl.TopBandDiffusion(tbl.build_model(config), config).create()

        >>> app.on_test_epoch_start()
        >>> app._val_generator.initial_seed()
        904

        """

        self.on_validation_epoch_start()

    def test_step(
        self: TopBandDiffusion,
        batch: tuple[torch.Tensor, ...],
        batch_idx: int,
    ) -> torch.Tensor:
        """EDM loss of the EMA network on one test batch (fixed noise).

        Parameters
        ----------
        batch: tuple[torch.Tensor, ...]
            Target, condition and true mask.
        batch_idx: int
            Index of the batch.

        Returns
        -------
        torch.Tensor
            The loss.

        Examples
        --------
    >>> import torch
    >>> import topband_learning_helpers as tbl

    >>> config = dict(tbl.MODEL_DEFAULTS, base_channels=8)
    >>> app = tbl.TopBandDiffusion(tbl.build_model(config), config).create()
    >>> batch = (torch.zeros(2, 2, 192, 192), torch.ones(2, 4, 192, 192),
    ...          torch.zeros(2, 1, 192, 192))

        >>> app.on_test_epoch_start()
        >>> with torch.no_grad():
        ...     loss = app.test_step(batch, 0)
        >>> float(loss) > 0
        True

        """

        return self.validation_step(batch, batch_idx)

    def on_test_epoch_end(self: TopBandDiffusion) -> None:
        """Log the mean test loss.

        Returns
        -------
        None
            ``test_loss`` is logged.

        Examples
        --------
    >>> import deeplay as dl
    >>> import deeptrack as dt
    >>> import topband_simulation_helpers as tbsim
    >>> import topband_learning_helpers as tbl

    >>> m = tbsim.load_manifest("assets/reference-scenes/manifest.csv")
    >>> source = dt.sources.Source(samples=tbl.manifest_records(m, "test"))
    >>> data = dt.pytorch.Dataset(tbl.build_pipeline(source), inputs=source)
    >>> loader = dl.DataLoader(data, batch_size=4)
    >>> config = dict(tbl.MODEL_DEFAULTS, base_channels=8)
    >>> app = tbl.TopBandDiffusion(tbl.build_model(config), config).create()
    >>> trainer = dl.Trainer(accelerator="cpu", logger=False,
    ...                      enable_progress_bar=False,
    ...                      enable_model_summary=False)

        >>> trainer.test(app, loader, verbose=False)[0]["test_loss"] > 0
        True

        """

        loss = (
            float(np.mean(self._val_losses)) if self._val_losses else math.nan
        )
        self.log("test_loss", loss)

    def on_validation_end(self: TopBandDiffusion) -> None:
        """Save the full state after each validation while fitting.

        Returns
        -------
        None
            ``run_dir/last.ckpt`` is written during ``trainer.fit``.

        Examples
        --------
    >>> import deeplay as dl
    >>> import deeptrack as dt
    >>> import topband_simulation_helpers as tbsim
    >>> import topband_learning_helpers as tbl

    >>> m = tbsim.load_manifest("assets/reference-scenes/manifest.csv")
    >>> source = dt.sources.Source(samples=tbl.manifest_records(m, "test"))
    >>> data = dt.pytorch.Dataset(tbl.build_pipeline(source), inputs=source)
    >>> loader = dl.DataLoader(data, batch_size=4)
    >>> config = dict(tbl.MODEL_DEFAULTS, base_channels=8)
    >>> app = tbl.TopBandDiffusion(tbl.build_model(config), config).create()
    >>> trainer = dl.Trainer(accelerator="cpu", logger=False,
    ...                      enable_progress_bar=False,
    ...                      enable_model_summary=False)

        Outside ``trainer.fit`` nothing is saved:

        >>> app.run_dir = None
        >>> _ = trainer.validate(app, loader, verbose=False)
        >>> app.on_validation_end()

        """

        if (
            self.run_dir is not None
            and not self.trainer.sanity_checking
            and self.trainer.state.fn == "fit"
        ):
            self.trainer.save_checkpoint(self.run_dir / "last.ckpt")

    def on_save_checkpoint(
        self: TopBandDiffusion, checkpoint: dict[str, Any]
    ) -> None:
        """Store the history and the best loss with the checkpoint.

        Parameters
        ----------
        checkpoint: dict[str, Any]
            Lightning's checkpoint dictionary.

        Returns
        -------
        None
            ``checkpoint["topband"]`` holds the history and best loss.

        Examples
        --------
    >>> import torch
    >>> import topband_learning_helpers as tbl

    >>> config = dict(tbl.MODEL_DEFAULTS, base_channels=8)
    >>> app = tbl.TopBandDiffusion(tbl.build_model(config), config).create()

        >>> checkpoint = {}
        >>> app.on_save_checkpoint(checkpoint)
        >>> sorted(checkpoint["topband"])
        ['best', 'history']

        """

        checkpoint["topband"] = dict(
            history=self.training_history, best=self.best_val_loss
        )

    def on_load_checkpoint(
        self: TopBandDiffusion, checkpoint: dict[str, Any]
    ) -> None:
        """Restore the history and the best loss when resuming.

        Parameters
        ----------
        checkpoint: dict[str, Any]
            Lightning's checkpoint dictionary.

        Returns
        -------
        None
            The history and best loss are restored.

        Examples
        --------
    >>> import torch
    >>> import topband_learning_helpers as tbl

    >>> config = dict(tbl.MODEL_DEFAULTS, base_channels=8)
    >>> app = tbl.TopBandDiffusion(tbl.build_model(config), config).create()

        >>> app.on_load_checkpoint(dict(
        ...     topband=dict(history=[dict(step=1000)], best=0.03),
        ...     global_step=1000))
        Resumed at step 1000
        >>> app.best_val_loss, len(app.training_history)
        (0.03, 1)

        """

        state = checkpoint.get("topband", {})
        self.training_history = list(state.get("history", []))
        self.best_val_loss = float(state.get("best", float("inf")))
        print("Resumed at step", checkpoint.get("global_step"))


@_default_style
def plot_history(
    history: list[dict[str, Any]],
    title: str = "",
) -> plt.Figure:
    """Training curves: losses and filter acceptance per step.

    Parameters
    ----------
    history: list[dict[str, Any]]
        Rows with ``step``, ``train_loss``, ``validation_loss`` and,
        where measured, ``probe_acceptance``.
    title: str, optional
        Figure title. Defaults to "".

    Returns
    -------
    plt.Figure
        Left: training and validation loss (log scale) with the selected
        step marked; right: share of probe draws that pass the filter.

    Examples
    --------
    >>> import json
    >>> import topband_learning_helpers as tbl

    >>> history = json.load(open(
    ...     "checkpoints/diffusion/training_history.json"))
    >>> fig = tbl.plot_history(history, "article model")
    >>> len(fig.axes)
    2

    """

    table = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(table.step, table.train_loss, label="training")
    axes[0].plot(table.step, table.validation_loss, label="validation")
    best = table.loc[table.validation_loss.idxmin()]
    axes[0].axvline(
        best.step,
        color="grey",
        linestyle=":",
        label=f"selected (step {int(best.step):,})",
    )
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Training step")
    axes[0].set_ylabel("EDM loss")
    axes[0].legend()
    if "probe_acceptance" in table:
        probe = table.dropna(subset=["probe_acceptance"])
        axes[1].plot(probe.step, 100 * probe.probe_acceptance, "o-")
    axes[1].set_xlabel("Training step")
    axes[1].set_ylabel("Draws passing the filter (%)")
    axes[1].set_title("Filter acceptance on validation molecules")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# Sampling
# ----------------------------------------------------------------------------


@torch.no_grad()
def draw_configurations(
    model: torch.nn.Module,
    case: dict[str, Any],
    config: dict[str, Any],
    n_draws: int = 32,
    seed: int = 0,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw configurations for one canvas.

    A draw's DNA is where its SDF is positive (inside the scan); its
    heights are converted back to nm with the measured band put back.

    Parameters
    ----------
    model: torch.nn.Module
        The network.
    case: dict[str, Any]
        Canvas (see ``tbsim.extract_canvas``).
    config: dict[str, Any]
        Model settings.
    n_draws: int, optional
        Number of draws. Defaults to 32.
    seed: int, optional
        Seed of the draws. Defaults to 0.
    device: torch.device | None, optional
        Device. Defaults to `None` (the network's).
    dtype: torch.dtype | None, optional
        Autocast type. Defaults to `None`.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        DNA masks ``(n, S, S)`` and heights in nm ``(n, S, S)``.

    Examples
    --------
    >>> import topband_simulation_helpers as tbsim
    >>> import topband_learning_helpers as tbl

    >>> model, info = tbl.load_model("checkpoints/diffusion/topband_ema.pt")
    >>> cfg = dict(info["config"], sample_steps=2)
    >>> m = tbsim.load_manifest("assets/reference-scenes/manifest.csv")
    >>> scene = tbsim.load_scene(m.scene_path[0])
    >>> case = tbsim.evaluation_case(tbsim.scene_frame(scene, 0.0), 0.4)
    >>> masks, heights = tbl.draw_configurations(model, case, cfg, 2)
    >>> masks.shape, heights.dtype
    ((2, 192, 192), dtype('float32'))

    """

    device = device or next(model.parameters()).device
    _, _, condition = case_tensors([case], device, config=config)
    _, bg = to_model(case, config=config)
    with _autocast(device, dtype):
        x = diff.sample_diffusion(
            model, condition, config, samples=n_draws, seed=seed
        )
    x = x.float().cpu().numpy()
    masks = (x[:, 1] > 0) & case["inscene"][None]
    heights = (x[:, 0] + 1) * config["height_scale_nm"] + bg
    heights[:, case["observed"]] = case["height_nm"][case["observed"]]
    heights[:, ~case["inscene"]] = bg
    return masks, heights.astype(np.float32)


def draw_until_accepted(
    model: torch.nn.Module,
    case: dict[str, Any],
    config: dict[str, Any],
    n_accept: int = 10,
    max_draws: int = 6016,
    filter_config: dict[str, Any] | None = None,
    seed: int = 0,
    batch: int = 32,
    progress: bool = True,
) -> dict[str, Any]:
    """Draw in batches until ``n_accept`` configurations pass the filter.

    As in the article: batches of 32 plain draws (batch k seeded with
    ``seed + 7919 k``), every draw checked with the molecule filter,
    the first ``n_accept`` passing draws kept, no selection by contour.
    Drawing stops at ``max_draws``.

    Parameters
    ----------
    model: torch.nn.Module
        The network.
    case: dict[str, Any]
        Canvas.
    config: dict[str, Any]
        Model settings.
    n_accept: int, optional
        Configurations to keep. Defaults to 10.
    max_draws: int, optional
        Most draws (the article's 40 % test: 6,016). Defaults to 6016.
    filter_config: dict[str, Any] | None, optional
        Molecule-filter settings. Defaults to `None` (article).
    seed: int, optional
        Seed of the first batch. Defaults to 0.
    batch: int, optional
        Draws per batch. Defaults to 32.
    progress: bool, optional
        Print progress every 10 batches. Defaults to `True`.

    Returns
    -------
    dict[str, Any]
        ``masks`` and ``heights_nm`` of the accepted draws, their
        ``indices`` among all draws, ``flags`` (pass/fail of every
        draw), ``first_masks`` (the first 16 draws), ``drawn``, ``bg``
        and ``seconds``.

    Examples
    --------
    >>> import topband_simulation_helpers as tbsim
    >>> import topband_learning_helpers as tbl

    >>> model, info = tbl.load_model("checkpoints/diffusion/topband_ema.pt")
    >>> cfg = dict(info["config"], sample_steps=2)
    >>> m = tbsim.load_manifest("assets/reference-scenes/manifest.csv")
    >>> scene = tbsim.load_scene(m.scene_path[0])
    >>> case = tbsim.evaluation_case(tbsim.scene_frame(scene, 0.0), 0.4)
    >>> result = tbl.draw_until_accepted(model, case, cfg, 1, max_draws=2,
    ...                                  batch=2, progress=False)
    >>> result["drawn"], len(result["flags"])
    (2, 2)

    """

    device, dtype = device_and_precision()
    model = model.to(device)
    filter_config = filter_config or tbsim.filter_settings()
    _, bg = to_model(case, config=config)
    flags, first, masks, heights, indices = [], [], [], [], []
    drawn, k, started = 0, 0, time.time()
    while len(indices) < n_accept and drawn < max_draws:
        size = min(batch, max_draws - drawn)
        geo, h = draw_configurations(
            model, case, config, size, seed + 7919 * k, device, dtype
        )
        for i, g in enumerate(geo):
            ok = diff.passes_cropped(g, filter_config)
            flags.append(ok)
            if len(first) < 16:
                first.append(g)
            if ok and len(indices) < n_accept:
                masks.append(g)
                heights.append(h[i])
                indices.append(drawn + i)
        drawn += size
        k += 1
        if progress and k % 10 == 0:
            print(
                f"{drawn} drawn, {len(indices)} accepted "
                f"({time.time() - started:.0f} s)",
                flush=True,
            )

    def stack(arrays: list[np.ndarray], dtype: Any) -> np.ndarray:
        if not arrays:
            return np.zeros((0, tbsim.CANVAS_PX, tbsim.CANVAS_PX), dtype)
        return np.stack(arrays).astype(dtype)

    return dict(
        masks=stack(masks, bool),
        heights_nm=stack(heights, np.float32),
        indices=np.asarray(indices, int),
        flags=np.asarray(flags, bool),
        first_masks=stack(first, bool),
        drawn=int(drawn),
        bg=float(bg),
        seconds=float(time.time() - started),
    )


def acceptance_table(
    model: torch.nn.Module,
    cases: list[dict[str, Any]],
    config: dict[str, Any],
    draws: int = 8,
    filter_config: dict[str, Any] | None = None,
    seed: int = 5000,
) -> pd.DataFrame:
    """Share of draws that pass the filter, per canvas.

    Parameters
    ----------
    model: torch.nn.Module
        The network.
    cases: list[dict[str, Any]]
        Canvases.
    config: dict[str, Any]
        Model settings.
    draws: int, optional
        Draws per canvas. Defaults to 8.
    filter_config: dict[str, Any] | None, optional
        Molecule-filter settings. Defaults to `None` (article).
    seed: int, optional
        Seed of canvas k is ``seed + k``. Defaults to 5000.

    Returns
    -------
    pd.DataFrame
        One row per canvas: ``drawn`` and ``accepted``.

    Examples
    --------
    >>> import topband_simulation_helpers as tbsim
    >>> import topband_learning_helpers as tbl

    >>> model, info = tbl.load_model("checkpoints/diffusion/topband_ema.pt")
    >>> cfg = dict(info["config"], sample_steps=2)
    >>> m = tbsim.load_manifest("assets/reference-scenes/manifest.csv")
    >>> scene = tbsim.load_scene(m.scene_path[0])
    >>> case = tbsim.evaluation_case(tbsim.scene_frame(scene, 0.0), 0.4)
    >>> tbl.acceptance_table(model, [case], cfg, draws=2).drawn.tolist()
    [2]

    """

    device, dtype = device_and_precision()
    model = model.to(device)
    filter_config = filter_config or tbsim.filter_settings()
    rows = []
    for k, case in enumerate(cases):
        masks, _ = draw_configurations(
            model, case, config, draws, seed + k, device, dtype
        )
        accepted = sum(diff.passes_cropped(m, filter_config) for m in masks)
        rows.append(dict(case=k, drawn=draws, accepted=int(accepted)))
    return pd.DataFrame(rows)


@_default_style
def plot_preview(
    case: dict[str, Any],
    masks: np.ndarray,
    flags: np.ndarray,
    title: str = "",
    n_show: int = 6,
) -> plt.Figure:
    """Show the band, the true molecule and several draws.

    Parameters
    ----------
    case: dict[str, Any]
        Canvas.
    masks: np.ndarray
        Drawn DNA masks ``(n, S, S)``.
    flags: np.ndarray
        Whether each draw passes the filter.
    title: str, optional
        Figure title. Defaults to "".
    n_show: int, optional
        Draws shown. Defaults to 6.

    Returns
    -------
    plt.Figure
        Observed band, true molecule (simulated data) and the draws,
        each draw marked accepted (green frame) or rejected (red).

    Examples
    --------
    >>> import numpy as np
    >>> import topband_simulation_helpers as tbsim
    >>> import topband_learning_helpers as tbl

    >>> m = tbsim.load_manifest("assets/reference-scenes/manifest.csv")
    >>> scene = tbsim.load_scene(m.scene_path[0])
    >>> case = tbsim.evaluation_case(tbsim.scene_frame(scene, 0.0), 0.4)
    >>> fig = tbl.plot_preview(case, case["dna"][None], np.array([True]))
    >>> len(fig.axes)
    3

    """

    n = min(n_show, len(masks))
    fig, axes = plt.subplots(1, n + 2, figsize=(2.6 * (n + 2), 3))
    extent = (0, tbsim.CANVAS_PX * tbsim.FRAME_NM_PER_PIXEL) * 2
    band = np.where(case["observed"], case["height_nm"], np.nan)
    axes[0].imshow(
        band,
        cmap="afmhot",
        vmin=-0.5,
        vmax=3.5,
        origin="lower",
        extent=extent,
    )
    axes[0].set_title("Observed band")
    axes[1].imshow(case["dna"], cmap="gray", origin="lower", extent=extent)
    axes[1].set_title("True molecule")
    for k in range(n):
        ax = axes[k + 2]
        ax.imshow(masks[k], cmap="gray", origin="lower", extent=extent)
        colour = "seagreen" if flags[k] else "firebrick"
        ax.set_title(
            f"Draw {k + 1}: " f"{'accepted' if flags[k] else 'rejected'}",
            color=colour,
            fontsize=9,
        )
        for spine in ax.spines.values():
            spine.set_color(colour)
            spine.set_linewidth(3)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# Real data
# ----------------------------------------------------------------------------


def find_grains(
    height: np.ndarray,
    nm_per_pixel: float,
    threshold_nm: float = 0.7,
    min_area_nm2: float = 2000.0,
    max_area_nm2: float = 30000.0,
) -> np.ndarray:
    """Label molecule-sized structures above a height threshold.

    As TopoStats' absolute-threshold grain detection: pixels above
    ``threshold_nm`` form 8-connected grains, and grains outside the
    area range are dropped. The defaults are the article's relaxed-DNA
    settings.

    Parameters
    ----------
    height: np.ndarray
        Filtered heights in nm.
    nm_per_pixel: float
        Pixel size in nm.
    threshold_nm: float, optional
        Height threshold in nm. Defaults to 0.7.
    min_area_nm2: float, optional
        Smallest grain area in nm^2. Defaults to 2000.0.
    max_area_nm2: float, optional
        Largest grain area in nm^2. Defaults to 30000.0.

    Returns
    -------
    np.ndarray
        Grain labels 1, 2, ... (0 = background).

    Examples
    --------
    >>> import numpy as np
    >>> import topband_learning_helpers as tbl

    >>> h = np.zeros((100, 100), np.float32)
    >>> h[10:20, 10:90] = h[60:62, 60:62] = 2.0
    >>> labels = tbl.find_grains(h, 2.0, min_area_nm2=100)
    >>> int(labels.max()), int((labels == 1).sum())
    (1, 800)

    """

    labels, n = ndi.label(np.asarray(height) > threshold_nm, np.ones((3, 3)))
    if n == 0:
        return labels.astype(np.int32)
    area = np.bincount(labels.ravel()) * float(nm_per_pixel) ** 2
    keep = (area >= min_area_nm2) & (area <= max_area_nm2)
    keep[0] = False
    new = np.zeros(n + 1, np.int32)
    new[np.flatnonzero(keep)] = np.arange(1, int(keep.sum()) + 1)
    return new[labels]


def upload_file() -> Path:
    """Ask for a file to upload (Colab only).

    Returns
    -------
    Path
        Path of the uploaded file in the working folder.

    Raises
    ------
    RuntimeError
        Outside Colab (set the file path in the settings instead).
    ValueError
        If not exactly one file was uploaded.

    Examples
    --------
    >>> import topband_learning_helpers as tbl

    >>> tbl.upload_file()  # doctest: +SKIP

    """

    try:
        from google.colab import files
    except ImportError as error:
        raise RuntimeError(
            "Uploading works on Colab; locally set REAL_INPUT = 'path' and "
            "REAL_FILE_PATH."
        ) from error
    uploaded = files.upload()
    if len(uploaded) != 1:
        raise ValueError("Upload exactly one .spm or .npy file.")
    return Path(next(iter(uploaded)))


def load_real_input(
    source: str,
    path: str | Path,
    file_type: str = "spm",
    nm_per_pixel: float | None = None,
    spm_yaml: str | Path | None = None,
    threshold_nm: float = 0.7,
    min_area_nm2: float = 2000.0,
    max_area_nm2: float = 30000.0,
) -> dict[str, Any]:
    """Load the real scan to augment, with its grains.

    ``source="provided_scan55"`` reads the shared filtered Scan 55 and its
    TopoStats grains. Otherwise ``path`` is an ``.spm`` file (flattened
    with TopoStats' filters) or a ``.npy`` height map in nm with a known
    pixel size, and grains are found with :func:`find_grains`.

    Parameters
    ----------
    source: str
        "provided_scan55", "path" or "upload" (the path of an uploaded
        file).
    path: str | Path
        Scan 55 asset or your file.
    file_type: str, optional
        "spm" or "npy" for your own file. Defaults to "spm".
    nm_per_pixel: float | None, optional
        Pixel size of a ``.npy`` file. Defaults to `None`.
    spm_yaml: str | Path | None, optional
        TopoStats YAML for ``.spm`` filtering. Defaults to `None`.
    threshold_nm: float, optional
        Grain height threshold. Defaults to 0.7.
    min_area_nm2: float, optional
        Smallest grain area. Defaults to 2000.0.
    max_area_nm2: float, optional
        Largest grain area. Defaults to 30000.0.

    Returns
    -------
    dict[str, Any]
        ``height``, ``labels``, ``nm_per_pixel`` and ``name`` (as
        ``tbsim.load_real_scan``).

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file type is unknown, a ``.npy`` file has no pixel size,
        or no grain is found.

    Examples
    --------
    >>> import topband_learning_helpers as tbl

    >>> scan = tbl.load_real_input(
    ...     "provided_scan55",
    ...     "../common-assets/example-frames/relaxed_scan55.npz")
    >>> scan["name"], int(scan["labels"].max())
    ('REL00055', 3)

    """

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Real input not found: {path.as_posix()}")
    if source == "provided_scan55":
        return tbsim.load_real_scan(path)
    if file_type == "spm":
        height, px = seg.load_spm_height(path, spm_yaml)
    elif file_type == "npy":
        if nm_per_pixel is None:
            raise ValueError("Set NPY_NM_PER_PIXEL for a .npy height map.")
        height, px = np.load(path, allow_pickle=False), float(nm_per_pixel)
    else:
        raise ValueError("REAL_FILE_TYPE must be 'spm' or 'npy'.")
    height = np.nan_to_num(np.asarray(height, np.float32))
    labels = find_grains(height, px, threshold_nm, min_area_nm2, max_area_nm2)
    if labels.max() == 0:
        raise ValueError(
            "No molecule-sized grain found; lower GRAIN_THRESHOLD_NM or "
            "widen the area range."
        )
    return dict(height=height, labels=labels, nm_per_pixel=px, name=path.stem)


@_default_style
def plot_grains(scan: dict[str, Any]) -> plt.Figure:
    """Show a scan with its grains numbered, to choose one.

    Parameters
    ----------
    scan: dict[str, Any]
        Output of :func:`load_real_input`.

    Returns
    -------
    plt.Figure
        The scan with each grain's crop outlined and numbered; grains
        whose crop touches the scan border are dashed.

    Examples
    --------
    >>> import topband_learning_helpers as tbl

    >>> scan = tbl.load_real_input(
    ...     "provided_scan55",
    ...     "../common-assets/example-frames/relaxed_scan55.npz")
    >>> fig = tbl.plot_grains(scan)
    >>> len(fig.axes[0].texts)
    3

    """

    px = scan["nm_per_pixel"]
    ny, nx = scan["height"].shape
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.imshow(
        scan["height"],
        cmap="afmhot",
        vmin=-0.5,
        vmax=3.0,
        origin="lower",
        extent=(0, nx * px, 0, ny * px),
    )
    for g in tbsim.grain_crops(scan["labels"]):
        r0, c0, r1, c1 = g["bbox"]
        ax.add_patch(
            plt.Rectangle(
                (c0 * px, r0 * px),
                (c1 - c0) * px,
                (r1 - r0) * px,
                fill=False,
                color="cyan",
                linestyle="--" if g["edge"] else "-",
            )
        )
        ax.text(
            c0 * px + 4,
            r1 * px - 4,
            str(g["grain"]),
            color="cyan",
            va="top",
            fontsize=12,
            fontweight="bold",
        )
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("y (nm)")
    ax.set_title(f"{scan['name']}: grains (dashed = touches the border)")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# Contour lengths with TopoStats
# ----------------------------------------------------------------------------


def measure_contours(
    case: dict[str, Any],
    result: dict[str, Any],
    checkpoint: str | Path,
    yaml_path: str | Path,
    output_dir: str | Path = "topostats_output",
) -> pd.DataFrame:
    """Contour lengths of the real molecule and its augmentations.

    As in the article: every accepted draw (heights in nm, with the
    measured band) and the real molecule's whole canvas are traced with
    TopoStats and the segmentation tutorial's simulation-trained
    Res-U-Net at 2 nm per pixel, with 40 pixels of band background
    around each image. The measured grain is the traced grain that
    overlaps the image's own molecule most (the draw's mask, or the
    real DNA mask).

    Parameters
    ----------
    case: dict[str, Any]
        Canvas of the real molecule (its ``dna`` is the real mask).
    result: dict[str, Any]
        Output of :func:`draw_until_accepted`.
    checkpoint: str | Path
        Segmentation checkpoint (``../segmentation/checkpoints/
        md_res_unet.pt``).
    yaml_path: str | Path
        TopoStats YAML (``../segmentation/configs/topostats_relaxed.yaml``).
    output_dir: str | Path, optional
        Folder for TopoStats' output. Defaults to "topostats_output".

    Returns
    -------
    pd.DataFrame
        One row per image (``real`` first, then ``draw 1``, ...):
        ``contour_nm``, ``status`` and ``overlap`` (share of the image's
        molecule covered by the measured grain).

    Examples
    --------
    >>> import topband_learning_helpers as tbl

    >>> table = tbl.measure_contours(
    ...     case, result, "../segmentation/checkpoints/md_res_unet.pt",
    ...     "../segmentation/configs/topostats_relaxed.yaml",
    ... )  # doctest: +SKIP

    """

    seg.install_topostats_unet_patch(seg.TorchUNetPredictor)
    seg.install_topostats_spline_fix()
    config = seg.prepare_topostats_config(
        seg.load_topostats_config(yaml_path),
        Path(output_dir) / "in_memory.topostats",
        checkpoint,
        output_dir,
    )
    bg = float(result["bg"])
    real = case["height_nm"].astype(np.float32).copy()
    real[~case["inscene"]] = bg
    images = {"real": real}
    anchors = {"real": case["dna"]}
    for k, (mask, height) in enumerate(
        zip(result["masks"], result["heights_nm"]), start=1
    ):
        images[f"draw {k}"] = height
        anchors[f"draw {k}"] = mask
    traced = seg.trace_images(
        images,
        tbsim.FRAME_NM_PER_PIXEL,
        config,
        padding_px=40,
        background_nm=bg,
    )
    rows = []
    for name in images:
        out = traced[name]
        row = dict(image=name, contour_nm=np.nan, overlap=0.0)
        if "error" in out:
            row["status"] = "TopoStats failed: " + out["error"][:80]
            rows.append(row)
            continue
        grains = seg.traced_grains(out)
        anchor = anchors[name]
        best = max(
            grains.values(),
            key=lambda g: (g["mask"] & anchor).sum(),
            default=None,
        )
        if best is None or not (best["mask"] & anchor).any():
            row["status"] = "no traced grain on the molecule"
        elif not best["complete"]:
            row["status"] = "incomplete trace (a molecule was not splined)"
        else:
            row.update(
                contour_nm=best["contour_nm"],
                status="measured",
                overlap=float(
                    (best["mask"] & anchor).sum() / max(anchor.sum(), 1)
                ),
            )
        rows.append(row)
    return pd.DataFrame(rows)


@_default_style
def plot_augmentations(
    case: dict[str, Any],
    result: dict[str, Any],
    table: pd.DataFrame | None = None,
    columns: int = 5,
) -> plt.Figure:
    """Show the real molecule and its accepted augmentations.

    Parameters
    ----------
    case: dict[str, Any]
        Canvas of the real molecule.
    result: dict[str, Any]
        Output of :func:`draw_until_accepted`.
    table: pd.DataFrame | None, optional
        Output of :func:`measure_contours`; adds contour lengths to the
        titles. Defaults to `None`.
    columns: int, optional
        Panels per row. Defaults to 5.

    Returns
    -------
    plt.Figure
        Panel 1: the real molecule with the band edge; then one panel per
        accepted configuration (heights in nm). Beyond the scan edge
        every panel shows the canvas's ``display_nm`` background.

    Examples
    --------
    >>> import topband_simulation_helpers as tbsim
    >>> import topband_learning_helpers as tbl

    >>> scan = tbsim.load_real_scan(
    ...     "../common-assets/example-frames/relaxed_scan55.npz")
    >>> case = tbsim.real_case(*tbsim.real_frame(scan, 1), 0.4)
    >>> result = dict(heights_nm=case["height_nm"][None], indices=[0])
    >>> len(tbl.plot_augmentations(case, result).axes)
    5

    """

    n = len(result["heights_nm"]) + 1
    rows = int(np.ceil(n / columns))
    fig, axes = plt.subplots(
        rows, columns, figsize=(2.8 * columns, 2.9 * rows), squeeze=False
    )
    extent = (0, tbsim.CANVAS_PX * tbsim.FRAME_NM_PER_PIXEL) * 2
    contours = (
        dict(zip(table.image, table.contour_nm)) if table is not None else {}
    )
    band_edge = (
        (tbsim.CANVAS_PX - case["band_rows"]) * tbsim.FRAME_NM_PER_PIXEL
    )
    display = case.get("display_nm", case["height_nm"])
    images = [("real", display)] + [
        (f"draw {k + 1}", np.where(case["inscene"], h, display))
        for k, h in enumerate(result["heights_nm"])
    ]
    for ax, (name, image) in zip(axes.flat, images):
        ax.imshow(
            image,
            cmap="afmhot",
            vmin=-0.5,
            vmax=3.5,
            origin="lower",
            extent=extent,
        )
        ax.axhline(band_edge, color="cyan", linewidth=1.0, linestyle="--")
        value = contours.get(name, np.nan)
        label = "Real molecule" if name == "real" else name.capitalize()
        ax.set_title(
            label + (f"\n{value:.0f} nm" if np.isfinite(value) else ""),
            fontsize=9,
        )
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.tight_layout()
    return fig


@_default_style
def plot_contour_lengths(
    table: pd.DataFrame,
    tolerance_nm: float = 100.0,
) -> plt.Figure:
    """Contour lengths of the augmentations against the real molecule.

    One bar per augmentation: its contour length minus the real
    molecule's (blue within the tolerance, grey outside), with the
    contour length written at the end of the bar. The tolerance band is
    shaded around zero, and the title gives the share of augmentations
    within it. Augmentations that TopoStats could not trace are marked.

    Parameters
    ----------
    table: pd.DataFrame
        Output of :func:`measure_contours`.
    tolerance_nm: float, optional
        Half-width of the band around the real contour. Defaults to
        100.0.

    Returns
    -------
    plt.Figure
        The bar chart.

    Raises
    ------
    ValueError
        If the real molecule was not measured.

    Examples
    --------
    >>> import pandas as pd
    >>> import topband_learning_helpers as tbl

    >>> table = pd.DataFrame(dict(
    ...     image=["real", "draw 1", "draw 2"],
    ...     contour_nm=[770.0, 720.0, 900.0],
    ...     status=["measured"] * 3))
    >>> fig = tbl.plot_contour_lengths(table)
    >>> fig.axes[0].get_title()
    '1 of 2 augmentations within +/-100 nm of the real molecule (770 nm)'

    """

    real = table.loc[table.image == "real", "contour_nm"]
    if real.empty or not np.isfinite(real.iloc[0]):
        raise ValueError("The real molecule could not be measured.")
    real = float(real.iloc[0])
    draws = table[table.image != "real"].reset_index(drop=True)
    values = draws.contour_nm.to_numpy(float)
    deviation = values - real
    measured = np.isfinite(values)
    within = measured & (np.abs(deviation) <= tolerance_nm)
    x = np.arange(1, len(draws) + 1)
    fig, ax = plt.subplots(figsize=(max(5.5, 0.6 * len(draws) + 2.5), 4))
    ax.axhspan(
        -tolerance_nm,
        tolerance_nm,
        color="#087e9a",
        alpha=0.12,
        label=f"+/-{tolerance_nm:.0f} nm",
    )
    ax.axhline(
        0,
        color="black",
        linewidth=1.0,
        label=f"real molecule ({real:.0f} nm)",
    )
    ax.bar(
        x[measured],
        deviation[measured],
        color=np.where(within[measured], "#087e9a", "#71818b"),
    )
    reach = max(
        1.5 * tolerance_nm,
        float(np.nanmax(np.abs(deviation))) * 1.25 if measured.any() else 0.0,
    )
    for xi, d, v, ok in zip(x, deviation, values, measured):
        if ok:
            ax.text(
                xi,
                d + (0.04 if d >= 0 else -0.04) * reach,
                f"{v:.0f}",
                ha="center",
                va="bottom" if d >= 0 else "top",
                fontsize=8,
            )
        else:
            ax.text(
                xi, 0, "not\ntraced", ha="center", va="center", fontsize=7
            )
    ax.set_ylim(-reach, reach)
    ax.set_xticks(x)
    ax.set_xlabel(
        "Augmentation (contour length in nm at the end of each bar)"
    )
    ax.set_ylabel("Difference from the real molecule (nm)")
    ax.set_title(
        f"{int(within.sum())} of {len(draws)} augmentations "
        f"within +/-{tolerance_nm:.0f} nm of the real molecule "
        f"({real:.0f} nm)",
        fontsize=11,
    )
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig
