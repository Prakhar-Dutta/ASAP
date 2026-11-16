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
    pipeline builds the frame, cuts a band and returns model tensors only
    when a sample is requested.

- **Training as in the article**

    EDM loss, AdamW with warm-up and cosine decay, gradient clipping,
    exponential moving average (EMA) of the weights, validation loss and
    filter acceptance during training.

- **Augmentation of real molecules**

    Draws until a chosen number of configurations pass the filter, then
    measures them with TopoStats and the segmentation Res-U-Net and
    compares their contour lengths with the real molecule's.

Module Structure
----------------
Classes:

- `TopBandDataset`: DeepTrack source and lazy pipeline as a PyTorch
  dataset.

Functions:

- `device_and_precision() -> tuple[torch.device, torch.dtype | None]`

    Device and autocast type.

- `to_model(case, height_gain)`, `case_tensors(cases, device, gains)`,
  `training_case(frame, band_percent, rng, settings)`,
  `manifest_records(manifest, split, passing_only)`,
  `evaluation_cases(records)`, `plot_samples(training, validation)`

    Model inputs and data.

- `load_model(path, device)`, `build_model(config)`,
  `learning_rate(step, total, base, warmup)`,
  `validation_loss(model, loader, config, device)`,
  `train_model(model, train_loader, val_loader, ...)`,
  `plot_history(history, title)`

    Training and curves.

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
from typing import Any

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

# DeepTrack warns that TensorFlow is installed (Colab has it) and pint, which
# it loads, logs a unit redefinition; neither matters here.
logging.getLogger("pint.util").setLevel(logging.ERROR)
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="TensorFlow is detected")
    import deeptrack as dt

_COMMON = Path(__file__).resolve().parents[1] / "common-helpers"
for _folder in (_COMMON, Path(__file__).resolve().parent):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

import dna_diffusion_helpers as diff  # noqa: E402
import dna_segmentation_helpers as seg  # noqa: E402
import topband_simulation_helpers as tbsim  # noqa: E402

S = tbsim.CANVAS_PX
PX = tbsim.FRAME_NM_PER_PIXEL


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
    resolution=192,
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
    top_pad_px=(0, 30),
    centre_jitter_px=(-5.0, 5.0),
    height_gain=(0.85, 1.05),
    flip=True,
    whole_molecule_tries=12,
    validate_every=1000,
    probe_every=5000,
    probe_cases=16,
    probe_draws=8,
)


# ────────────────────────────────────────────────────────────────────────────
# Model inputs
# ────────────────────────────────────────────────────────────────────────────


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
    ``band_percent`` (default 10-90 %), starting 0-30 rows (0-60 nm)
    above the molecule; the canvas is shifted by up to 5 pixels
    sideways. Canvases that cut the molecule are redrawn (up to 12
    times), because a cut molecule is an open target.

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
    h, d, ins = frame["height"], frame["dna"], frame["inscene"]
    if s["flip"] and rng.random() < 0.5:
        h, d, ins = h[:, ::-1], d[:, ::-1], ins[:, ::-1]
    flipped = dict(height=h, dna=d, inscene=ins)
    rows = np.flatnonzero(d.any(1))
    molecule_height = rows.max() - rows.min() + 1
    total = int(d.sum())
    case = None
    for _ in range(int(s["whole_molecule_tries"])):
        pad = int(rng.integers(s["top_pad_px"][0], s["top_pad_px"][1] + 1))
        fraction = tbsim.draw_band_fraction(
            band_percent, rng, tbsim.TRAIN_BAND_PERCENT
        )
        band = max(2, pad + int(round(fraction * molecule_height)))
        jitter = rng.uniform(*s["centre_jitter_px"])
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


class TopBandDataset(torch.utils.data.Dataset):
    """Frames of a manifest, loaded lazily through DeepTrack.

    Each manifest row (scene file, rotation and band share) is a sample
    of a DeepTrack source. The pipeline ``dt.Value(row) >>
    dt.Lambda(load)`` reads the scene, builds the rotated frame, cuts a
    band and returns the model's target, condition and true mask only
    when the sample is requested. Training samples get a new random band
    every time; evaluation samples use the row's band share by the
    real-data rule.

    Parameters
    ----------
    records: list[dict[str, Any]]
        Manifest rows (see :func:`manifest_records`).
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

    Attributes
    ----------
    records: list[dict[str, Any]]
        The manifest rows.
    training: bool
        Whether canvases are random.
    source: Any
        The DeepTrack source.
    pipeline: Any
        The DeepTrack pipeline.

    Methods
    -------
    `__len__() -> int`
        Number of frames.
    `__getitem__(index) -> tuple[torch.Tensor, ...]`
        Target, condition and true mask of one frame.
    `case(index) -> dict[str, np.ndarray]`
        The same as arrays.

    Examples
    --------
    >>> import topband_simulation_helpers as tbsim
    >>> import topband_learning_helpers as tbl

    >>> m = tbsim.load_manifest("assets/reference-scenes/manifest.csv")
    >>> data = tbl.TopBandDataset(tbl.manifest_records(m, "validation"))
    >>> target, condition, truth = data[0]
    >>> len(data), tuple(target.shape), tuple(condition.shape)
    (24, (2, 192, 192), (4, 192, 192))

    """

    records: list[dict[str, Any]]
    training: bool
    source: Any
    pipeline: Any

    def __init__(
        self: TopBandDataset,
        records: list[dict[str, Any]],
        training: bool = False,
        band_percent: tbsim.BandSpec = None,
        settings: dict[str, Any] | None = None,
        config: dict[str, Any] | None = None,
        seed: int = 260918,
    ) -> None:
        """Create the DeepTrack source and pipeline.

        Parameters
        ----------
        records: list[dict[str, Any]]
            Manifest rows.
        training: bool, optional
            Random training canvases. Defaults to `False`.
        band_percent: float | list | tuple | None, optional
            Training band setting in percent. Defaults to `None`.
        settings: dict[str, Any] | None, optional
            Training settings. Defaults to `None`.
        config: dict[str, Any] | None, optional
            Model settings. Defaults to `None`.
        seed: int, optional
            Seed of the random draws. Defaults to 260918.

        """

        self.records = list(records)
        self.training = bool(training)
        self._rng = np.random.default_rng(seed)
        self._seed = int(seed)
        self.source = dt.sources.Source(samples=self.records)
        self.pipeline = dt.Value(self.source.samples) >> dt.Lambda(
            function=lambda: self._loader(
                band_percent,
                TRAINING_DEFAULTS if settings is None else settings,
                MODEL_DEFAULTS if config is None else config,
            )
        )

    def _loader(
        self: TopBandDataset,
        band_percent: tbsim.BandSpec,
        settings: dict[str, Any],
        config: dict[str, Any],
    ) -> Any:
        """Function that DeepTrack applies to each source row.

        Parameters
        ----------
        band_percent: float | list[float] | tuple[float, float] | None
            Training band setting.
        settings: dict[str, Any]
            Training settings.
        config: dict[str, Any]
            Model settings.

        Returns
        -------
        Any
            ``load(row) -> dict[str, np.ndarray]``.

        """

        def load(row: dict[str, Any]) -> dict[str, np.ndarray]:
            seed = (
                int(self._rng.integers(1, 2**31 - 1))
                if self.training
                else self._seed
            )
            return _load_frame_case(
                row, self.training, band_percent, settings, config, seed
            )

        return load

    def __len__(self: TopBandDataset) -> int:
        """Number of frames.

        Returns
        -------
        int
            Number of manifest rows.

        """

        return len(self.records)

    def case(self: TopBandDataset, index: int) -> dict[str, np.ndarray]:
        """Arrays of one frame.

        Parameters
        ----------
        index: int
            Frame index.

        Returns
        -------
        dict[str, np.ndarray]
            ``target``, ``condition`` and ``truth``.

        Examples
        --------
        >>> import topband_simulation_helpers as tbsim
        >>> import topband_learning_helpers as tbl

        >>> m = tbsim.load_manifest("assets/reference-scenes/manifest.csv")
        >>> data = tbl.TopBandDataset(tbl.manifest_records(m, "test"))
        >>> sorted(data.case(0))
        ['condition', 'target', 'truth']

        """

        self.pipeline.update()
        return self.pipeline(self.source[index % len(self)])

    def __getitem__(
        self: TopBandDataset,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tensors of one frame.

        Parameters
        ----------
        index: int
            Frame index.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            Target ``(2, S, S)``, condition ``(4, S, S)`` and true mask
            ``(1, S, S)``.

        """

        sample = self.case(index)
        return tuple(
            torch.from_numpy(np.ascontiguousarray(sample[key]))
            for key in ("target", "condition", "truth")
        )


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
    training: TopBandDataset,
    validation: TopBandDataset,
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
    training: TopBandDataset
        Training dataset (random canvases).
    validation: TopBandDataset
        Validation dataset.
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
    >>> import topband_simulation_helpers as tbsim
    >>> import topband_learning_helpers as tbl

    >>> m = tbsim.load_manifest("assets/reference-scenes/manifest.csv")
    >>> rows = tbl.manifest_records(m, "test")
    >>> fig = tbl.plot_samples(tbl.TopBandDataset(rows, training=True),
    ...                        tbl.TopBandDataset(rows), repeats=2)
    >>> len(fig.axes)
    4

    """

    fig, axes = plt.subplots(
        2, repeats, figsize=(3.2 * repeats, 6.4), squeeze=False
    )
    extent = (0, S * PX) * 2
    for row, (data, label) in enumerate(
        ((training, "Training draw"), (validation, "Validation"))
    ):
        for k in range(repeats):
            ax = axes[row, k]
            if row == 1 and k > 0:
                ax.axis("off")
                continue
            sample = data.case(index)
            target, condition = sample["target"], sample["condition"]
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
            band_nm = int(observed.any(1).sum()) * PX
            name = f"{label} {k + 1}" if row == 0 else label
            ax.set_title(f"{name}: band {band_nm:.0f} nm", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    return fig


# ────────────────────────────────────────────────────────────────────────────
# Model, training and curves
# ────────────────────────────────────────────────────────────────────────────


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

    Examples
    --------
    >>> import topband_learning_helpers as tbl

    >>> net = tbl.build_model(dict(tbl.MODEL_DEFAULTS, base_channels=8))
    >>> tbl.diff.count_parameters(net) < 1_000_000
    True

    """

    return diff.ConditionalUNet(
        dict(MODEL_DEFAULTS if config is None else config)
    )


def load_model(
    path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load the top-band network with its EMA weights.

    Parameters
    ----------
    path: str | Path
        Checkpoint (``checkpoints/diffusion/topband_ema.pt`` or one saved
        by :func:`train_model`).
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


@torch.no_grad()
def validation_loss(
    model: torch.nn.Module,
    loader: Any,
    config: dict[str, Any],
    device: torch.device,
    dtype: torch.dtype | None = None,
    seed: int = 904,
) -> float:
    """Mean EDM loss over a validation loader (fixed noise).

    Parameters
    ----------
    model: torch.nn.Module
        The network.
    loader: Any
        Yields (target, condition, truth) batches.
    config: dict[str, Any]
        Model settings.
    device: torch.device
        Device of the network.
    dtype: torch.dtype | None, optional
        Autocast type. Defaults to `None`.
    seed: int, optional
        Seed of the noise, the same at every validation. Defaults to 904.

    Returns
    -------
    float
        Mean loss over batches.

    Examples
    --------
    >>> import torch
    >>> import topband_simulation_helpers as tbsim
    >>> import topband_learning_helpers as tbl

    >>> m = tbsim.load_manifest("assets/reference-scenes/manifest.csv")
    >>> data = tbl.TopBandDataset(tbl.manifest_records(m, "test")[:2])
    >>> loader = torch.utils.data.DataLoader(data, batch_size=2)
    >>> model, info = tbl.load_model("checkpoints/diffusion/topband_ema.pt")
    >>> loss = tbl.validation_loss(model, loader, info["config"],
    ...                            torch.device("cpu"))
    >>> 0 < loss < 1
    True

    """

    generator = torch.Generator(device=device).manual_seed(seed)
    losses = []
    for target, condition, _ in loader:
        target, condition = target.to(device), condition.to(device)
        with _autocast(device, dtype):
            losses.append(
                float(
                    diff.loss_diffusion(
                        model, target, condition, config, generator
                    )
                )
            )
    return float(np.mean(losses)) if losses else float("nan")


def train_model(
    model: torch.nn.Module,
    train_loader: Any,
    val_loader: Any,
    config: dict[str, Any],
    settings: dict[str, Any],
    out_dir: str | Path,
    probe_cases: list[dict[str, Any]] | None = None,
    filter_config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Train the network as in the article and keep the best EMA.

    AdamW (weight decay ``weight_decay``), linear warm-up and cosine
    decay of the learning rate, gradient clipping, and an exponential
    moving average of the weights (decay ``min(ema_decay, (step + 1) /
    (step + 10))``). Every ``validate_every`` steps the EMA network's
    validation loss is computed; the EMA weights with the lowest
    validation loss are saved as ``best_ema.pt`` and the full state as
    ``last.pt`` (training resumes from it). Every ``probe_every`` steps
    the share of draws that pass the filter on ``probe_cases`` is
    recorded.

    Parameters
    ----------
    model: torch.nn.Module
        The network (new or loaded).
    train_loader: Any
        Infinite or repeated loader of training batches.
    val_loader: Any
        Loader of validation batches.
    config: dict[str, Any]
        Model settings.
    settings: dict[str, Any]
        Training settings (see ``TRAINING_DEFAULTS``).
    out_dir: str | Path
        Folder for checkpoints and ``training_history.json``.
    probe_cases: list[dict[str, Any]] | None, optional
        Validation canvases for the acceptance probe. Defaults to `None`
        (no probe).
    filter_config: dict[str, Any] | None, optional
        Molecule-filter settings. Defaults to `None` (article).

    Returns
    -------
    list[dict[str, Any]]
        One row per validation: step, training and validation loss,
        learning rate, minutes and (when probed) acceptance.

    Examples
    --------
    >>> import tempfile
    >>> import torch
    >>> import topband_simulation_helpers as tbsim
    >>> import topband_learning_helpers as tbl

    Two steps of a small network on the reference scenes:

    >>> m = tbsim.load_manifest("assets/reference-scenes/manifest.csv")
    >>> data = tbl.TopBandDataset(tbl.manifest_records(m, "test")[:2])
    >>> loader = torch.utils.data.DataLoader(data, batch_size=2)
    >>> cfg = dict(tbl.MODEL_DEFAULTS, base_channels=8)
    >>> settings = dict(tbl.TRAINING_DEFAULTS, steps=2, validate_every=2,
    ...                 warmup_steps=1)
    >>> history = tbl.train_model(tbl.build_model(cfg), loader, loader,
    ...                           cfg, settings, tempfile.mkdtemp())
    step 2: ...
    >>> history[-1]["step"]
    2

    """

    device, dtype = device_and_precision()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = model.to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimiser = torch.optim.AdamW(
        model.parameters(),
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
    )
    start, best, history = 0, float("inf"), []
    last = out / "last.pt"
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimiser.load_state_dict(state["optimizer"])
        start, best = int(state["step"]), float(state["best"])
        history = json.loads((out / "training_history.json").read_text())
        print("Resumed at step", start)
    torch.manual_seed(config["seed"] + start)
    generator = torch.Generator(device=device).manual_seed(
        config["seed"] + 17 + start
    )
    batches = iter(())
    started, running = time.time(), []
    for step in range(start + 1, int(settings["steps"]) + 1):
        try:
            target, condition, _ = next(batches)
        except StopIteration:
            batches = iter(train_loader)
            target, condition, _ = next(batches)
        target, condition = target.to(device), condition.to(device)
        model.train()
        for group in optimiser.param_groups:
            group["lr"] = learning_rate(
                step,
                settings["steps"],
                settings["learning_rate"],
                settings["warmup_steps"],
            )
        with _autocast(device, dtype):
            loss = diff.loss_diffusion(
                model, target, condition, config, generator
            )
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), settings["grad_clip"]
        )
        optimiser.step()
        decay = min(settings["ema_decay"], (step + 1) / (step + 10))
        with torch.no_grad():
            for a, b in zip(ema.parameters(), model.parameters()):
                a.lerp_(b, 1 - decay)
        running.append(float(loss.detach()))
        if step % settings["validate_every"] and step != settings["steps"]:
            continue
        row = dict(
            step=step,
            train_loss=float(np.mean(running)),
            validation_loss=validation_loss(
                ema, val_loader, config, device, dtype
            ),
            lr=learning_rate(
                step,
                settings["steps"],
                settings["learning_rate"],
                settings["warmup_steps"],
            ),
            minutes=round((time.time() - started) / 60, 2),
        )
        running = []
        if probe_cases and (
            step % settings["probe_every"] == 0 or step == settings["steps"]
        ):
            table = acceptance_table(
                ema,
                probe_cases,
                config,
                settings["probe_draws"],
                filter_config,
                seed=5000,
            )
            row["probe_acceptance"] = float(
                table.accepted.sum() / table.drawn.sum()
            )
        history.append(row)
        print(
            f"step {step}: "
            + ", ".join(f"{k} {v:.4g}" for k, v in row.items() if k != "step")
        )
        payload = dict(
            ema=ema.state_dict(),
            config=config,
            step=step,
            val_loss=row["validation_loss"],
            mode="diffusion",
            protocol=dict(settings=settings),
        )
        if row["validation_loss"] < best:
            best = row["validation_loss"]
            torch.save(payload, out / "best_ema.pt")
        torch.save(
            dict(
                payload,
                model=model.state_dict(),
                optimizer=optimiser.state_dict(),
                best=best,
            ),
            last,
        )
        (out / "training_history.json").write_text(
            json.dumps(history, indent=1)
        )
    return history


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


# ────────────────────────────────────────────────────────────────────────────
# Sampling
# ────────────────────────────────────────────────────────────────────────────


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
            return np.zeros((0, S, S), dtype)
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
    extent = (0, S * PX) * 2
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


# ────────────────────────────────────────────────────────────────────────────
# Real data
# ────────────────────────────────────────────────────────────────────────────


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


# ────────────────────────────────────────────────────────────────────────────
# Contour lengths with TopoStats
# ────────────────────────────────────────────────────────────────────────────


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
        images, PX, config, padding_px=40, background_nm=bg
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
        accepted configuration (heights in nm).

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
    extent = (0, S * PX) * 2
    contours = (
        dict(zip(table.image, table.contour_nm)) if table is not None else {}
    )
    band_edge = (S - case["band_rows"]) * PX
    images = [("real", case["height_nm"])] + [
        (f"draw {k + 1}", h) for k, h in enumerate(result["heights_nm"])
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
    '1 of 2 augmentations within ±100 nm of the real molecule (770 nm)'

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
        label=f"±{tolerance_nm:.0f} nm",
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
        f"within ±{tolerance_nm:.0f} nm of the real molecule "
        f"({real:.0f} nm)",
        fontsize=11,
    )
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig
