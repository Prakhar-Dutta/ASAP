"""Part 1 of the top-band augmentation tutorial: training data.

The top-band model sees only the top part (the *top band*) of a DNA
molecule, as if the AFM had scanned only those rows, and draws the rest
of the molecule. Its training data are simulated molecules on rotated
frames at the model's pixel size (the article's: 2 nm per pixel), from
which the band is cut while training.
This module builds those frames and the dataset; the chain generator,
MD force field, AFM renderer and noise come from
``../common-helpers/dna_simulation_helpers.py`` and the molecule filter
from ``../common-helpers/dna_diffusion_helpers.py``.

Array convention: images are shown with ``origin="lower"``, so the top
of a molecule is its highest row index. A canvas is ``CANVAS_PX`` x
``CANVAS_PX`` pixels (article: 192 px at 2 nm, 384 nm); its top edge is
the top of the band. The grid is set with :func:`configure_frames`.

Key Features
------------
- **Band settings**

    The band is given in percent: one value, a ``(low, high)`` range or
    a list of values. During training the band covers that share of the
    molecule's own height with 0-60 nm of empty space above it; for
    evaluation and real data it is that share of the molecule's square
    TopoStats-style crop (the article's real-data rule).

- **Frames and dataset**

    Every simulated scene is resampled onto rotated frames at the
    model's pixel size (article: 368 x 368 pixels at 2 nm), with the DNA
    mask widened to the ~7 nm of real TopoStats masks, and each frame's
    target is checked with the molecule filter. For figures, frame
    pixels beyond the scan are filled with tiles of the scan's own
    background; the model's inputs are those of the article.

- **Real DNA**

    Grains of a filtered real scan (Scan 55 by default) on the same
    grid, with the crop geometry TopoStats would use.

Module Structure
----------------
Functions:

- `configure_frames(nm_per_pixel, canvas_px, fill_outside) -> dict`

    Model grid and the treatment of pixels beyond the scan.

- `filter_settings(max_molecules, allow_broken_ends) -> dict`

    Molecule-filter settings (article: one closed molecule).

- `describe_band(percent, default) -> str`,
  `draw_band_fraction(percent, rng, default) -> float`

    Band settings.

- `widen_mask(dna, nm_per_pixel, widen_nm)`,
  `molecule_centre(mask)`,
  `sample_frame(height, masks, nm_per_pixel, theta, centre, mode)`,
  `fill_outside_scan(height, inscene, exclude, seed)`,
  `scene_frame(scene, theta)`, `rotation_angles(split, index, ...)`

    Rotated frames on the model grid.

- `crop_band(dna, fraction)`, `extract_canvas(frame, top_pad_px,
  band_px, centre_jitter)`, `evaluation_case(frame, fraction)`,
  `whole_molecule_inside(case, frame)`

    Band geometry and canvases.

- `generate_scene(seed, contour_length_nm, ...)`,
  `sanity_cases(seeds, contour_length_nm, ...)`,
  `generate_dataset(out_dir, n_samples, ...)`, `load_scene(path)`,
  `load_manifest(path)`

    Dataset generation and loading.

- `load_real_scan(path)`, `grain_crops(labels, padding_px)`,
  `real_frame(scan, grain)`, `real_case(frame, geometry, fraction)`

    Real scans.

- `plot_band_pair(case, title, axes)`, `plot_cases(cases, titles)`,
  `filter_examples(frame)`, `plot_filter_examples(examples, config)`

    Figures.

Attributes:

- `FRAME_NM_PER_PIXEL`: float

    Pixel size of frames and canvases (article: 2 nm).

- `FRAME_PX`, `CANVAS_PX`: int

    Frame side (article: 368 px, 736 nm) and model canvas side
    (article: 192 px, 384 nm).

- `FILL_OUTSIDE_SCAN`: bool

    Show the scan's own background beyond its edge in figures (default);
    the model's inputs never change.

- `TRAIN_BAND_PERCENT`, `EVAL_BAND_PERCENT`

    Article defaults: 10-90 % for training, 40 % for evaluation.

Examples
--------
>>> import numpy as np
>>> import topband_simulation_helpers as tb

>>> tb.describe_band(None, tb.TRAIN_BAND_PERCENT)
'uniform 10-90 %'
>>> tb.draw_band_fraction(None, np.random.default_rng(0),
...                       tb.EVAL_BAND_PERCENT)
0.4

"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

_COMMON = Path(__file__).resolve().parents[1] / "common-helpers"
if str(_COMMON) not in sys.path:
    sys.path.insert(0, str(_COMMON))

import dna_diffusion_helpers as diff  # noqa: E402
import dna_simulation_helpers as sim  # noqa: E402

ARTICLE_NM_PER_PIXEL = 2.0
ARTICLE_CANVAS_PX = 192
FRAME_TO_CANVAS = 368 / 192  # frame side / canvas side (article)
FRAME_NM_PER_PIXEL = ARTICLE_NM_PER_PIXEL
FRAME_PX = 368
CANVAS_PX = ARTICLE_CANVAS_PX
FILL_OUTSIDE_SCAN = True
MASK_WIDEN_NM = 1.2
CROP_PAD_NM = 12.0
TRAIN_BAND_PERCENT = (10.0, 90.0)
EVAL_BAND_PERCENT = 40.0
ROTATION_SEED = 20261006
TOPOSTATS_CROP_PADDING_PX = 10

BandSpec = float | list[float] | tuple[float, float] | None


def configure_frames(
    nm_per_pixel: float = ARTICLE_NM_PER_PIXEL,
    canvas_px: int = ARTICLE_CANVAS_PX,
    fill_outside: bool = True,
) -> dict[str, Any]:
    """Set the model grid and how pixels beyond the scan are shown.

    Frames, canvases, the molecule filter and the TopoStats tracing of
    Part 2 all work on this grid. The article's model was trained at
    2 nm per pixel on a 192 px canvas (384 nm); other values need a new
    model, and the molecule filter's pixel-based settings were tuned at
    2 nm per pixel. The frame side keeps the article's ratio to the
    canvas (368 / 192).

    Parameters
    ----------
    nm_per_pixel: float, optional
        Pixel size of frames and canvases in nm. Defaults to 2.0.
    canvas_px: int, optional
        Side of the model canvas in pixels. Defaults to 192.
    fill_outside: bool, optional
        Show frame pixels beyond the scan filled with tiles of the
        scan's own background in figures (`True`) or empty (`False`).
        The model's inputs, the masks and the traced images are those
        of the article either way. Defaults to `True`.

    Returns
    -------
    dict[str, Any]
        The applied grid: ``nm_per_pixel``, ``canvas_px``, ``frame_px``,
        ``canvas_nm`` and ``fill_outside``.

    Raises
    ------
    ValueError
        If the pixel size is not positive or the canvas is smaller than
        32 pixels.

    Examples
    --------
    >>> import topband_simulation_helpers as tb

    >>> tb.configure_frames()["frame_px"]
    368
    >>> grid = tb.configure_frames(1.0, 384)
    Model grid 1 nm/px x 384 px differs from the article model's
    (2 nm/px x 192 px): train a new model.
    >>> grid["frame_px"], grid["canvas_nm"]
    (736, 384.0)
    >>> _ = tb.configure_frames()

    """

    global FRAME_NM_PER_PIXEL, CANVAS_PX, FRAME_PX, FILL_OUTSIDE_SCAN
    if float(nm_per_pixel) <= 0:
        raise ValueError("nm_per_pixel must be positive")
    if int(canvas_px) < 32:
        raise ValueError("canvas_px must be at least 32")
    FRAME_NM_PER_PIXEL = float(nm_per_pixel)
    CANVAS_PX = int(canvas_px)
    FRAME_PX = 2 * int(np.ceil(CANVAS_PX * FRAME_TO_CANVAS / 2))
    FILL_OUTSIDE_SCAN = bool(fill_outside)
    if (FRAME_NM_PER_PIXEL, CANVAS_PX) != (
        ARTICLE_NM_PER_PIXEL,
        ARTICLE_CANVAS_PX,
    ):
        print(
            f"Model grid {FRAME_NM_PER_PIXEL:g} nm/px x {CANVAS_PX} px "
            f"differs from the article model's\n({ARTICLE_NM_PER_PIXEL:g} "
            f"nm/px x {ARTICLE_CANVAS_PX} px): train a new model."
        )
    return dict(
        nm_per_pixel=FRAME_NM_PER_PIXEL,
        canvas_px=CANVAS_PX,
        frame_px=FRAME_PX,
        canvas_nm=CANVAS_PX * FRAME_NM_PER_PIXEL,
        fill_outside=FILL_OUTSIDE_SCAN,
    )



# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------


def filter_settings(
    max_molecules: int = 1,
    allow_broken_ends: bool = False,
) -> dict[str, Any]:
    """Molecule-filter settings for the tutorial.

    The article accepts a configuration only if it traces to exactly
    one closed molecule (``max_molecules=1``, broken ends not allowed).

    Parameters
    ----------
    max_molecules: int, optional
        Most molecules a configuration may contain. Defaults to 1.
    allow_broken_ends: bool, optional
        Accept molecules with free ends (open or broken chains). Defaults
        to `False`.

    Returns
    -------
    dict[str, Any]
        Complete filter settings (``diff.FILTER_CONFIG`` with the two
        choices applied).

    Raises
    ------
    ValueError
        If ``max_molecules`` is smaller than 1.

    Examples
    --------
    >>> import topband_simulation_helpers as tb

    >>> cfg = tb.filter_settings()
    >>> cfg["max_molecules"], cfg["require_closed"]
    (1, True)
    >>> tb.filter_settings(2, True)["require_closed"]
    False

    """

    if int(max_molecules) < 1:
        raise ValueError("max_molecules must be at least 1")
    return dict(
        diff.FILTER_CONFIG,
        max_molecules=int(max_molecules),
        require_closed=not bool(allow_broken_ends),
    )


def describe_band(percent: BandSpec, default: BandSpec) -> str:
    """Describe a band setting in words.

    Parameters
    ----------
    percent: float | list[float] | tuple[float, float] | None
        The setting in percent; `None` uses ``default``.
    default: float | list[float] | tuple[float, float] | None
        The setting used when ``percent`` is `None`.

    Returns
    -------
    str
        For example "40 %", "uniform 10-90 %" or "one of 20, 40 %".

    Examples
    --------
    >>> import topband_simulation_helpers as tb

    >>> tb.describe_band(30, 40), tb.describe_band([20, 40], 40)
    ('30 %', 'one of 20, 40 %')

    """

    spec = default if percent is None else percent
    if isinstance(spec, tuple):
        return f"uniform {spec[0]:g}-{spec[1]:g} %"
    if isinstance(spec, list):
        return "one of " + ", ".join(f"{v:g}" for v in spec) + " %"
    return f"{float(spec):g} %"


def draw_band_fraction(
    percent: BandSpec,
    rng: np.random.Generator,
    default: BandSpec,
) -> float:
    """Draw one band share (as a fraction) from a band setting.

    Parameters
    ----------
    percent: float | list[float] | tuple[float, float] | None
        A value, a ``(low, high)`` range (uniform) or a list (one value,
        each equally likely), in percent; `None` uses ``default``.
    rng: np.random.Generator
        Random generator.
    default: float | list[float] | tuple[float, float] | None
        The setting used when ``percent`` is `None`.

    Returns
    -------
    float
        The band share between 0 and 1.

    Raises
    ------
    ValueError
        If the drawn value is not between 0 and 100 %.

    Examples
    --------
    >>> import numpy as np
    >>> import topband_simulation_helpers as tb

    >>> rng = np.random.default_rng(1)
    >>> tb.draw_band_fraction(30, rng, 40)
    0.3
    >>> 0.1 <= tb.draw_band_fraction(None, rng, (10, 90)) <= 0.9
    True

    """

    spec = default if percent is None else percent
    value = sim.draw_value(spec, rng)
    if not 0.0 < value <= 100.0:
        raise ValueError(f"Band share must be in (0, 100] %, got {value}")
    return round(value / 100.0, 10)


# ----------------------------------------------------------------------------
# Frames
# ----------------------------------------------------------------------------


def widen_mask(
    dna: np.ndarray,
    nm_per_pixel: float,
    widen_nm: float = MASK_WIDEN_NM,
) -> np.ndarray:
    """Widen a DNA mask by ``widen_nm`` on each side.

    The simulator's masks are about 4.5 nm wide; the real TopoStats
    masks the model must reproduce are about 7 nm wide.

    Parameters
    ----------
    dna: np.ndarray
        Binary DNA mask.
    nm_per_pixel: float
        Pixel size in nm.
    widen_nm: float, optional
        Widening per side in nm. Defaults to 1.2.

    Returns
    -------
    np.ndarray
        The widened mask.

    Examples
    --------
    >>> import numpy as np
    >>> import topband_simulation_helpers as tb

    >>> line = np.zeros((9, 9), bool)
    >>> line[4] = True
    >>> int(tb.widen_mask(line, 1.0, 1.2)[:, 4].sum())
    3

    """

    dna = np.asarray(dna) > 0
    return (
        ndi.distance_transform_edt(~dna) * float(nm_per_pixel)
    ) <= widen_nm


def molecule_centre(mask: np.ndarray) -> tuple[float, float]:
    """Centre of the bounding box of a mask (row, column).

    Parameters
    ----------
    mask: np.ndarray
        Binary mask with at least one pixel.

    Returns
    -------
    tuple[float, float]
        Row and column of the bounding-box centre.

    Examples
    --------
    >>> import numpy as np
    >>> import topband_simulation_helpers as tb

    >>> m = np.zeros((10, 10), bool)
    >>> m[2:5, 4:9] = True
    >>> tb.molecule_centre(m)
    (3.0, 6.0)

    """

    rows, cols = np.nonzero(mask)
    return (
        float(rows.min() + rows.max()) / 2,
        float(cols.min() + cols.max()) / 2,
    )


def sample_frame(
    height: np.ndarray,
    masks: list[np.ndarray],
    nm_per_pixel: float,
    theta: float,
    centre: tuple[float, float],
    mode: Literal["constant", "nearest"] = "constant",
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Resample a scene onto a rotated frame on the model grid.

    The frame is ``FRAME_PX`` x ``FRAME_PX`` pixels centred on
    ``centre`` (native pixels) and rotated by ``theta``. Heights are
    smoothed before resampling when the native pixels are finer than
    the frame's (anti-aliasing), then interpolated linearly; masks keep
    the pixels whose interpolated value is at least 0.5. Pixels outside
    the native scene are flagged in ``inscene`` and get height 0.

    Parameters
    ----------
    height: np.ndarray
        Native height map in nm.
    masks: list[np.ndarray]
        Native binary masks to resample with it.
    nm_per_pixel: float
        Native pixel size in nm.
    theta: float
        Rotation in radians.
    centre: tuple[float, float]
        Frame centre in native (row, column) pixels.
    mode: "constant" | "nearest", optional
        How heights beyond the scene edge are read before they are
        flagged: "constant" (0, simulated scenes) or "nearest" (edge
        value, real scans). Defaults to "constant".

    Returns
    -------
    tuple[np.ndarray, list[np.ndarray], np.ndarray]
        Frame heights (float32), frame masks (bool) and the in-scene
        flag.

    Examples
    --------
    >>> import numpy as np
    >>> import topband_simulation_helpers as tb

    >>> h = np.zeros((200, 200), np.float32)
    >>> m = np.zeros((200, 200), bool)
    >>> m[90:110, 90:110] = True
    >>> fh, (fm,), ins = tb.sample_frame(h, [m], 1.0, 0.0, (99.5, 99.5))
    >>> fh.shape, int(fm.sum()), int(ins.sum())
    ((368, 368), 100, 10000)

    """

    off = (np.arange(FRAME_PX) - (FRAME_PX - 1) / 2) * FRAME_NM_PER_PIXEL
    yy, xx = np.meshgrid(off, off, indexing="ij")
    c, s = np.cos(theta), np.sin(theta)
    sy = centre[0] + (c * yy - s * xx) / nm_per_pixel
    sx = centre[1] + (s * yy + c * xx) / nm_per_pixel
    inscene = (
        (sy >= -0.5)
        & (sy <= height.shape[0] - 0.5)
        & (sx >= -0.5)
        & (sx <= height.shape[1] - 0.5)
    )
    sigma = max(0.0, FRAME_NM_PER_PIXEL / nm_per_pixel - 1) * 0.4
    blurred = ndi.gaussian_filter(height, sigma) if sigma > 0 else height
    frame = ndi.map_coordinates(
        blurred, [sy, sx], order=1, mode=mode, cval=0.0
    )
    frame[~inscene] = 0
    out = [
        (
            ndi.map_coordinates(
                np.asarray(m, np.float32),
                [sy, sx],
                order=1,
                mode="constant",
                cval=0.0,
            )
            >= 0.5
        )
        & inscene
        for m in masks
    ]
    return frame.astype(np.float32), out, inscene


def fill_outside_scan(
    height: np.ndarray,
    inscene: np.ndarray,
    exclude: np.ndarray,
    seed: int | list[int],
    tile_nm: float = 96.0,
    margin_nm: float = 6.0,
) -> np.ndarray:
    """Fill frame pixels beyond the scan with tiles of its background.

    Square tiles of about ``tile_nm`` are cut at random from the scan's
    own background (pixels inside the scan at least ``margin_nm`` from
    ``exclude``, such as DNA and other grains), turned by a random
    multiple of 90 degrees, flipped at random and shifted to zero mean.
    They are laid on a grid with half-tile overlap and cross-faded with
    sine windows whose squares sum to one, so the noise amplitude is
    kept and no tile edges show; the background's mean height is added
    back. Pixels inside the scan are unchanged.

    Parameters
    ----------
    height: np.ndarray
        Frame heights in nm.
    inscene: np.ndarray
        `True` where the frame lies inside the scan.
    exclude: np.ndarray
        Pixels whose surroundings are not background (DNA, other grains).
    seed: int | list[int]
        Seed of the tile choice.
    tile_nm: float, optional
        Tile side in nm. Defaults to 96.0.
    margin_nm: float, optional
        Distance kept from ``exclude`` in nm. Defaults to 6.0.

    Returns
    -------
    np.ndarray
        The filled heights (float32).

    Examples
    --------
    >>> import numpy as np
    >>> import topband_simulation_helpers as tb

    >>> rng = np.random.default_rng(0)
    >>> h = rng.normal(0.0, 0.1, (150, 150)).astype(np.float32)
    >>> inside = np.zeros((150, 150), bool)
    >>> inside[:, :90] = True
    >>> h[~inside] = 0.0
    >>> filled = tb.fill_outside_scan(h, inside, np.zeros_like(inside), 1)
    >>> bool(np.all(filled[:, :90] == h[:, :90]))
    True
    >>> round(float(filled[:, 90:].std()), 2)
    0.1

    """

    out = np.asarray(height, np.float32).copy()
    inside = np.asarray(inscene, bool)
    outside = ~inside
    if not outside.any() or inside.sum() < 16:
        return out
    source = out.copy()
    blocked = np.asarray(exclude, bool)
    if blocked.any():
        margin = max(1, int(np.ceil(margin_nm / FRAME_NM_PER_PIXEL)))
        blocked = ndi.binary_dilation(blocked, iterations=margin)
    background = inside & ~blocked
    if background.sum() < 16:
        background = inside
    mean = float(source[background].mean())
    rng = np.random.default_rng(seed)
    tile = 2 * max(2, int(round(tile_nm / FRAME_NM_PER_PIXEL / 2)))
    table = np.pad(
        np.cumsum(np.cumsum(background, 0), 1), ((1, 0), (1, 0))
    )
    origins = np.zeros((0, 2), int)
    while tile >= 4:
        counts = (
            table[tile:, tile:]
            - table[:-tile, tile:]
            - table[tile:, :-tile]
            + table[:-tile, :-tile]
        )
        origins = np.argwhere(counts == tile * tile)
        if len(origins):
            break
        tile = 2 * (tile // 4)
    if not len(origins):
        out[outside] = rng.choice(source[background], int(outside.sum()))
        return out
    half = tile // 2
    ramp = np.sin(np.pi * (np.arange(tile) + 0.5) / tile)
    window = np.outer(ramp, ramp)
    rows, cols = out.shape
    field = np.zeros((rows + 2 * tile, cols + 2 * tile), np.float32)
    needed = np.pad(outside, tile)
    for r in range(0, rows + tile, half):
        for c in range(0, cols + tile, half):
            if not needed[r : r + tile, c : c + tile].any():
                continue
            y, x = origins[rng.integers(len(origins))]
            patch = np.rot90(
                source[y : y + tile, x : x + tile], int(rng.integers(4))
            )
            if rng.random() < 0.5:
                patch = patch[:, ::-1]
            field[r : r + tile, c : c + tile] += window * (
                patch - patch.mean()
            )
    field = field[tile : tile + rows, tile : tile + cols] + mean
    out[outside] = field[outside]
    return out


def scene_frame(scene: dict[str, Any], theta: float) -> dict[str, Any]:
    """Frame of a simulated scene at one rotation.

    The DNA mask is widened with :func:`widen_mask`, and the frame is
    centred on the molecule's bounding box. Pixels beyond the simulated
    scan are flagged in ``inscene`` (the model's input, as in the
    article). With ``FILL_OUTSIDE_SCAN`` (the default) the frame also
    holds ``display``: the heights with those pixels filled with tiles
    of the scene's own background (:func:`fill_outside_scan`), for
    figures.

    Parameters
    ----------
    scene: dict[str, Any]
        Scene with ``height`` (nm), ``dna`` and ``nm_per_pixel``.
    theta: float
        Rotation in radians.

    Returns
    -------
    dict[str, Any]
        ``height`` (float32), ``dna`` and ``inscene`` (bool), and
        ``display`` (float32) when filled, all ``FRAME_PX`` x
        ``FRAME_PX``.

    Examples
    --------
    >>> import numpy as np
    >>> import topband_simulation_helpers as tb

    >>> dna = np.zeros((100, 100), bool)
    >>> dna[40:60, 45:55] = True
    >>> scene = dict(height=dna * 2.0, dna=dna, nm_per_pixel=1.0)
    >>> frame = tb.scene_frame(scene, 0.0)
    >>> sorted(frame), frame["dna"].shape, bool(frame["inscene"].all())
    (['display', 'dna', 'height', 'inscene'], (368, 368), False)

    """

    px = float(scene["nm_per_pixel"])
    wide = widen_mask(scene["dna"], px)
    centre = molecule_centre(np.asarray(scene["dna"]) > 0)
    height, (dna,), inscene = sample_frame(
        np.asarray(scene["height"], np.float32), [wide], px, theta, centre
    )
    frame = dict(height=height, dna=dna, inscene=inscene)
    if FILL_OUTSIDE_SCAN and not inscene.all():
        seed = [int(scene.get("seed", 0)), int(round(float(theta) * 1e4))]
        frame["display"] = fill_outside_scan(height, inscene, dna, seed)
    return frame


def rotation_angles(
    split: str,
    index: int,
    n_rotations: int = 16,
    seed: int = ROTATION_SEED,
) -> np.ndarray:
    """Rotations of one scene.

    Training scenes get ``n_rotations`` equally spaced rotations with a
    random phase (seeded by ``seed + index``); validation and test
    scenes get 0 and 180 degrees, as in the article.

    Parameters
    ----------
    split: str
        "train", "validation" or "test".
    index: int
        Scene index.
    n_rotations: int, optional
        Rotations of a training scene. Defaults to 16.
    seed: int, optional
        Base seed of the random phase. Defaults to 20261006.

    Returns
    -------
    np.ndarray
        Angles in radians.

    Examples
    --------
    >>> import numpy as np
    >>> import topband_simulation_helpers as tb

    >>> len(tb.rotation_angles("train", 3)), tb.rotation_angles("test", 3)
    (16, array([0.        , 3.14159265]))

    """

    if split != "train":
        return np.array([0.0, np.pi])
    phase = np.random.default_rng(seed + index).uniform(
        0, 2 * np.pi / n_rotations
    )
    return phase + 2 * np.pi * np.arange(n_rotations) / n_rotations


# ----------------------------------------------------------------------------
# Band geometry
# ----------------------------------------------------------------------------


def crop_band(
    dna: np.ndarray,
    fraction: float,
    pad_nm: float = CROP_PAD_NM,
) -> tuple[int, int]:
    """Band of a molecule by the real-data rule (square crop).

    The molecule's square crop is its bounding box's longer side plus
    ``pad_nm`` on both sides, centred on the box, as TopoStats cuts a
    grain. The band is the top ``fraction`` of the crop.

    Parameters
    ----------
    dna: np.ndarray
        Binary DNA mask on the frame grid.
    fraction: float
        Band share of the crop height (0-1).
    pad_nm: float, optional
        Crop padding in nm. Defaults to 12.0.

    Returns
    -------
    tuple[int, int]
        Rows of empty space above the molecule inside the crop, and band
        height in rows.

    Examples
    --------
    >>> import numpy as np
    >>> import topband_simulation_helpers as tb

    A molecule 40 px tall and 100 px wide sits in a 112 px crop:

    >>> dna = np.zeros((200, 200), bool)
    >>> dna[50:90, 50:150] = True
    >>> tb.crop_band(dna, 0.4)
    (36, 45)

    """

    rows = np.flatnonzero(np.asarray(dna).any(1))
    cols = np.flatnonzero(np.asarray(dna).any(0))
    h, w = rows.max() - rows.min() + 1, cols.max() - cols.min() + 1
    side = max(h, w) + 2 * pad_nm / FRAME_NM_PER_PIXEL
    top_pad = (side - h) / 2
    return int(round(top_pad)), int(round(fraction * side))


def _window(
    array: np.ndarray,
    r0: int,
    c0: int,
    fill: Any,
) -> np.ndarray:
    """``CANVAS_PX`` square window of an array; outside pixels get fill.

    Parameters
    ----------
    array: np.ndarray
        2-D array.
    r0: int
        First row of the window.
    c0: int
        First column of the window.
    fill: Any
        Value of window pixels outside the array.

    Returns
    -------
    np.ndarray
        The window.

    Examples
    --------
    >>> import numpy as np
    >>> import topband_simulation_helpers as tb

    >>> w = tb._window(np.ones((10, 10)), -5, 0, 0.0)
    >>> w.shape, float(w.sum()), float(w[:5].sum())
    ((192, 192), 100.0, 0.0)

    """

    out = np.full((CANVAS_PX, CANVAS_PX), fill, dtype=array.dtype)
    h, w = array.shape
    a, b = max(r0, 0), min(r0 + CANVAS_PX, h)
    c, d = max(c0, 0), min(c0 + CANVAS_PX, w)
    if a < b and c < d:
        out[a - r0 : b - r0, c - c0 : d - c0] = array[a:b, c:d]
    return out


def extract_canvas(
    frame: dict[str, Any],
    top_pad_px: int,
    band_px: int,
    centre_jitter: float = 0.0,
) -> dict[str, Any]:
    """Model canvas of a frame for a band of ``band_px`` rows.

    The band starts ``top_pad_px`` rows above the molecule's top and
    covers ``band_px`` rows downwards, across the whole canvas width.
    The canvas top is the band top; its centre is the midpoint of the
    molecule's columns seen inside the band (plus ``centre_jitter``
    pixels). No crop edge or molecule bottom enters the canvas. The
    frame's ``display`` heights (if any) are cut the same way, for
    figures.

    Parameters
    ----------
    frame: dict[str, Any]
        Frame with ``height``, ``dna``, ``inscene`` and optionally
        ``display``.
    top_pad_px: int
        Empty rows above the molecule inside the band.
    band_px: int
        Band height in rows (at least 2 are used).
    centre_jitter: float, optional
        Horizontal shift of the canvas in pixels. Defaults to 0.0.

    Returns
    -------
    dict[str, Any]
        ``height_nm``, ``display_nm`` (``height_nm`` with the fill
        beyond the scan, or a copy), ``dna``, ``inscene`` and
        ``observed`` canvases, the canvas origin ``r0``, ``c0`` in frame
        pixels, and ``band_rows``.

    Examples
    --------
    >>> import numpy as np
    >>> import topband_simulation_helpers as tb

    >>> dna = np.zeros((368, 368), bool)
    >>> dna[150:250, 140:220] = True
    >>> frame = dict(height=dna * 2.0, dna=dna, inscene=np.ones_like(dna))
    >>> case = tb.extract_canvas(frame, 5, 45)
    >>> case["band_rows"], int(case["observed"].sum()), case["r0"]
    (45, 8640, 63)

    """

    dna = np.asarray(frame["dna"])
    rows = np.flatnonzero(dna.any(1))
    canvas_top = rows.max() + 1 + int(top_pad_px)
    band_lo = canvas_top - int(band_px)
    cols = np.flatnonzero(dna[max(band_lo, 0) : canvas_top].any(0))
    centre = (cols.min() + cols.max()) / 2 if cols.size else dna.shape[1] / 2
    r0 = canvas_top - CANVAS_PX
    c0 = int(round(centre + centre_jitter - CANVAS_PX / 2))
    height = _window(np.asarray(frame["height"], np.float32), r0, c0, 0.0)
    mask = _window(dna, r0, c0, False)
    inscene = _window(np.asarray(frame["inscene"]), r0, c0, False)
    display = _window(
        np.asarray(frame.get("display", frame["height"]), np.float32),
        r0,
        c0,
        0.0,
    )
    band_rows = min(max(int(band_px), 2), CANVAS_PX)
    observed = np.zeros((CANVAS_PX, CANVAS_PX), bool)
    observed[CANVAS_PX - band_rows :] = True
    observed &= inscene
    return dict(
        height_nm=height,
        display_nm=display,
        dna=mask & inscene,
        inscene=inscene,
        observed=observed,
        r0=int(r0),
        c0=int(c0),
        band_rows=band_rows,
    )


def evaluation_case(frame: dict[str, Any], fraction: float) -> dict[str, Any]:
    """Canvas of a frame with the band set by the real-data rule.

    Parameters
    ----------
    frame: dict[str, Any]
        Frame with ``height``, ``dna`` and ``inscene``.
    fraction: float
        Band share of the molecule's square crop (0-1).

    Returns
    -------
    dict[str, Any]
        The canvas (see :func:`extract_canvas`) plus ``fraction``.

    Examples
    --------
    >>> import numpy as np
    >>> import topband_simulation_helpers as tb

    >>> dna = np.zeros((368, 368), bool)
    >>> dna[150:250, 140:220] = True
    >>> frame = dict(height=dna * 2.0, dna=dna, inscene=np.ones_like(dna))
    >>> tb.evaluation_case(frame, 0.4)["band_rows"]
    45

    """

    top_pad, band = crop_band(frame["dna"], fraction)
    case = extract_canvas(frame, top_pad, band)
    case["fraction"] = float(fraction)
    return case


def whole_molecule_inside(
    case: dict[str, Any], frame: dict[str, Any]
) -> bool:
    """Does the canvas hold the whole molecule of the frame?

    Parameters
    ----------
    case: dict[str, Any]
        Canvas from :func:`extract_canvas`.
    frame: dict[str, Any]
        The frame it was cut from.

    Returns
    -------
    bool
        `True` if no DNA pixel of the frame lies outside the canvas.

    Examples
    --------
    >>> import numpy as np
    >>> import topband_simulation_helpers as tb

    >>> dna = np.zeros((368, 368), bool)
    >>> dna[150:250, 140:220] = True
    >>> frame = dict(height=dna * 2.0, dna=dna, inscene=np.ones_like(dna))
    >>> tb.whole_molecule_inside(tb.evaluation_case(frame, 0.4), frame)
    True

    """

    return int(case["dna"].sum()) == int(np.asarray(frame["dna"]).sum())


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------


def generate_scene(
    seed: int,
    contour_length_nm: float,
    dna_height_nm: float,
    tip_radius_nm: float,
    noise_rms_nm: float,
    noise_source: Literal["blank_spm", "psd_model", "none"],
    noise_asset: Any,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Simulate one molecule as a native-resolution AFM scene.

    The current simulation settings are used (apply a recipe with
    ``sim.simulation_context``). Generation runs in a worker process
    and is stopped after ``timeout_s``.

    Parameters
    ----------
    seed: int
        Random seed of the molecule.
    contour_length_nm: float
        Requested contour length in nm.
    dna_height_nm: float
        Rendered DNA height in nm.
    tip_radius_nm: float
        AFM tip radius in nm.
    noise_rms_nm: float
        Noise amplitude (RMS height) in nm.
    noise_source: "blank_spm" | "psd_model" | "none"
        Noise source from ``sim.load_noise_asset``.
    noise_asset: Any
        Noise asset from ``sim.load_noise_asset``.
    timeout_s: float, optional
        Time limit in seconds. Defaults to 60.0.

    Returns
    -------
    dict[str, Any]
        ``height`` (nm), ``dna`` (bool), ``nm_per_pixel``, ``seed``,
        ``coords``, ``projected_contour_nm``, ``n_crossings`` and the
        rendering values.

    Raises
    ------
    TimeoutError
        If generation takes longer than ``timeout_s``.
    ValueError
        If the simulator rejects the seed (for example, the molecule
        does not fit in the image).

    Examples
    --------
    >>> import dna_simulation_helpers as sim
    >>> import topband_simulation_helpers as tb

    >>> with sim.simulation_context(sim.pathway_defaults(False)):
    ...     scene = tb.generate_scene(1, 768.4, 2.7, 8.7, 0.0, "none", None)
    >>> scene["height"].shape, round(scene["projected_contour_nm"])
    ((512, 512), 768)

    """

    sample = sim.generate_sample_with_timeout(
        noise_source,
        noise_asset,
        int(seed),
        float(contour_length_nm),
        False,
        (2, 4),
        float(dna_height_nm),
        float(tip_radius_nm),
        float(noise_rms_nm),
        timeout_s=timeout_s,
    )
    return dict(
        height=np.asarray(sample["afm_img"], np.float32),
        dna=np.asarray(sample["dna_mask"]) > 0,
        nm_per_pixel=float(sample["nm_per_pixel"]),
        seed=int(seed),
        coords=np.asarray(sample["coords"], np.float32),
        projected_contour_nm=float(sample["projected_contour_nm"]),
        n_crossings=int(sample["n_crossings"]),
        dna_height_nm=float(dna_height_nm),
        tip_radius_nm=float(tip_radius_nm),
        noise_rms_nm=float(noise_rms_nm),
    )


def _split_of(index: int, n_samples: int, fractions: tuple) -> str:
    """Split of a scene from its index (train first, then validation).

    Parameters
    ----------
    index: int
        Scene index.
    n_samples: int
        Number of scenes.
    fractions: tuple
        Train, validation and test shares.

    Returns
    -------
    str
        "train", "validation" or "test".

    Examples
    --------
    >>> import topband_simulation_helpers as tb

    >>> [tb._split_of(i, 10, (0.8, 0.1, 0.1)) for i in (0, 8, 9)]
    ['train', 'validation', 'test']

    """

    n_train = int(round(fractions[0] * n_samples))
    n_val = int(round(fractions[1] * n_samples))
    if index < n_train:
        return "train"
    return "validation" if index < n_train + n_val else "test"


def generate_dataset(
    out_dir: str | Path,
    n_samples: int,
    split_fractions: tuple[float, float, float],
    base_seed: int,
    contour_length_range_nm: sim.RangeSpec,
    dna_height_range_nm: sim.RangeSpec,
    tip_radius_range_nm: sim.RangeSpec,
    noise_rms_range_nm: sim.RangeSpec,
    noise_source: Literal["blank_spm", "psd_model", "none"],
    noise_asset: Any,
    band_percent: BandSpec = None,
    n_rotations: int = 16,
    filter_config: dict[str, Any] | None = None,
    timeout_s: float = 60.0,
) -> Path:
    """Generate the training scenes and write ``manifest.csv``.

    Every scene draws its contour length, DNA height, tip radius and
    noise from the ranges with a generator seeded by its seed; failing
    seeds (time-out, rejected MD run, molecule too large) are skipped.
    Each scene is saved at native resolution (``scenes/scene_XXXX.npz``)
    and gets one manifest row per rotation (16 for training scenes, 0
    and 180 degrees otherwise) holding the rotation, whether the frame's
    target passes the molecule filter, and an evaluation band share
    drawn from ``band_percent`` (40 % by default). Frames are built when
    they are loaded, so the dataset stays small.

    Parameters
    ----------
    out_dir: str | Path
        Output folder.
    n_samples: int
        Number of scenes.
    split_fractions: tuple[float, float, float]
        Train, validation and test shares (scenes in this order).
    base_seed: int
        Seed of the first scene attempt.
    contour_length_range_nm: float | list[float] | tuple[float, float]
        Contour lengths in nm.
    dna_height_range_nm: float | list[float] | tuple[float, float]
        Rendered DNA heights in nm.
    tip_radius_range_nm: float | list[float] | tuple[float, float]
        Tip radii in nm.
    noise_rms_range_nm: float | list[float] | tuple[float, float]
        Noise amplitudes (RMS) in nm.
    noise_source: "blank_spm" | "psd_model" | "none"
        Noise source from ``sim.load_noise_asset``.
    noise_asset: Any
        Noise asset from ``sim.load_noise_asset``.
    band_percent: float | list[float] | tuple[float, float] | None, optional
        Band setting for evaluation rows. Defaults to `None` (40 %).
    n_rotations: int, optional
        Rotations per training scene. Defaults to 16.
    filter_config: dict[str, Any] | None, optional
        Molecule-filter settings. Defaults to `None` (article).
    timeout_s: float, optional
        Time limit per scene in seconds. Defaults to 60.0.

    Returns
    -------
    Path
        Path of ``manifest.csv``.

    Examples
    --------
    >>> import tempfile
    >>> import dna_simulation_helpers as sim
    >>> import topband_simulation_helpers as tb

    >>> with sim.simulation_context(sim.pathway_defaults(False)):
    ...     path = tb.generate_dataset(
    ...         tempfile.mkdtemp(), 3, (0.34, 0.33, 0.33), 1, 768.4, 2.7,
    ...         8.7, 0.0, "none", None, n_rotations=2,
    ...     )  # doctest: +ELLIPSIS
    Generating 3 scenes ...
    >>> tb.load_manifest(path).split.tolist()
    ['train', 'train', 'validation', 'validation', 'test', 'test']

    """

    out = Path(out_dir)
    (out / "scenes").mkdir(parents=True, exist_ok=True)
    filter_config = filter_config or filter_settings()
    rows, seed, index = [], int(base_seed), 0
    skipped: dict[str, int] = {}
    started = time.perf_counter()
    print(f"Generating {n_samples} scenes in {out.as_posix()}/ ...")
    while index < n_samples:
        rng = np.random.default_rng(seed)
        values = [
            sim.draw_value(spec, rng)
            for spec in (
                contour_length_range_nm,
                dna_height_range_nm,
                tip_radius_range_nm,
                noise_rms_range_nm,
            )
        ]
        band_fraction = draw_band_fraction(
            band_percent, rng, EVAL_BAND_PERCENT
        )
        try:
            scene = generate_scene(
                seed, *values, noise_source, noise_asset, timeout_s
            )
        except Exception as error:  # noqa: BLE001
            reason = type(error).__name__
            skipped[reason] = skipped.get(reason, 0) + 1
            seed += 1
            continue
        split = _split_of(index, n_samples, split_fractions)
        path = Path("scenes") / f"scene_{index:04d}.npz"
        np.savez_compressed(
            out / path,
            height=scene["height"],
            dna=scene["dna"],
            nm_per_pixel=scene["nm_per_pixel"],
            seed=scene["seed"],
            coords=scene["coords"],
        )
        for k, theta in enumerate(rotation_angles(split, index, n_rotations)):
            frame = scene_frame(scene, float(theta))
            rows.append(
                dict(
                    sample_id=f"scene_{index:04d}",
                    split=split,
                    scene_path=path.as_posix(),
                    rotation=k,
                    theta=float(theta),
                    target_passes_filter=diff.passes_cropped(
                        frame["dna"], filter_config
                    ),
                    band_fraction=band_fraction,
                    seed=scene["seed"],
                    contour_nm=scene["projected_contour_nm"],
                    n_crossings=scene["n_crossings"],
                    dna_height_nm=scene["dna_height_nm"],
                    tip_radius_nm=scene["tip_radius_nm"],
                    noise_rms_nm=scene["noise_rms_nm"],
                    nm_per_pixel=scene["nm_per_pixel"],
                )
            )
        index += 1
        seed += 1
        if index % 10 == 0 or index == n_samples:
            minutes = (time.perf_counter() - started) / 60
            print(f"  {index}/{n_samples} scenes ({minutes:.1f} min)")
    manifest = out / "manifest.csv"
    table = pd.DataFrame(rows)
    table.to_csv(manifest, index=False)
    summary = dict(
        scenes=int(n_samples),
        frames=len(table),
        passing_frames=int(table.target_passes_filter.sum()),
        skipped_seeds=skipped,
        band_percent=describe_band(band_percent, EVAL_BAND_PERCENT),
        filter=dict(
            max_molecules=filter_config["max_molecules"],
            require_closed=filter_config["require_closed"],
        ),
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"Done: {summary['frames']} frames, {summary['passing_frames']} "
        f"with a target that passes the filter; skipped seeds: "
        f"{skipped or 'none'}"
    )
    return manifest


def sanity_cases(
    seeds: list[int],
    contour_length_nm: float,
    dna_height_range_nm: sim.RangeSpec,
    tip_radius_range_nm: sim.RangeSpec,
    noise_rms_range_nm: sim.RangeSpec,
    noise_source: Literal["blank_spm", "psd_model", "none"],
    noise_asset: Any,
    band_percent: BandSpec = None,
    filter_config: dict[str, Any] | None = None,
    timeout_s: float = 60.0,
    max_extra_seeds: int = 10,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Simulate a few molecules and cut their top bands, for a check.

    Each seed gives one scene (with values drawn from the ranges) at 0
    degrees; its band share is drawn from ``band_percent`` (40 % by
    default) and applied by the real-data rule. A seed that fails is
    replaced by the next one.

    Parameters
    ----------
    seeds: list[int]
        One seed per molecule.
    contour_length_nm: float
        Contour length in nm.
    dna_height_range_nm: float | list[float] | tuple[float, float]
        Rendered DNA heights in nm.
    tip_radius_range_nm: float | list[float] | tuple[float, float]
        Tip radii in nm.
    noise_rms_range_nm: float | list[float] | tuple[float, float]
        Noise amplitudes (RMS) in nm.
    noise_source: "blank_spm" | "psd_model" | "none"
        Noise source from ``sim.load_noise_asset``.
    noise_asset: Any
        Noise asset from ``sim.load_noise_asset``.
    band_percent: float | list | tuple | None, optional
        Band setting in percent. Defaults to `None` (40 %).
    filter_config: dict[str, Any] | None, optional
        Molecule-filter settings. Defaults to `None` (article).
    timeout_s: float, optional
        Time limit per molecule. Defaults to 60.0.
    max_extra_seeds: int, optional
        Replacement seeds tried per failing seed. Defaults to 10.

    Returns
    -------
    tuple[list[dict[str, Any]], list[str]]
        Canvases (see :func:`evaluation_case`) and titles giving the
        seed, contour length and whether the molecule passes the filter.

    Raises
    ------
    RuntimeError
        If no replacement seed works.

    Examples
    --------
    >>> import dna_simulation_helpers as sim
    >>> import topband_simulation_helpers as tb

    >>> with sim.simulation_context(sim.pathway_defaults(False)):
    ...     cases, titles = tb.sanity_cases([1], 768.4, 2.7, 8.7, 0.0,
    ...                                     "none", None)
    >>> len(cases), cases[0]["band_rows"] > 0
    (1, True)

    """

    filter_config = filter_config or filter_settings()
    cases, titles = [], []
    for seed in seeds:
        for attempt in range(max_extra_seeds + 1):
            rng = np.random.default_rng(seed + attempt)
            values = [
                sim.draw_value(spec, rng)
                for spec in (
                    dna_height_range_nm,
                    tip_radius_range_nm,
                    noise_rms_range_nm,
                )
            ]
            try:
                scene = generate_scene(
                    seed + attempt,
                    contour_length_nm,
                    *values,
                    noise_source,
                    noise_asset,
                    timeout_s,
                )
                break
            except Exception as error:  # noqa: BLE001
                print(
                    f"Seed {seed + attempt} skipped "
                    f"({type(error).__name__})."
                )
        else:
            raise RuntimeError(f"No valid molecule near seed {seed}")
        frame = scene_frame(scene, 0.0)
        fraction = draw_band_fraction(band_percent, rng, EVAL_BAND_PERCENT)
        cases.append(evaluation_case(frame, fraction))
        passes = diff.passes_cropped(frame["dna"], filter_config)
        titles.append(
            f"Seed {scene['seed']}: {scene['projected_contour_nm']:.0f} nm, "
            f"{'passes' if passes else 'fails'} the filter"
        )
    return cases, titles


def load_scene(path: str | Path) -> dict[str, Any]:
    """Load a scene written by :func:`generate_dataset`.

    Parameters
    ----------
    path: str | Path
        The ``.npz`` file.

    Returns
    -------
    dict[str, Any]
        ``height`` (float32, nm), ``dna`` (bool), ``nm_per_pixel`` and
        any other stored arrays.

    Examples
    --------
    >>> import topband_simulation_helpers as tb

    >>> scene = tb.load_scene(
    ...     "assets/reference-scenes/scenes/validation_000.npz")
    >>> scene["height"].dtype, scene["dna"].dtype
    (dtype('float32'), dtype('bool'))

    """

    with np.load(Path(path), allow_pickle=False) as z:
        scene = {k: z[k] for k in z.files}
    scene["height"] = np.asarray(scene["height"], np.float32)
    scene["dna"] = np.asarray(scene["dna"]) > 0
    scene["nm_per_pixel"] = float(scene["nm_per_pixel"])
    return scene


def load_manifest(path: str | Path) -> pd.DataFrame:
    """Read a dataset manifest and resolve its scene paths.

    Parameters
    ----------
    path: str | Path
        ``manifest.csv`` written by :func:`generate_dataset`.

    Returns
    -------
    pd.DataFrame
        The manifest with ``scene_path`` made absolute.

    Raises
    ------
    FileNotFoundError
        If the manifest does not exist.

    Examples
    --------
    >>> import topband_simulation_helpers as tb

    >>> m = tb.load_manifest("assets/reference-scenes/manifest.csv")
    >>> sorted(m.split.unique())
    ['test', 'validation']

    """

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No manifest at {path.as_posix()}")
    table = pd.read_csv(path)
    table["scene_path"] = [
        str((path.parent / p).resolve()) for p in table.scene_path
    ]
    return table


# ----------------------------------------------------------------------------
# Real scans
# ----------------------------------------------------------------------------


def load_real_scan(path: str | Path) -> dict[str, Any]:
    """Load a filtered real scan with its grain labels.

    The shared ``common-assets/example-frames/relaxed_scan55.npz`` holds
    the TopoStats-filtered height image of Scan 55 and TopoStats'
    height-threshold grains as labels (1, 2, ...).

    Parameters
    ----------
    path: str | Path
        The ``.npz`` file (``height_nm``, ``reference_labels``,
        ``nm_per_pixel``, ``scan_id``).

    Returns
    -------
    dict[str, Any]
        ``height`` (nm), ``labels``, ``nm_per_pixel`` and ``name``.

    Examples
    --------
    >>> import topband_simulation_helpers as tb

    >>> scan = tb.load_real_scan(
    ...     "../common-assets/example-frames/relaxed_scan55.npz")
    >>> scan["name"], scan["height"].shape, int(scan["labels"].max())
    ('REL00055', (512, 512), 3)

    """

    with np.load(Path(path), allow_pickle=False) as z:
        return dict(
            height=np.asarray(z["height_nm"], np.float32),
            labels=np.asarray(z["reference_labels"]).astype(np.int32),
            nm_per_pixel=float(z["nm_per_pixel"]),
            name=str(z["scan_id"]) if "scan_id" in z.files else "scan",
        )


def grain_crops(
    labels: np.ndarray,
    padding_px: int = TOPOSTATS_CROP_PADDING_PX,
) -> list[dict[str, Any]]:
    """Square crops of labelled grains, cut as TopoStats cuts them.

    The grain's bounding box is padded by ``padding_px`` on every side,
    the shorter side is then widened to make a square (half on each
    side, the odd pixel at the far end), and a square that extends past
    the image is shifted back inside. Grains whose crop touches the
    border are flagged.

    Parameters
    ----------
    labels: np.ndarray
        Grain labels (0 = background).
    padding_px: int, optional
        Crop padding in native pixels. Defaults to 10.

    Returns
    -------
    list[dict[str, Any]]
        Per grain: ``grain`` (label), ``bbox`` (r0, c0, r1, c1),
        ``mask`` and ``edge``.

    Examples
    --------
    >>> import topband_simulation_helpers as tb

    The crops of Scan 55 (TopoStats: 211, 172 and 240 pixels):

    >>> scan = tb.load_real_scan(
    ...     "../common-assets/example-frames/relaxed_scan55.npz")
    >>> [g["bbox"] for g in tb.grain_crops(scan["labels"])]
    [(52, 277, 263, 488), (156, 27, 328, 199), (272, 137, 512, 377)]

    """

    def fit(lo: int, hi: int, size: int) -> tuple[int, int]:
        if lo < 0:
            hi, lo = hi - lo, 0
        if hi > size:
            lo, hi = max(lo - (hi - size), 0), size
        return lo, hi

    out = []
    for grain in range(1, int(labels.max()) + 1):
        mask = labels == grain
        rows, cols = np.nonzero(mask)
        if rows.size == 0:
            continue
        r0, r1 = (
            int(rows.min()) - padding_px,
            int(rows.max()) + 1 + padding_px,
        )
        c0, c1 = (
            int(cols.min()) - padding_px,
            int(cols.max()) + 1 + padding_px,
        )
        d = (r1 - r0) - (c1 - c0)
        if d > 0:
            c0, c1 = c0 - d // 2, c1 + d - d // 2
        elif d < 0:
            r0, r1 = r0 - (-d) // 2, r1 + (-d) - (-d) // 2
        r0, r1 = fit(r0, r1, labels.shape[0])
        c0, c1 = fit(c0, c1, labels.shape[1])
        out.append(
            dict(
                grain=grain,
                bbox=(r0, c0, int(r1), int(c1)),
                mask=mask,
                edge=bool(
                    r0 == 0
                    or c0 == 0
                    or r1 == labels.shape[0]
                    or c1 == labels.shape[1]
                ),
            )
        )
    return out


def real_frame(
    scan: dict[str, Any],
    grain: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Frame of one real grain and its crop geometry.

    The scan is resampled at 0 degrees onto a frame centred on the
    grain; pixels beyond the scan edge are flagged in ``inscene``, as
    in the article. With ``FILL_OUTSIDE_SCAN`` (the default) the frame
    also holds ``display``: the heights with those pixels filled with
    tiles of the scan's own background, for figures. The geometry gives
    the band rule of the article's real data: the band starts at the
    top edge of the grain's TopoStats crop and covers a share of the
    crop height.

    Parameters
    ----------
    scan: dict[str, Any]
        Output of :func:`load_real_scan`.
    grain: int
        Grain label.

    Returns
    -------
    tuple[dict[str, Any], dict[str, Any]]
        The frame (``height``, ``dna``, ``inscene``, ``other``: other
        grains, and ``display`` when filled) and the geometry
        (``top_pad_px``, ``crop_height_px``, ``crop_height_nm``,
        ``edge``, ``grain``, ``scan``).

    Raises
    ------
    ValueError
        If the scan has no grain with that label.

    Examples
    --------
    >>> import topband_simulation_helpers as tb

    The article's REL00055 grain 1 (6-row top pad, 251.1 nm crop):

    >>> scan = tb.load_real_scan(
    ...     "../common-assets/example-frames/relaxed_scan55.npz")
    >>> frame, geometry = tb.real_frame(scan, 1)
    >>> geometry["top_pad_px"], round(geometry["crop_height_nm"], 1)
    (6, 251.1)

    """

    crops = {g["grain"]: g for g in grain_crops(scan["labels"])}
    if grain not in crops:
        raise ValueError(f"The scan has no grain {grain}")
    g = crops[grain]
    px = scan["nm_per_pixel"]
    other = (scan["labels"] > 0) & ~g["mask"]
    centre = molecule_centre(g["mask"])
    height, (dna, other_f), inscene = sample_frame(
        scan["height"], [g["mask"], other], px, 0.0, centre, mode="nearest"
    )
    factor = FRAME_NM_PER_PIXEL / px
    r0, _, r1, _ = g["bbox"]
    top_edge = (r1 - 0.5 - centre[0]) / factor + 0.5 + (FRAME_PX - 1) / 2
    rows = np.flatnonzero(dna.any(1))
    geometry = dict(
        top_pad_px=int(round(top_edge)) - (int(rows.max()) + 1),
        crop_height_px=(r1 - r0) / factor,
        crop_height_nm=(r1 - r0) * px,
        edge=g["edge"],
        grain=int(grain),
        scan=scan["name"],
    )
    frame = dict(height=height, dna=dna, inscene=inscene, other=other_f)
    if FILL_OUTSIDE_SCAN and not inscene.all():
        frame["display"] = fill_outside_scan(
            height, inscene, dna | other_f, grain
        )
    return frame, geometry


def real_case(
    frame: dict[str, Any],
    geometry: dict[str, Any],
    fraction: float,
) -> dict[str, Any]:
    """Canvas of a real grain with the top ``fraction`` of its crop.

    Parameters
    ----------
    frame: dict[str, Any]
        Frame from :func:`real_frame`.
    geometry: dict[str, Any]
        Geometry from :func:`real_frame`.
    fraction: float
        Band share of the crop height (0-1).

    Returns
    -------
    dict[str, Any]
        The canvas (see :func:`extract_canvas`) plus ``fraction``.

    Examples
    --------
    >>> import topband_simulation_helpers as tb

    The article's 40 % band of REL00055 grain 1 is 50 rows:

    >>> scan = tb.load_real_scan(
    ...     "../common-assets/example-frames/relaxed_scan55.npz")
    >>> case = tb.real_case(*tb.real_frame(scan, 1), 0.4)
    >>> case["band_rows"], case["r0"], case["c0"]
    (50, 55, 92)

    """

    band = int(round(fraction * geometry["crop_height_px"]))
    case = extract_canvas(frame, geometry["top_pad_px"], max(2, band))
    case["fraction"] = float(fraction)
    return case


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------


def plot_band_pair(
    case: dict[str, Any],
    title: str = "",
    axes: tuple[plt.Axes, plt.Axes] | None = None,
) -> tuple[plt.Axes, plt.Axes]:
    """Show a whole molecule next to what its top band reveals.

    Left: the canvas heights with the band edge marked. Right: only the
    band; the hidden part is grey. Scale bars are 100 nm.

    Parameters
    ----------
    case: dict[str, Any]
        Canvas from :func:`extract_canvas`.
    title: str, optional
        Title above the left panel. Defaults to "".
    axes: tuple[plt.Axes, plt.Axes] | None, optional
        Two axes to draw on. Defaults to `None` (new figure).

    Returns
    -------
    tuple[plt.Axes, plt.Axes]
        The two axes.

    Examples
    --------
    >>> import numpy as np
    >>> import topband_simulation_helpers as tb

    >>> dna = np.zeros((368, 368), bool)
    >>> dna[150:250, 140:220] = True
    >>> frame = dict(height=dna * 2.0, dna=dna, inscene=np.ones_like(dna))
    >>> axes = tb.plot_band_pair(tb.evaluation_case(frame, 0.4), "demo")
    >>> axes[1].get_title()
    'Top band only (40 %)'

    """

    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(8, 4))
    extent = (0, CANVAS_PX * FRAME_NM_PER_PIXEL) * 2
    height = case.get("display_nm", case["height_nm"])
    shown = np.where(case["observed"], height, np.nan)
    hidden = np.where(~case["observed"], 1.0, np.nan)
    band_edge = (CANVAS_PX - case["band_rows"]) * FRAME_NM_PER_PIXEL
    axes[0].imshow(
        height,
        cmap="afmhot",
        vmin=-0.5,
        vmax=3.5,
        origin="lower",
        extent=extent,
    )
    axes[0].axhline(band_edge, color="cyan", linewidth=1, linestyle="--")
    axes[0].set_title(title or "Whole molecule")
    axes[1].imshow(
        hidden, cmap="Greys", vmin=0, vmax=4, origin="lower", extent=extent
    )
    axes[1].imshow(
        shown,
        cmap="afmhot",
        vmin=-0.5,
        vmax=3.5,
        origin="lower",
        extent=extent,
    )
    share = case.get("fraction")
    axes[1].set_title(
        "Top band only"
        + (f" ({100 * share:.0f} %)" if share is not None else "")
    )
    axes[0].plot([20, 120], [16, 16], color="white", linewidth=3)
    axes[0].text(70, 22, "100 nm", color="white", ha="center", fontsize=8)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    return axes


def plot_cases(
    cases: list[dict[str, Any]],
    titles: list[str],
) -> plt.Figure:
    """Show several molecules, each with its top band.

    Parameters
    ----------
    cases: list[dict[str, Any]]
        Canvases from :func:`extract_canvas`.
    titles: list[str]
        One title per molecule.

    Returns
    -------
    plt.Figure
        The figure (two panels per molecule).

    Examples
    --------
    >>> import numpy as np
    >>> import topband_simulation_helpers as tb

    >>> dna = np.zeros((368, 368), bool)
    >>> dna[150:250, 140:220] = True
    >>> frame = dict(height=dna * 2.0, dna=dna, inscene=np.ones_like(dna))
    >>> fig = tb.plot_cases([tb.evaluation_case(frame, 0.4)], ["demo"])
    >>> len(fig.axes)
    2

    """

    fig, axes = plt.subplots(
        len(cases), 2, figsize=(8, 4 * len(cases)), squeeze=False
    )
    for row, case, title in zip(axes, cases, titles):
        plot_band_pair(case, title, row)
    fig.tight_layout()
    return fig


def filter_examples(frame: dict[str, Any]) -> dict[str, np.ndarray]:
    """Configurations that show what the molecule filter does.

    From one simulated frame: its own molecule, the molecule with a
    short gap cut into the strand (broken ends), the molecule next to a
    copy of itself (two molecules), and a figure eight (one molecule
    with a crossing).

    Parameters
    ----------
    frame: dict[str, Any]
        A frame whose DNA mask is one closed molecule.

    Returns
    -------
    dict[str, np.ndarray]
        Name to binary mask, cropped around the DNA.

    Examples
    --------
    >>> import topband_simulation_helpers as tb
    >>> import dna_diffusion_helpers as diff

    >>> frame = dict(dna=diff.demo_masks(368)["ring (1)"])
    >>> list(tb.filter_examples(frame))[:2]
    ['one closed molecule', 'broken strand']

    """

    dna = np.asarray(frame["dna"]) > 0
    rows, cols = np.nonzero(dna)
    pad = 12
    sl = (
        slice(max(rows.min() - pad, 0), rows.max() + pad + 1),
        slice(max(cols.min() - pad, 0), cols.max() + pad + 1),
    )
    own = dna[sl]
    skeleton = diff.prepare_skeleton(own, diff.FILTER_CONFIG)[0]
    points = np.argwhere(skeleton)
    cut = points[len(points) // 3]
    yy, xx = np.ogrid[: own.shape[0], : own.shape[1]]
    broken = own & ((yy - cut[0]) ** 2 + (xx - cut[1]) ** 2 > 6**2)
    gap = 8
    two = np.zeros((own.shape[0], 2 * own.shape[1] + gap), bool)
    two[:, : own.shape[1]] = own
    two[:, own.shape[1] + gap :] = own
    eight = diff.demo_masks(size=160, width=3)["figure eight (1)"]
    rows, cols = np.nonzero(eight)
    eight = eight[
        max(rows.min() - pad, 0) : rows.max() + pad + 1,
        max(cols.min() - pad, 0) : cols.max() + pad + 1,
    ]
    return {
        "one closed molecule": own,
        "broken strand": broken,
        "two molecules": two,
        "figure eight": eight,
    }


def plot_filter_examples(
    examples: dict[str, np.ndarray],
    config: dict[str, Any],
) -> plt.Figure:
    """Trace example configurations and show the filter's verdict.

    Parameters
    ----------
    examples: dict[str, np.ndarray]
        Name to binary mask (see :func:`filter_examples`).
    config: dict[str, Any]
        Filter settings (see :func:`filter_settings`).

    Returns
    -------
    plt.Figure
        One panel per example: the mask in grey, the traced molecules in
        colour, crossings in white, and the verdict in the title.

    Examples
    --------
    >>> import dna_diffusion_helpers as diff
    >>> import topband_simulation_helpers as tb

    >>> masks = {"ring": diff.demo_masks()["ring (1)"]}
    >>> fig = tb.plot_filter_examples(masks, tb.filter_settings())
    >>> fig.axes[0].get_title().splitlines()[0]
    'ring: ACCEPTED'

    """

    fig, axes = plt.subplots(
        1, len(examples), figsize=(3.6 * len(examples), 3.8)
    )
    axes = np.atleast_1d(axes)
    for ax, (name, mask) in zip(axes, examples.items()):
        ok, result = diff.passes_molecule_filter(mask, config)
        diff.plot_trace(mask, result, ax=ax)
        ends = result["endpoints"] + result["unpaired_branches"]
        ax.set_title(
            f"{name}: {'ACCEPTED' if ok else 'REJECTED'}\n"
            f"{result['num_molecules']} molecule(s), "
            f"{result['num_crossings']} crossing(s), {ends} free end(s)",
            fontsize=9,
            color="black" if ok else "firebrick",
        )
    fig.tight_layout()
    return fig
