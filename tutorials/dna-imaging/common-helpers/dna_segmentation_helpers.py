"""U-Net segmentation of DNA and TopoStats, shared by the tutorials.

The segmentation tutorial trains two-headed U-Nets that segment DNA
(output channel 0) and highlight crossings (channel 1) in AFM height
maps, and connects them to TopoStats for tracing. Other tutorials use
the same networks and the same TopoStats connection to measure contour
lengths, so they live here.

Heights in nm are clipped to ``NORMALIZATION_BOUNDS_NM`` and scaled to
0-1, then resized (aspect ratio kept, bilinear) and centre-padded to
``TARGET_SIZE`` pixels; network outputs are restored to the native
pixels before they are thresholded.

Key Features
------------
- **Networks**

    The residual two-headed U-Net (`ResUNetTwoHeads`) and the plain
    U-Net (`SimpleUNet`, layer for layer Deeplay's ``UNet2d``), and the
    preprocessing that matches their checkpoints.

- **TopoStats with a PyTorch U-Net**

    TopoStats 2.4.2 is connected to a PyTorch checkpoint for the current
    session (`install_topostats_unet_patch` with `TorchUNetPredictor`),
    and runs on ``.spm`` scans (`run_topostats`) or on height maps held
    in memory (`trace_images`).

Module Structure
----------------
Classes:

- `ResidualBlock`, `UpBlock`, `ResUNetTwoHeads`: Residual U-Net with
  DNA and crossing heads.

- `_ConvBlock`, `_Blocks`, `SimpleUNet`: Plain U-Net.

- `TorchUNetPredictor`: A checkpoint packaged as TopoStats' U-Net.

Functions:

- `load_array(path)`, `normalize_height(image, lower, upper)`,
  `resize_and_pad_np(array, target_size, mode, fill)`,
  `prepare_height(image, ...)`, `restore_probability(probability,
  geometry)`, `crop_to_molecule(arrays, reference_mask, padding_px)`,
  `predict_native(model, height_nm, ...)`

    Preprocessing and prediction at native resolution.

- `valid_group_count(...)`, `count_parameters(model)`,
  `checkpoint_for(use_md, architecture, checkpoint_dir)`,
  `load_checkpoint(model, path, device)`,
  `save_checkpoint(model, path, metadata, history)`

    Networks and checkpoints.

- `check_topostats_version()`, `topostats_runtime_info()`,
  `prepare_colab_import_hooks()`, `install_topostats_unet_patch(cls)`,
  `quiet_topostats()`, `load_topostats_config(yaml_path)`,
  `select_topostats_yaml(...)`, `update_nested(config, overrides)`,
  `exposed_topostats_settings(yaml_path)`,
  `build_topostats_config(...)`, `prepare_topostats_config(...)`,
  `run_topostats(spm_path, config, quiet)`, `molecule_table(result)`,
  `show_topostats_results(result, title)`

    TopoStats on ``.spm`` scans.

- `trace_images(images, nm_per_pixel, config, ...)`,
  `traced_grains(result) -> dict[int, dict]`

    TopoStats on height maps held in memory.

- `load_spm_height(path, config_yaml, channel, gaussian_size)`

    An ``.spm`` scan flattened by TopoStats' filters.

- `install_topostats_spline_fix() -> bool`

    In-memory fix of a TopoStats 2.4.2 splining assertion.

- `show_figure(fig)`, `display_df(frame)`

    Notebook display.

Attributes:

- `TARGET_SIZE`: int

    Network input size in pixels (512).

- `NORMALIZATION_BOUNDS_NM`: tuple[float, float]

    Height range mapped to 0-1 (-1 to 5 nm).

- `DEFAULT_RES_UNET_CONFIG`: dict[str, Any]

    Settings of the provided Res-U-Nets.

- `CHECKPOINT_FILES`: dict[tuple[str, str], str]

    File name of the provided checkpoint per pathway and architecture.

Examples
--------
>>> import numpy as np
>>> import dna_segmentation_helpers as seg

Segment a height map with the provided MD Res-U-Net:

>>> predictor = seg.TorchUNetPredictor(
...     "../segmentation/checkpoints/md_res_unet.pt", device="cpu"
... )
>>> probability = predictor.native_probability(np.zeros((64, 80)))
>>> probability.shape
(64, 80)

"""

from __future__ import annotations

import json
import logging
import random
import sys
import types
from collections.abc import Callable
from copy import deepcopy
from importlib import resources
from importlib.util import spec_from_loader
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
import yaml
from PIL import Image
from scipy import ndimage as ndi

DEFAULT_RES_UNET_CONFIG = dict(
    in_channels=1,
    channels=[32, 64, 128, 256],
    dropout=0.05,
    norm_groups=8,
)

TARGET_SIZE = 512


NORMALIZATION_BOUNDS_NM = (-1.0, 5.0)


CHECKPOINT_FILES = {
    ("md", "residual"): "md_res_unet.pt",
    ("md", "simple"): "md_simple_unet.pt",
    ("non_md", "residual"): "non_md_res_unet.pt",
    ("non_md", "simple"): "non_md_simple_unet.pt",
}


def load_array(path: str | Path) -> np.ndarray:
    """Load a ``.npy`` array or an image as a 2-D float32 array.

    Colour images are converted to one channel by averaging red, green and
    blue.

    Parameters
    ----------
    path: str | Path
        File to load.

    Returns
    -------
    np.ndarray
        2-D float32 array.

    Examples
    --------
    >>> import dna_segmentation_helpers as seg

    >>> image = seg.load_array("../common-assets/real-test-data/image_5.npy")
    >>> image.shape, image.dtype
    ((512, 512), dtype('float32'))

    """

    path = Path(path)
    if path.suffix.lower() == ".npy":
        array = np.load(path)
    else:
        with Image.open(path) as image:
            array = np.asarray(image)
    array = np.asarray(array)
    if array.ndim == 3:
        array = array[..., :3].mean(axis=-1)
    return np.asarray(np.squeeze(array), dtype=np.float32)


def normalize_height(
    image: np.ndarray,
    lower: float = NORMALIZATION_BOUNDS_NM[0],
    upper: float = NORMALIZATION_BOUNDS_NM[1],
) -> np.ndarray:
    """Clip a height map to ``[lower, upper]`` nm and scale it to 0-1.

    Fixed physical bounds (rather than per-image percentiles) give a DNA
    strand of a given height the same input value in every image.

    Parameters
    ----------
    image: np.ndarray
        Height map in nm.
    lower: float, optional
        Height mapped to 0 in nm. Defaults to -1.0.
    upper: float, optional
        Height mapped to 1 in nm. Defaults to 5.0.

    Returns
    -------
    np.ndarray
        Normalised float32 array.

    Raises
    ------
    ValueError
        If ``upper`` is not larger than ``lower``.

    Examples
    --------
    >>> import numpy as np
    >>> import dna_segmentation_helpers as seg

    >>> seg.normalize_height(np.array([-2.0, -1.0, 2.0, 5.0, 9.0]))
    array([0. , 0. , 0.5, 1. , 1. ], dtype=float32)

    """

    image = np.nan_to_num(np.asarray(image, dtype=np.float32))
    if upper <= lower:
        raise ValueError("Invalid normalization bounds.")
    return ((np.clip(image, lower, upper) - lower) / (upper - lower)).astype(
        np.float32
    )


def resize_and_pad_np(
    array: np.ndarray,
    target_size: int,
    mode: Literal["bilinear", "nearest", "bicubic"],
    fill: float = 0.0,
) -> np.ndarray:
    """Resize an array keeping its aspect ratio and pad it to a square.

    The longer side becomes ``target_size``; the array is centred on a
    square canvas filled with ``fill``.

    Parameters
    ----------
    array: np.ndarray
        2-D array.
    target_size: int
        Side of the output in pixels.
    mode: "bilinear" | "nearest" | "bicubic"
        Interpolation: "bilinear" for images and soft targets, "nearest"
        for binary masks.
    fill: float, optional
        Value of the padding. Defaults to 0.0.

    Returns
    -------
    np.ndarray
        Array of shape ``(target_size, target_size)``.

    Examples
    --------
    >>> import numpy as np
    >>> import dna_segmentation_helpers as seg

    >>> out = seg.resize_and_pad_np(np.ones((100, 50)), 64, "nearest")
    >>> out.shape, int(out.sum())
    ((64, 64), 2048)

    """

    array = np.ascontiguousarray(
        np.nan_to_num(np.squeeze(np.asarray(array, dtype=np.float32)))
    )
    height, width = array.shape[-2:]
    scale = min(target_size / height, target_size / width)
    new_h, new_w = max(1, int(round(height * scale))), max(
        1, int(round(width * scale))
    )
    kwargs: dict[str, Any] = dict(size=(new_h, new_w), mode=mode)
    if mode in {"bilinear", "bicubic"}:
        kwargs["align_corners"] = False
    resized = F.interpolate(torch.from_numpy(array)[None, None], **kwargs)[
        0, 0
    ].numpy()
    canvas = np.full((target_size, target_size), fill, dtype=np.float32)
    top, left = (target_size - new_h) // 2, (target_size - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized
    return np.ascontiguousarray(canvas)


def prepare_height(
    image: np.ndarray,
    target_size: int = TARGET_SIZE,
    lower: float = NORMALIZATION_BOUNDS_NM[0],
    upper: float = NORMALIZATION_BOUNDS_NM[1],
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Prepare one height map as network input.

    The heights are normalised with :func:`normalize_height`, resized so
    the longer side is ``target_size`` (bilinear, aspect ratio kept) and
    centre-padded with the normalised value of 0 nm. The geometry needed
    by :func:`restore_probability` is returned as well.

    Parameters
    ----------
    image: np.ndarray
        Height map in nm.
    target_size: int, optional
        Network input size in pixels. Defaults to 512.
    lower: float, optional
        Lower normalisation bound in nm. Defaults to -1.0.
    upper: float, optional
        Upper normalisation bound in nm. Defaults to 5.0.

    Returns
    -------
    tuple[torch.Tensor, dict[str, Any]]
        Input tensor of shape ``(1, 1, target_size, target_size)`` and the
        geometry (original shape, resized shape and offsets).

    Examples
    --------
    >>> import numpy as np
    >>> import dna_segmentation_helpers as seg

    >>> tensor, geometry = seg.prepare_height(np.zeros((300, 200)))
    >>> tuple(tensor.shape), geometry["resized_shape"]
    ((1, 1, 512, 512), (512, 341))

    """

    image = normalize_height(image, lower, upper)
    height, width = image.shape
    scale = min(target_size / height, target_size / width)
    new_h, new_w = max(1, round(height * scale)), max(1, round(width * scale))
    top, left = (target_size - new_h) // 2, (target_size - new_w) // 2
    resized = F.interpolate(
        torch.from_numpy(np.ascontiguousarray(image))[None, None],
        size=(new_h, new_w),
        mode="bilinear",
        align_corners=False,
    )
    background = float(np.clip(-lower / (upper - lower), 0, 1))
    canvas = torch.full(
        (1, 1, target_size, target_size), background, dtype=torch.float32
    )
    canvas[..., top : top + new_h, left : left + new_w] = resized
    return canvas, dict(
        original_shape=(height, width),
        top=top,
        left=left,
        resized_shape=(new_h, new_w),
        target_size=target_size,
    )


def restore_probability(
    probability: np.ndarray, geometry: dict[str, Any]
) -> np.ndarray:
    """Map a network probability map back to the native pixels.

    The padding added by :func:`prepare_height` is removed and the
    continuous probabilities are resized to the original shape before any
    threshold is applied.

    Parameters
    ----------
    probability: np.ndarray
        Probability map of shape ``(target_size, target_size)``.
    geometry: dict[str, Any]
        Geometry returned by :func:`prepare_height`.

    Returns
    -------
    np.ndarray
        Probabilities with the original image shape, clipped to 0-1.

    Examples
    --------
    >>> import numpy as np
    >>> import dna_segmentation_helpers as seg

    >>> _, geometry = seg.prepare_height(np.zeros((300, 200)))
    >>> seg.restore_probability(np.full((512, 512), 0.7), geometry).shape
    (300, 200)

    """

    top, left = geometry["top"], geometry["left"]
    height, width = geometry["resized_shape"]
    unpadded = np.asarray(probability, dtype=np.float32)[
        top : top + height, left : left + width
    ]
    restored = F.interpolate(
        torch.from_numpy(np.ascontiguousarray(unpadded))[None, None],
        size=geometry["original_shape"],
        mode="bilinear",
        align_corners=False,
    )
    return restored[0, 0].numpy().clip(0, 1)


def crop_to_molecule(
    arrays: list[np.ndarray],
    reference_mask: np.ndarray,
    padding_px: int,
) -> list[np.ndarray]:
    """Crop arrays to the bounding box of a mask plus a margin.

    This mimics a TopoStats grain crop, so the network sees the molecule
    at about the scale the provided checkpoints were trained on. The
    margin is clipped at the image border; an empty mask leaves the
    arrays unchanged.

    Parameters
    ----------
    arrays: list[np.ndarray]
        Arrays with the same shape as ``reference_mask``.
    reference_mask: np.ndarray
        Mask whose non-zero pixels define the molecule.
    padding_px: int
        Margin on every side in pixels.

    Returns
    -------
    list[np.ndarray]
        The cropped arrays.

    Examples
    --------
    >>> import numpy as np
    >>> import dna_segmentation_helpers as seg

    >>> mask = np.zeros((100, 100))
    >>> mask[40:50, 30:60] = 1
    >>> image, = seg.crop_to_molecule([np.ones((100, 100))], mask, 5)
    >>> image.shape
    (20, 40)

    """

    rows, cols = np.nonzero(reference_mask > 0.5)
    if rows.size == 0:
        return arrays
    r0 = max(0, int(rows.min()) - padding_px)
    r1 = min(reference_mask.shape[0], int(rows.max()) + padding_px + 1)
    c0 = max(0, int(cols.min()) - padding_px)
    c1 = min(reference_mask.shape[1], int(cols.max()) + padding_px + 1)
    return [np.ascontiguousarray(a[r0:r1, c0:c1]) for a in arrays]


def valid_group_count(num_channels: int, max_groups: int = 8) -> int:
    """Largest GroupNorm group count that divides the channel count.

    Tries ``max_groups``, 8, 4, 2 and 1 in this order.

    Parameters
    ----------
    num_channels: int
        Number of channels to normalise.
    max_groups: int, optional
        Preferred number of groups. Defaults to 8.

    Returns
    -------
    int
        A group count that divides ``num_channels``.

    Examples
    --------
    >>> import dna_segmentation_helpers as seg

    >>> seg.valid_group_count(32), seg.valid_group_count(6)
    (8, 2)

    """

    for groups in (int(max_groups), 8, 4, 2, 1):
        if groups <= num_channels and num_channels % groups == 0:
            return groups
    return 1


def count_parameters(model: torch.nn.Module) -> int:
    """Number of trainable parameters of a network.

    Parameters
    ----------
    model: torch.nn.Module
        The network.

    Returns
    -------
    int
        Number of trainable parameters.

    Examples
    --------
    >>> import torch
    >>> import dna_segmentation_helpers as seg

    >>> seg.count_parameters(torch.nn.Linear(10, 2))
    22

    """

    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def checkpoint_for(
    use_md: bool,
    architecture: Literal["residual", "simple"],
    checkpoint_dir: str | Path = "checkpoints",
) -> Path:
    """Return the provided checkpoint for a pathway and architecture.

    Parameters
    ----------
    use_md: bool
        `True` for the networks trained on MD data, `False` for non-MD.
    architecture: "residual" | "simple"
        Res-U-Net or plain U-Net.
    checkpoint_dir: str | Path, optional
        Folder with the checkpoints. Defaults to "checkpoints".

    Returns
    -------
    Path
        Path of the checkpoint file.

    Raises
    ------
    ValueError
        If ``architecture`` is neither "residual" nor "simple".

    Examples
    --------
    >>> import dna_segmentation_helpers as seg

    >>> seg.checkpoint_for(True, "residual").as_posix()
    'checkpoints/md_res_unet.pt'
    >>> seg.checkpoint_for(False, "simple").name
    'non_md_simple_unet.pt'

    """

    key = ("md" if use_md else "non_md", architecture)
    if key not in CHECKPOINT_FILES:
        raise ValueError(
            "architecture must be 'residual' or 'simple', "
            f"got {architecture!r}"
        )
    return Path(checkpoint_dir) / CHECKPOINT_FILES[key]


def load_checkpoint(
    model: torch.nn.Module,
    path: str | Path,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load weights into a network and return the checkpoint's records.

    Accepts the checkpoints provided with this tutorial (``state_dict``,
    ``metadata``, ``history``), plain state dictionaries, and state
    dictionaries saved from a Deeplay or Lightning application (keys
    prefixed with ``model.``). The network is moved to ``device`` and set
    to evaluation mode.

    Parameters
    ----------
    model: torch.nn.Module
        Network with the matching architecture.
    path: str | Path
        Checkpoint file.
    device: str | torch.device, optional
        Device for the network. Defaults to "cpu".

    Returns
    -------
    dict[str, Any]
        Everything in the checkpoint except the weights (for example
        ``metadata`` and ``history``).

    Raises
    ------
    RuntimeError
        If the weights do not fit the network's architecture.

    Examples
    --------
    >>> import tempfile
    >>> import torch
    >>> import dna_segmentation_helpers as seg

    >>> path = tempfile.mktemp(suffix=".pt")
    >>> _ = seg.save_checkpoint(torch.nn.Linear(3, 1), path, {"note": "x"})
    >>> info = seg.load_checkpoint(torch.nn.Linear(3, 1), path)
    >>> info["metadata"]
    {'note': 'x'}

    """

    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    state = (
        payload.get("state_dict", payload)
        if isinstance(payload, dict)
        else payload
    )
    if any(key.startswith("model.") for key in state):
        state = {
            k.removeprefix("model."): v
            for k, v in state.items()
            if k.startswith("model.")
        }
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return (
        {k: v for k, v in payload.items() if k != "state_dict"}
        if isinstance(payload, dict)
        else {}
    )


def save_checkpoint(
    model: torch.nn.Module,
    path: str | Path,
    metadata: dict[str, Any] | None = None,
    history: list[dict[str, Any]] | None = None,
) -> Path:
    """Save a network in the format of the provided checkpoints.

    Parameters
    ----------
    model: torch.nn.Module
        The network.
    path: str | Path
        Output file; missing folders are created.
    metadata: dict[str, Any] | None, optional
        Description of the network and its training. Defaults to `None`.
    history: list[dict[str, Any]] | None, optional
        Per-epoch training history. Defaults to `None`.

    Returns
    -------
    Path
        Path of the written file.

    Examples
    --------
    >>> import tempfile
    >>> import torch
    >>> import dna_segmentation_helpers as seg

    >>> path = seg.save_checkpoint(
    ...     torch.nn.Linear(3, 1), tempfile.mktemp(suffix=".pt")
    ... )
    >>> sorted(torch.load(path, weights_only=True))
    ['history', 'metadata', 'state_dict']

    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(
        dict(
            state_dict=state, metadata=metadata or {}, history=history or []
        ),
        path,
    )
    return path


def predict_native(
    model: torch.nn.Module,
    height_nm: np.ndarray,
    bounds: tuple[float, float] = NORMALIZATION_BOUNDS_NM,
    target_size: int = TARGET_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the network on one height map at its native size.

    The map is prepared with :func:`prepare_height`, passed through the
    network, and both probability maps are restored to the input shape
    with :func:`restore_probability`.

    Parameters
    ----------
    model: torch.nn.Module
        Network returning DNA and crossing logits.
    height_nm: np.ndarray
        Height map in nm.
    bounds: tuple[float, float], optional
        Normalisation bounds in nm. Defaults to ``(-1.0, 5.0)``.
    target_size: int, optional
        Network input size in pixels. Defaults to 512.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        DNA and crossing probabilities with the shape of ``height_nm``.

    Examples
    --------
    >>> import numpy as np
    >>> import torch
    >>> import dna_segmentation_helpers as seg

    A 1x1 convolution standing in for the U-Net:

    >>> dna, cross = seg.predict_native(
    ...     torch.nn.Conv2d(1, 2, 1), np.zeros((300, 200)), target_size=64
    ... )
    >>> dna.shape, cross.shape
    ((300, 200), (300, 200))

    """

    device = next(model.parameters()).device
    tensor, geometry = prepare_height(height_nm, target_size, *bounds)
    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(tensor.to(device)))[0].cpu().numpy()
    return restore_probability(prob[0], geometry), restore_probability(
        prob[1], geometry
    )


def show_figure(fig: plt.Figure) -> None:
    """Display a Matplotlib figure in the notebook and close it.

    Displaying the figure object explicitly works whatever Matplotlib
    backend is active; some libraries (such as TopoStats' plotting
    set-up) can leave a backend behind after which ``plt.show()`` shows
    nothing. Outside a notebook, ``plt.show()`` is used.

    Parameters
    ----------
    fig: plt.Figure
        The figure.

    Returns
    -------
    None
        The figure is displayed.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import dna_segmentation_helpers as seg

    >>> fig, ax = plt.subplots()
    >>> seg.show_figure(fig)  # doctest: +SKIP

    """

    try:
        from IPython import get_ipython
        from IPython.display import display

        if get_ipython() is not None:
            display(fig)
            plt.close(fig)
            return
    except ImportError:  # pragma: no cover
        pass
    plt.show()


def display_df(frame: pd.DataFrame) -> None:
    """Display a table in the notebook (printed outside a notebook).

    Parameters
    ----------
    frame: pd.DataFrame
        The table.

    Returns
    -------
    None
        The table is displayed.

    Examples
    --------
    >>> import pandas as pd
    >>> import dna_segmentation_helpers as seg

    >>> seg.display_df(pd.DataFrame({"a": [1]}))  # doctest: +SKIP

    """

    try:
        from IPython.display import display

        display(frame)
    except ImportError:  # pragma: no cover
        print(frame.to_string())


_ORIGINAL_PREDICT_UNET = None


_REAL_KERAS = None


_PATCH_INSTALLED = False


REQUIRED_TOPOSTATS = (2, 4, 2)


PYTORCH_SUFFIXES = (".pt", ".pth", ".ckpt")


def _colab_legacy_find_spec(
    finder: Any, fullname: str, path: Any = None, target: Any = None
) -> Any:
    """Use a legacy Colab finder's loader through Python's spec API.

    Parameters
    ----------
    finder: Any
        The legacy import hook (has ``find_module``).
    fullname: str
        Name of the module being imported.
    path: Any, optional
        Package search path. Defaults to `None`.
    target: Any, optional
        Unused (part of the ``find_spec`` signature). Defaults to `None`.

    Returns
    -------
    Any
        A module spec, or `None` if the hook does not handle the module.

    """

    loader = finder.find_module(fullname, path)
    return None if loader is None else spec_from_loader(fullname, loader)


def prepare_colab_import_hooks() -> int:
    """Add ``find_spec`` to legacy Colab PyDrive import hooks if needed.

    Python 3.10/3.11 otherwise emit an ImportWarning before calling the
    hook's ``find_module``. TopoStats' Feret module promotes warnings to
    errors, which can stop imports of ``topostats.processing`` in Colab.
    This adapter preserves the hook's loader and Drive authentication;
    it neither removes hooks nor changes warning filters. Modern Colab
    hooks and local Python environments are left as they are.

    Returns
    -------
    int
        Number of legacy hooks adapted. Calling this again returns zero
        unless Colab has registered another legacy hook.

    Examples
    --------
    >>> import dna_segmentation_helpers as seg

    Outside Colab there is nothing to adapt:

    >>> seg.prepare_colab_import_hooks()
    0

    """

    adapted = 0
    for finder in tuple(sys.meta_path):
        finder_type = type(finder)
        if (
            finder_type.__name__
            in ("_PyDriveImportHook", "_PyDrive2ImportHook")
            and finder_type.__module__.startswith("google.colab.")
            and not callable(getattr(finder, "find_spec", None))
            and callable(getattr(finder, "find_module", None))
        ):
            finder.find_spec = types.MethodType(
                _colab_legacy_find_spec, finder
            )
            adapted += 1
    return adapted


def check_topostats_version() -> str:
    """Check the 2.4 API and require the contour profile on Python 3.12.

    Older versions use a different configuration format and internals, so
    the presets in ``configs/`` and the U-Net connection would fail with
    confusing errors.

    Returns
    -------
    str
        The installed TopoStats version.

    Raises
    ------
    RuntimeError
        If the TopoStats API or Python compatibility profile is missing;
        the message points to the section 0 setup script.

    Examples
    --------
    >>> import dna_segmentation_helpers as seg

    >>> seg.check_topostats_version()  # doctest: +SKIP
    '2.4.2'

    """

    prepare_colab_import_hooks()

    import importlib.metadata
    import re

    try:
        version = importlib.metadata.version("topostats")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            "TopoStats is not installed. Run: python setup_topostats.py "
            "(or run the notebook's section 0 setup)."
        ) from exc
    numbers = tuple(int(n) for n in re.findall(r"\d+", version)[:3])
    if numbers < REQUIRED_TOPOSTATS or numbers[:2] != REQUIRED_TOPOSTATS[:2]:
        raise RuntimeError(
            f"Section 15 needs the TopoStats 2.4 API but {version} is "
            "installed. Run: python setup_topostats.py, then restart "
            "the session if TopoStats was already imported."
        )
    if sys.version_info[:2] >= (3, 12):
        info = topostats_runtime_info()
        if info["profile"] != "asap-contour":
            raise RuntimeError(
                "Official TopoStats 2.4.2 does not support Python 3.12. "
                "Run python setup_topostats.py to install the verified "
                "ASAP contour profile; do not bypass Requires-Python."
            )
    return version


def topostats_runtime_info() -> dict[str, Any]:
    """Report the installed TopoStats build.

    The ASAP Python 3.12 build (``setup_topostats.py``) leaves a receipt,
    ``topostats/asap_profile.json``, describing what it changed; for the
    official package the profile is "official".

    Returns
    -------
    dict[str, Any]
        ``version``, ``python``, ``profile`` and
        ``knot_classification`` (whether Jones-polynomial knot
        classification is available), plus the receipt's entries.

    Raises
    ------
    importlib.metadata.PackageNotFoundError
        If TopoStats is not installed.

    Examples
    --------
    >>> import dna_segmentation_helpers as seg

    >>> sorted(seg.topostats_runtime_info())[:3]  # doctest: +SKIP
    ['knot_classification', 'profile', 'python']

    """

    from importlib.metadata import distribution

    dist = distribution("topostats")
    receipt = Path(dist.locate_file("topostats/asap_profile.json"))
    info = {
        "version": dist.version,
        "python": sys.version.split()[0],
        "profile": "official",
        "knot_classification": True,
    }
    if receipt.is_file():
        profile = json.loads(receipt.read_text(encoding="utf-8"))
        profile["requires_python"] = profile.pop("python")
        info.update(profile)
    return info


def install_topostats_unet_patch(predictor_cls: type) -> None:
    """Let TopoStats use a PyTorch U-Net from the notebook.

    TopoStats' grain detection loads the network given by
    ``grains.unet_config.model_path`` (with Keras in the official release)
    and calls ``predict_unet`` on every grain crop. Both are intercepted
    in memory only:

    - a model path ending in ``.pt``, ``.pth`` or ``.ckpt`` is loaded with
      ``predictor_cls`` (defined in the notebook), which builds the right
      network from the checkpoint; other paths still go to Keras;
    - each grain crop is preprocessed exactly as during training, and its
      probability map is restored to the crop's pixels before the
      ``confidence`` threshold is applied.

    No installed file is changed; restarting the kernel undoes the patch.
    Installing it twice is harmless.

    Parameters
    ----------
    predictor_cls: type
        Class with ``__init__(model_path)``, ``input_shape`` and
        ``native_probability(image, lower_norm_bound, upper_norm_bound)``.

    Returns
    -------
    None
        TopoStats is patched for this session.

    Raises
    ------
    RuntimeError
        If TopoStats 2.4.2 is not installed (see
        :func:`check_topostats_version`).

    Examples
    --------
    >>> import dna_segmentation_helpers as seg

    >>> seg.install_topostats_unet_patch(TorchUNetPredictor)  # doctest: +SKIP

    """

    global _ORIGINAL_PREDICT_UNET, _REAL_KERAS, _PATCH_INSTALLED
    check_topostats_version()
    import topostats
    import topostats.grains as grains
    import topostats.unet_masking as masking

    # Official TopoStats: grains.improve_grain_segmentation_unet calls
    # keras.models.load_model.
    if _REAL_KERAS is None:
        _REAL_KERAS = grains.keras
    real_keras = _REAL_KERAS

    def load_model(path: str | Path, *args: Any, **kwargs: Any) -> Any:
        if str(path).lower().endswith(PYTORCH_SUFFIXES):
            return predictor_cls(path)
        return real_keras.models.load_model(path, *args, **kwargs)

    keras_models = types.ModuleType("keras.models")
    keras_models.__getattr__ = lambda name: getattr(real_keras.models, name)
    keras_models.load_model = load_model
    keras_proxy = types.ModuleType("keras")
    keras_proxy.__getattr__ = lambda name: getattr(real_keras, name)
    keras_proxy.models = keras_models
    grains.keras = keras_proxy

    # Builds whose grains.py imports a PyTorch adapter module instead.
    try:
        import topostats.torch_unet as adapter
    except ImportError:
        adapter = types.ModuleType("topostats.torch_unet")
        sys.modules["topostats.torch_unet"] = adapter
        topostats.torch_unet = adapter
    adapter.TorchUNetPredictor = predictor_cls

    if _ORIGINAL_PREDICT_UNET is None:
        _ORIGINAL_PREDICT_UNET = masking.predict_unet

    def predict_unet(
        image: np.ndarray,
        model: Any,
        confidence: float,
        model_input_shape: tuple[int | None, ...],
        upper_norm_bound: float,
        lower_norm_bound: float,
    ) -> np.ndarray:
        if not isinstance(model, predictor_cls):
            return _ORIGINAL_PREDICT_UNET(
                image,
                model,
                confidence,
                model_input_shape,
                upper_norm_bound,
                lower_norm_bound,
            )
        probability = model.native_probability(
            image,
            lower_norm_bound=lower_norm_bound,
            upper_norm_bound=upper_norm_bound,
        )
        foreground = probability > confidence
        return np.stack([~foreground, foreground], axis=-1)

    grains.predict_unet = predict_unet
    masking.predict_unet = predict_unet
    _PATCH_INSTALLED = True


def quiet_topostats() -> None:
    """Show only warnings and errors from TopoStats and its readers.

    Returns
    -------
    None
        The log levels are changed.

    Examples
    --------
    >>> import dna_segmentation_helpers as seg

    >>> seg.quiet_topostats()  # doctest: +SKIP

    """

    for name in ("topostats", "AFMReader"):
        logging.getLogger(name).setLevel(logging.WARNING)
    try:
        from loguru import logger as _loguru

        _loguru.remove()
        _loguru.add(sys.stderr, level="WARNING")
    except ImportError:
        pass


def load_topostats_config(yaml_path: str | Path) -> dict[str, Any]:
    """Read a TopoStats YAML configuration file.

    Parameters
    ----------
    yaml_path: str | Path
        The YAML file.

    Returns
    -------
    dict[str, Any]
        The configuration.

    Raises
    ------
    ValueError
        If the file does not hold a YAML mapping.

    Examples
    --------
    >>> import dna_segmentation_helpers as seg

    >>> config = seg.load_topostats_config(
    ...     "../segmentation/configs/topostats_relaxed.yaml"
    ... )
    >>> config["grains"]["unet_config"]["confidence"]
    0.3

    """

    with open(yaml_path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a TopoStats YAML mapping in {yaml_path}.")
    return config


def select_topostats_yaml(
    source: str = "preset",
    preset: str = "relaxed",
    custom_yaml: str | Path = "",
) -> Path:
    """Choose a TopoStats preset (default) or a full YAML of your own.

    Presets are ``configs/topostats_<preset>.yaml`` relative to the
    working folder (the segmentation tutorial's folder). A custom YAML is
    the base configuration, not a list of exposed settings; input and
    output paths, checkpoint, cores and plot saving are still set by
    :func:`prepare_topostats_config`.

    Parameters
    ----------
    source: str, optional
        "preset" or "custom". Defaults to "preset".
    preset: str, optional
        "relaxed", "supercoiled" or "minicircle". Defaults to "relaxed".
    custom_yaml: str | Path, optional
        Path of the custom YAML. Defaults to "".

    Returns
    -------
    Path
        Path of the YAML file.

    Raises
    ------
    ValueError
        If ``source`` or ``preset`` is unknown, or ``custom_yaml`` is
        empty for a custom source.
    FileNotFoundError
        If the YAML file does not exist.

    Examples
    --------
    >>> import dna_segmentation_helpers as seg

    >>> seg.select_topostats_yaml("preset", "minicircle").name
    ... # doctest: +SKIP
    'topostats_minicircle.yaml'

    """

    if source == "preset":
        if preset not in ("relaxed", "supercoiled", "minicircle"):
            raise ValueError(
                "Preset must be relaxed, supercoiled or minicircle."
            )
        path = Path("configs") / f"topostats_{preset}.yaml"
    elif source == "custom":
        if not str(custom_yaml).strip():
            raise ValueError(
                "Set TOPOSTATS_CUSTOM_YAML to the path of your TopoStats "
                "YAML."
            )
        path = Path(custom_yaml).expanduser()
    else:
        raise ValueError(
            "TOPOSTATS_CONFIG_SOURCE must be 'preset' or 'custom'."
        )
    if not path.is_file():
        raise FileNotFoundError(
            f"TopoStats YAML was not found: {path.resolve()}"
        )
    return path


def update_nested(
    config: dict[str, Any], overrides: dict[str, Any]
) -> dict[str, Any]:
    """Recursively update a nested configuration dictionary in place.

    Parameters
    ----------
    config: dict[str, Any]
        Configuration to update.
    overrides: dict[str, Any]
        New values; nested dictionaries update nested sections.

    Returns
    -------
    dict[str, Any]
        ``config`` (updated in place).

    Examples
    --------
    >>> import dna_segmentation_helpers as seg

    >>> config = {"grains": {"threshold": 0.7, "padding": 10}}
    >>> seg.update_nested(config, {"grains": {"padding": 30}})
    {'grains': {'threshold': 0.7, 'padding': 30}}

    """

    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(config.get(key), dict):
            update_nested(config[key], value)
        else:
            config[key] = value
    return config


TOPOSTATS_EXPOSED_SETTINGS = {
    # notebook name: path inside the TopoStats configuration
    "confidence": ("grains", "unet_config", "confidence"),
    "lower_norm_bound": ("grains", "unet_config", "lower_norm_bound"),
    "upper_norm_bound": ("grains", "unet_config", "upper_norm_bound"),
    "remove_disconnected_grains": (
        "grains",
        "unet_config",
        "remove_disconnected_grains",
    ),
    "filter_threshold_method": ("filter", "threshold_method"),
    "filter_gaussian_size": ("filter", "gaussian_size"),
    "grain_threshold_nm": ("grains", "threshold_absolute"),
    "grain_area_thresholds_nm2": ("grains", "area_thresholds"),
    "grain_crop_padding": ("grains", "grain_crop_padding"),
    "remove_edge_intersecting_grains": (
        "grains",
        "remove_edge_intersecting_grains",
    ),
    "pruning_max_length_nm": (
        "disordered_tracing",
        "pruning_params",
        "max_length",
    ),
    "node_joining_length_nm": ("nodestats", "node_joining_length"),
    "node_extend_dist_nm": ("nodestats", "node_extend_dist"),
}


def exposed_topostats_settings(yaml_path: str | Path) -> dict[str, Any]:
    """Read the settings shown in the notebook from a TopoStats preset.

    Parameters
    ----------
    yaml_path: str | Path
        The preset (``configs/topostats_*.yaml``).

    Returns
    -------
    dict[str, Any]
        Notebook name to value, for every entry of
        ``TOPOSTATS_EXPOSED_SETTINGS``.

    Examples
    --------
    >>> import dna_segmentation_helpers as seg

    >>> settings = seg.exposed_topostats_settings(
    ...     "../segmentation/configs/topostats_minicircle.yaml"
    ... )
    >>> settings["confidence"], settings["grain_threshold_nm"]
    (0.5, [1.0])

    """

    config = load_topostats_config(yaml_path)
    values = {}
    for name, keys in TOPOSTATS_EXPOSED_SETTINGS.items():
        node = config
        for key in keys:
            node = node[key]
        values[name] = node
    return values


def build_topostats_config(
    yaml_path: str | Path,
    settings: dict[str, Any],
    spm_path: str | Path,
    model_path: str | Path | None,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Load a preset or custom YAML, apply overrides and validate it.

    Parameters
    ----------
    yaml_path: str | Path
        A preset or a full custom TopoStats 2.4.2 YAML.
    settings: dict[str, Any]
        Notebook name to value (see ``TOPOSTATS_EXPOSED_SETTINGS``).
    spm_path: str | Path
        The scan to process.
    model_path: str | Path | None
        U-Net checkpoint; `None` uses TopoStats' height thresholding only.
    output_dir: str | Path
        Folder for TopoStats' output files.

    Returns
    -------
    dict[str, Any]
        Configuration ready for :func:`run_topostats`.

    Raises
    ------
    KeyError
        If ``settings`` contains a name that is not in
        ``TOPOSTATS_EXPOSED_SETTINGS``.
    RuntimeError
        If TopoStats 2.4.2 is not installed.

    Examples
    --------
    >>> import dna_segmentation_helpers as seg

    >>> preset = "../segmentation/configs/topostats_relaxed.yaml"
    >>> config = seg.build_topostats_config(
    ...     preset, seg.exposed_topostats_settings(preset),
    ...     "../common-assets/example-spm/scan.spm",
    ...     "../segmentation/checkpoints/md_res_unet.pt", "topostats_output",
    ... )  # doctest: +SKIP

    """

    config = load_topostats_config(yaml_path)
    for name, value in settings.items():
        keys = TOPOSTATS_EXPOSED_SETTINGS[name]
        node = config
        for key in keys[:-1]:
            node = node[key]
        node[keys[-1]] = value
    return prepare_topostats_config(config, spm_path, model_path, output_dir)


def prepare_topostats_config(
    config: dict[str, Any],
    spm_path: str | Path,
    model_path: str | Path | None,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Complete a TopoStats configuration for a run inside the notebook.

    Sets the input and output folders and the U-Net checkpoint, runs on
    one core, switches off TopoStats' own plot files (the notebook draws
    its own figures), validates the configuration against TopoStats'
    schema and adds the plotting dictionary that the command-line tool
    normally adds.

    Parameters
    ----------
    config: dict[str, Any]
        Configuration from :func:`load_topostats_config`.
    spm_path: str | Path
        The scan to process.
    model_path: str | Path | None
        U-Net checkpoint; `None` uses height thresholding only.
    output_dir: str | Path
        Folder for TopoStats' output files.

    Returns
    -------
    dict[str, Any]
        The validated configuration.

    Raises
    ------
    RuntimeError
        If TopoStats 2.4.2 is not installed.
    schema.SchemaError
        If the configuration does not fit TopoStats' schema.

    Examples
    --------
    >>> import dna_segmentation_helpers as seg

    >>> config = seg.prepare_topostats_config(
    ...     seg.load_topostats_config(
    ...         "../segmentation/configs/topostats_relaxed.yaml"
    ...     ),
    ...     "../common-assets/example-spm/scan.spm",
    ...     "../segmentation/checkpoints/md_res_unet.pt", "topostats_output",
    ... )  # doctest: +SKIP

    """

    check_topostats_version()

    from topostats.config import update_plotting_config
    from topostats.validation import DEFAULT_CONFIG_SCHEMA, validate_config

    quiet_topostats()
    config = deepcopy(config)
    config["base_dir"] = Path(spm_path).resolve().parent
    config["output_dir"] = Path(output_dir).resolve()
    config["file_ext"] = Path(spm_path).suffix.lower()
    config["cores"] = 1
    config["grains"]["unet_config"]["model_path"] = (
        None if model_path is None else str(Path(model_path).resolve())
    )
    config["plotting"]["run"] = False
    validate_config(
        config,
        schema=DEFAULT_CONFIG_SCHEMA,
        config_type="YAML configuration file",
    )
    config["output_dir"].mkdir(parents=True, exist_ok=True)
    config["plotting"]["plot_dict"] = yaml.safe_load(
        (
            resources.files("topostats") / "plotting_dictionary.yaml"
        ).read_text()
    )
    config["plotting"] = update_plotting_config(config["plotting"])
    # Some TopoStats stages save diagnostic plots even when plotting is
    # off; the notebook draws its own figures, so no plot files are
    # written at all.
    for options in config["plotting"]["plot_dict"].values():
        options["save"] = False
        options["core_set"] = False
    return config


def run_topostats(
    spm_path: str | Path, config: dict[str, Any], quiet: bool = True
) -> dict[str, Any]:
    """Run the full TopoStats pipeline on one scan in the notebook.

    Filtering, grain detection (height threshold, then the U-Net on every
    grain crop), grain statistics, disordered tracing, node statistics
    (crossings), ordered tracing, splining and curvature.

    Parameters
    ----------
    spm_path: str | Path
        The ``.spm`` scan.
    config: dict[str, Any]
        Output of :func:`prepare_topostats_config` or
        :func:`build_topostats_config`.
    quiet: bool, optional
        Hide TopoStats' information messages. Defaults to `True`.

    Returns
    -------
    dict[str, Any]
        ``filename``, ``topostats`` (the processed TopoStats object), the
        data frames ``molecules``, ``grains``, ``image_stats``,
        ``disordered`` and ``branches``, and ``pixel_nm``.

    Raises
    ------
    RuntimeError
        If the configuration names a PyTorch checkpoint but
        :func:`install_topostats_unet_patch` has not been called.

    Examples
    --------
    >>> import dna_segmentation_helpers as seg

    >>> result = seg.run_topostats(spm_path, config)  # doctest: +SKIP
    >>> seg.molecule_table(result)  # doctest: +SKIP

    """

    prepare_colab_import_hooks()

    from topostats.io import LoadScans
    from topostats.processing import process_scan

    model_path = config["grains"]["unet_config"].get("model_path")
    if (
        model_path
        and str(model_path).lower().endswith(PYTORCH_SUFFIXES)
        and not _PATCH_INSTALLED
    ):
        raise RuntimeError(
            "TopoStats cannot load a PyTorch checkpoint by itself. Run "
            "seg.install_topostats_unet_patch(seg.TorchUNetPredictor) "
            "first."
        )
    if quiet:
        quiet_topostats()

    # An absolute path keeps TopoStats' processed files inside
    # config["output_dir"].
    scans = LoadScans([Path(spm_path).resolve()], config=config)
    scans.get_data()
    scan = next(iter(scans.img_dict.values()))
    (
        filename,
        grain_df,
        topo,
        image_df,
        disordered_df,
        branch_df,
        molecule_df,
    ) = process_scan(
        scan,
        base_dir=config["base_dir"],
        filter_config=config["filter"],
        grains_config=config["grains"],
        grainstats_config=config["grainstats"],
        disordered_tracing_config=config["disordered_tracing"],
        nodestats_config=config["nodestats"],
        ordered_tracing_config=config["ordered_tracing"],
        splining_config=config["splining"],
        curvature_config=config["curvature"],
        plotting_config=config["plotting"],
        output_dir=config["output_dir"],
    )
    if not getattr(topo, "grain_crops", None):
        print(
            f"TopoStats found no molecules in {Path(spm_path).name}. "
            "If an error is shown above, fix that first; otherwise try a "
            "lower grain_threshold_nm or smaller "
            "grain_area_thresholds_nm2, or another preset."
        )
    return dict(
        runtime_profile=topostats_runtime_info(),
        filename=filename,
        topostats=topo,
        molecules=molecule_df,
        grains=grain_df,
        image_stats=image_df,
        disordered=disordered_df,
        branches=branch_df,
        pixel_nm=float(topo.pixel_to_nm_scaling),
    )


MOLECULE_COLUMNS = [
    "grain",
    "molecule",
    "contour_length_nm",
    "circular",
    "crossings_in_grain",
]


def molecule_table(result: dict[str, Any]) -> pd.DataFrame:
    """Per-molecule contour lengths, circularity and crossings.

    Parameters
    ----------
    result: dict[str, Any]
        Output of :func:`run_topostats`.

    Returns
    -------
    pd.DataFrame
        One row per traced molecule with ``grain``, ``molecule``,
        ``contour_length_nm``, ``circular`` and ``crossings_in_grain``;
        empty (same columns) when nothing was traced.

    Examples
    --------
    >>> import types
    >>> import dna_segmentation_helpers as seg

    >>> empty = {"topostats": types.SimpleNamespace(grain_crops=None)}
    >>> table = seg.molecule_table(empty)
    >>> len(table), list(table.columns[:3])
    (0, ['grain', 'molecule', 'contour_length_nm'])

    """

    topo = result["topostats"]
    rows = []
    for grain_number, crop in (
        getattr(topo, "grain_crops", None) or {}
    ).items():
        trace = getattr(crop, "_ordered_trace", None) or getattr(
            crop, "ordered_trace", None
        )
        molecules = getattr(trace, "molecule_data", None) or {}
        nodes = (
            getattr(crop, "_nodes", None)
            or getattr(crop, "nodes", None)
            or {}
        )
        for molecule_number, molecule in molecules.items():
            length = getattr(molecule, "contour_length", None)
            rows.append(
                dict(
                    grain=int(grain_number),
                    molecule=int(molecule_number),
                    contour_length_nm=(
                        None if length is None else float(length) * 1e9
                    ),
                    circular=getattr(molecule, "circular", None),
                    crossings_in_grain=len(nodes),
                )
            )
    return pd.DataFrame(rows, columns=MOLECULE_COLUMNS)


def show_topostats_results(
    result: dict[str, Any], title: str = ""
) -> pd.DataFrame:
    """Show the filtered scan, the U-Net grain mask and the traces.

    Three panels: TopoStats' filtered image, the grain mask produced by
    the U-Net, and the ordered traces (splines) labelled with grain number
    and contour length; the molecule table is displayed below. The figure
    is drawn in Matplotlib's default style, because TopoStats changes the
    global style.

    Parameters
    ----------
    result: dict[str, Any]
        Output of :func:`run_topostats`.
    title: str, optional
        Figure title. Defaults to "".

    Returns
    -------
    pd.DataFrame
        The per-molecule table (see :func:`molecule_table`).

    Examples
    --------
    >>> import dna_segmentation_helpers as seg

    >>> table = seg.show_topostats_results(result, "scan")  # doctest: +SKIP

    """

    topo = result["topostats"]
    pixel_nm = result["pixel_nm"]
    if result.get("runtime_profile", {}).get("knot_classification") is False:
        print(
            "ASAP contour profile: Jones-polynomial knot/link "
            "classification is omitted. "
            "Contour length, circularity and crossing counts are "
            "computed normally."
        )
    image = np.asarray(topo.image)
    ny, nx = image.shape
    extent = (0, nx * pixel_nm, ny * pixel_nm, 0)
    mask = (
        np.asarray(topo.full_mask_tensor)[..., 1]
        if getattr(topo, "full_mask_tensor", None) is not None
        else None
    )

    # TopoStats applies its own Matplotlib style globally; draw this
    # figure in the default style.
    with plt.style.context("default"):
        return _draw_topostats_results(
            result, topo, pixel_nm, image, extent, mask, title
        )


def _draw_topostats_results(
    result: dict[str, Any],
    topo: Any,
    pixel_nm: float,
    image: np.ndarray,
    extent: tuple[float, float, float, float],
    mask: np.ndarray | None,
    title: str,
) -> pd.DataFrame:
    """Draw the three panels of :func:`show_topostats_results`.

    Parameters
    ----------
    result: dict[str, Any]
        Output of :func:`run_topostats`.
    topo: Any
        The processed TopoStats object.
    pixel_nm: float
        Pixel size in nm.
    image: np.ndarray
        Filtered height map.
    extent: tuple[float, float, float, float]
        Image extent in nm for ``imshow``.
    mask: np.ndarray | None
        Grain mask, or `None`.
    title: str
        Figure title.

    Returns
    -------
    pd.DataFrame
        The per-molecule table.

    Examples
    --------
    >>> import dna_segmentation_helpers as seg

    >>> seg._draw_topostats_results(
    ...     result, topo, 1.0, image, extent, mask, ""
    ... )  # doctest: +SKIP

    """

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.2))
    axes[0].imshow(image, cmap="afmhot", vmin=-1, vmax=4, extent=extent)
    axes[0].set_title("Filtered image (TopoStats)")
    axes[1].imshow(image, cmap="gray", vmin=-1, vmax=4, extent=extent)
    if mask is not None:
        axes[1].imshow(
            np.ma.masked_where(~mask, mask),
            cmap="autumn",
            alpha=0.55,
            extent=extent,
        )
    axes[1].set_title("Grain mask from the U-Net")
    axes[2].imshow(image, cmap="gray", vmin=-1, vmax=4, extent=extent)
    colours = plt.cm.tab10.colors
    table = molecule_table(result)
    for k, (grain_number, crop) in enumerate(
        (getattr(topo, "grain_crops", None) or {}).items()
    ):
        trace = getattr(crop, "_ordered_trace", None) or getattr(
            crop, "ordered_trace", None
        )
        molecules = getattr(trace, "molecule_data", None) or {}
        bbox = getattr(crop, "_bbox", None) or getattr(crop, "bbox", None)
        for molecule in molecules.values():
            coords = getattr(molecule, "splined_coords", None)
            if coords is None or len(coords) == 0:
                coords = getattr(molecule, "ordered_coords", None)
            if coords is None or len(coords) == 0 or bbox is None:
                continue
            rows = (np.asarray(coords)[:, 0] + bbox[0]) * pixel_nm
            cols = (np.asarray(coords)[:, 1] + bbox[1]) * pixel_nm
            colour = colours[k % len(colours)]
            axes[2].plot(cols, rows, "-", color=colour, linewidth=1.4)
            length = getattr(molecule, "contour_length", None)
            label = f"G{grain_number}" + (
                f": {float(length) * 1e9:.0f} nm" if length else ""
            )
            axes[2].text(
                cols.mean(),
                max(rows.min() - 4 * pixel_nm, 0),
                label,
                color="white",
                fontsize=9,
                ha="center",
                va="bottom",
                clip_on=True,
                bbox=dict(
                    facecolor=colour, alpha=0.75, pad=1.5, edgecolor="none"
                ),
            )
    axes[2].set_title("Ordered traces (splines)")
    for ax in axes:
        ax.set_xlabel("x (nm)")
        ax.set_ylabel("y (nm)")
    if title:
        fig.suptitle(title)
    plt.tight_layout()
    show_figure(plt.gcf())
    display_df(table.round(1))
    return table


# ────────────────────────────────────────────────────────────────────────────
# Networks
# ────────────────────────────────────────────────────────────────────────────


class ResidualBlock(nn.Module):
    """Two 3×3 convolutions with GroupNorm and a shortcut connection.

    The main path is convolution, GroupNorm, ReLU, dropout, convolution
    and GroupNorm. The shortcut is the identity when the channel count is
    unchanged and a 1×1 convolution otherwise. Their sum is passed through
    a ReLU.

    Parameters
    ----------
    in_channels: int
        Input channels.
    out_channels: int
        Output channels.
    dropout: float, optional
        Dropout probability between the convolutions. Defaults to 0.05.
    norm_groups: int, optional
        Preferred number of GroupNorm groups (see
        `valid_group_count`). Defaults to 8.

    Attributes
    ----------
    main: nn.Sequential
        The main path.
    shortcut: nn.Module
        The shortcut: identity or 1×1 convolution.

    Methods
    -------
    `forward(x) -> torch.Tensor`
        Apply the block.

    Examples
    --------
    >>> block = ResidualBlock(1, 32)
    >>> tuple(block(torch.rand(2, 1, 64, 64)).shape)
    (2, 32, 64, 64)

    """

    main: nn.Sequential
    shortcut: nn.Module

    def __init__(
        self: ResidualBlock,
        in_channels: int,
        out_channels: int,
        dropout: float = 0.05,
        norm_groups: int = 8,
    ) -> None:
        """Create the layers.

        Parameters
        ----------
        in_channels: int
            Input channels.
        out_channels: int
            Output channels.
        dropout: float, optional
            Dropout probability. Defaults to 0.05.
        norm_groups: int, optional
            Preferred number of GroupNorm groups. Defaults to 8.

        """

        super().__init__()
        groups = valid_group_count(out_channels, norm_groups)
        self.main = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(groups, out_channels),
        )
        if in_channels == out_channels:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Conv2d(
                in_channels, out_channels, kernel_size=1, bias=False
            )

    def forward(self: ResidualBlock, x: torch.Tensor) -> torch.Tensor:
        """Apply the block.

        Parameters
        ----------
        x: torch.Tensor
            Input of shape ``(B, in_channels, H, W)``.

        Returns
        -------
        torch.Tensor
            Output of shape ``(B, out_channels, H, W)``.

        Examples
        --------
        >>> block = ResidualBlock(32, 32)
        >>> tuple(block(torch.rand(1, 32, 16, 16)).shape)
        (1, 32, 16, 16)

        """

        return F.relu(self.main(x) + self.shortcut(x), inplace=True)


class UpBlock(nn.Module):
    """Decoder step of the Res-U-Net.

    The input is upsampled (bilinear) to the size of the skip connection,
    its channels are reduced with a 1×1 convolution, the skip connection
    is concatenated, and a :class:`ResidualBlock` combines the two.

    Parameters
    ----------
    in_channels: int
        Channels of the input from the deeper level.
    skip_channels: int
        Channels of the skip connection.
    out_channels: int
        Output channels.
    dropout: float, optional
        Dropout probability of the residual block. Defaults to 0.05.
    norm_groups: int, optional
        Preferred number of GroupNorm groups. Defaults to 8.

    Attributes
    ----------
    reduce_channels: nn.Conv2d
        The 1×1 convolution applied after upsampling.
    block: ResidualBlock
        The residual block applied after concatenation.

    Methods
    -------
    `forward(x, skip) -> torch.Tensor`
        Upsample, concatenate and apply the block.

    Examples
    --------
    >>> up = UpBlock(64, 32, 32)
    >>> x, skip = torch.rand(1, 64, 16, 16), torch.rand(1, 32, 32, 32)
    >>> tuple(up(x, skip).shape)
    (1, 32, 32, 32)

    """

    reduce_channels: nn.Conv2d
    block: ResidualBlock

    def __init__(
        self: UpBlock,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        dropout: float = 0.05,
        norm_groups: int = 8,
    ) -> None:
        """Create the layers.

        Parameters
        ----------
        in_channels: int
            Channels of the input from the deeper level.
        skip_channels: int
            Channels of the skip connection.
        out_channels: int
            Output channels.
        dropout: float, optional
            Dropout probability. Defaults to 0.05.
        norm_groups: int, optional
            Preferred number of GroupNorm groups. Defaults to 8.

        """

        super().__init__()
        self.reduce_channels = nn.Conv2d(
            in_channels, out_channels, kernel_size=1
        )
        self.block = ResidualBlock(
            out_channels + skip_channels, out_channels, dropout, norm_groups
        )

    def forward(
        self: UpBlock,
        x: torch.Tensor,
        skip: torch.Tensor,
    ) -> torch.Tensor:
        """Upsample, concatenate the skip connection and apply the block.

        Parameters
        ----------
        x: torch.Tensor
            Input from the deeper level, ``(B, in_channels, h, w)``.
        skip: torch.Tensor
            Skip connection, ``(B, skip_channels, H, W)``.

        Returns
        -------
        torch.Tensor
            Output of shape ``(B, out_channels, H, W)``.

        Examples
        --------
        >>> up = UpBlock(64, 32, 32)
        >>> x, skip = torch.rand(1, 64, 8, 8), torch.rand(1, 32, 16, 16)
        >>> tuple(up(x, skip).shape)
        (1, 32, 16, 16)

        """

        x = F.interpolate(
            x, size=skip.shape[-2:], mode="bilinear", align_corners=False
        )
        x = self.reduce_channels(x)
        return self.block(torch.cat([x, skip], dim=1))


class ResUNetTwoHeads(nn.Module):
    """Residual U-Net with two output heads (DNA and crossings).

    The encoder has one :class:`ResidualBlock` per level (``channels``)
    with max-pooling between levels, followed by a bottleneck with twice
    the deepest channel count. The decoder mirrors the encoder with
    :class:`UpBlock` s. Two small heads turn the final features into one
    DNA logit map and one crossing logit map, returned as channels 0 and
    1.

    Parameters
    ----------
    in_channels: int, optional
        Input channels. Defaults to 1.
    channels: list[int] | tuple[int, ...], optional
        Channels of the encoder levels. Defaults to
        ``(32, 64, 128, 256)``.
    dropout: float, optional
        Dropout probability of the residual blocks. Defaults to 0.05.
    norm_groups: int, optional
        Preferred number of GroupNorm groups. Defaults to 8.

    Attributes
    ----------
    pool: nn.MaxPool2d
        2×2 max-pooling between levels.
    encoders: nn.ModuleList
        One residual block per encoder level.
    bottleneck: ResidualBlock
        The deepest block.
    decoders: nn.ModuleList
        One :class:`UpBlock` per decoder level.
    dna_head: nn.Sequential
        Head producing the DNA logits.
    crossing_head: nn.Sequential
        Head producing the crossing logits.

    Methods
    -------
    `forward(x) -> torch.Tensor`
        DNA and crossing logits of a batch.

    Examples
    --------
    >>> unet = ResUNetTwoHeads()
    >>> round(count_parameters(unet) / 1e6, 1)
    7.6
    >>> tuple(unet(torch.rand(1, 1, 64, 64)).shape)
    (1, 2, 64, 64)

    """

    pool: nn.MaxPool2d
    encoders: nn.ModuleList
    bottleneck: ResidualBlock
    decoders: nn.ModuleList
    dna_head: nn.Sequential
    crossing_head: nn.Sequential

    def __init__(
        self: ResUNetTwoHeads,
        in_channels: int = 1,
        channels: list[int] | tuple[int, ...] = (32, 64, 128, 256),
        dropout: float = 0.05,
        norm_groups: int = 8,
    ) -> None:
        """Create the encoder, bottleneck, decoder and heads.

        Parameters
        ----------
        in_channels: int, optional
            Input channels. Defaults to 1.
        channels: list[int] | tuple[int, ...], optional
            Channels of the encoder levels. Defaults to
            ``(32, 64, 128, 256)``.
        dropout: float, optional
            Dropout probability. Defaults to 0.05.
        norm_groups: int, optional
            Preferred number of GroupNorm groups. Defaults to 8.

        """

        super().__init__()
        channels = [int(c) for c in channels]
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoders = nn.ModuleList()
        previous = int(in_channels)
        for width in channels:
            self.encoders.append(
                ResidualBlock(previous, width, dropout, norm_groups)
            )
            previous = width
        self.bottleneck = ResidualBlock(
            channels[-1], 2 * channels[-1], dropout, norm_groups
        )
        self.decoders = nn.ModuleList()
        previous = 2 * channels[-1]
        for width in reversed(channels):
            self.decoders.append(
                UpBlock(previous, width, width, dropout, norm_groups)
            )
            previous = width
        self.dna_head = self._make_head(channels[0], norm_groups)
        self.crossing_head = self._make_head(channels[0], norm_groups)

    @staticmethod
    def _make_head(width: int, norm_groups: int) -> nn.Sequential:
        """Create one output head.

        A 3×3 convolution, GroupNorm and ReLU, then a 1×1 convolution to
        one logit map.

        Parameters
        ----------
        width: int
            Channels of the final decoder features.
        norm_groups: int
            Preferred number of GroupNorm groups.

        Returns
        -------
        nn.Sequential
            The head.

        """

        return nn.Sequential(
            nn.Conv2d(width, width, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(valid_group_count(width, norm_groups), width),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, 1, kernel_size=1),
        )

    def forward(self: ResUNetTwoHeads, x: torch.Tensor) -> torch.Tensor:
        """DNA and crossing logits of a batch.

        Parameters
        ----------
        x: torch.Tensor
            Normalised height maps, ``(B, in_channels, H, W)``; ``H`` and
            ``W`` divisible by 2 to the power of the number of levels.

        Returns
        -------
        torch.Tensor
            Logits of shape ``(B, 2, H, W)``: DNA (channel 0) and
            crossings (channel 1).

        Examples
        --------
        >>> unet = ResUNetTwoHeads(channels=(8, 16))
        >>> tuple(unet(torch.rand(2, 1, 32, 32)).shape)
        (2, 2, 32, 32)

        """

        skips = []
        for level, encoder in enumerate(self.encoders):
            if level > 0:
                x = self.pool(x)
            x = encoder(x)
            skips.append(x)
        x = self.bottleneck(self.pool(x))
        for decoder, skip in zip(self.decoders, reversed(skips)):
            x = decoder(x, skip)
        return torch.cat([self.dna_head(x), self.crossing_head(x)], dim=1)


class _ConvBlock(nn.Module):
    """One block of the simple U-Net.

    An optional 2×2 max-pooling, a 3×3 convolution with an optional ReLU,
    and an optional 2×2 transposed-convolution upsampling. The layer names
    match Deeplay's ``UNet2d``, so its checkpoints load directly.

    Parameters
    ----------
    incoming: int
        Input channels.
    outgoing: int
        Output channels.
    pool: bool, optional
        Max-pool the input first. Defaults to `False`.
    upsample: bool, optional
        Upsample the output by 2. Defaults to `False`.
    activation: bool, optional
        Apply a ReLU after the convolution. Defaults to `True`.

    Attributes
    ----------
    pool: nn.MaxPool2d
        Max-pooling (only with ``pool=True``).
    layer: nn.Conv2d
        The convolution.
    activation: nn.Module
        ReLU or identity.
    upsample: nn.ConvTranspose2d
        Upsampling (only with ``upsample=True``).

    Methods
    -------
    `forward(x) -> torch.Tensor`
        Apply the block.

    Examples
    --------
    >>> block = _ConvBlock(1, 32, pool=True)
    >>> tuple(block(torch.rand(1, 1, 32, 32)).shape)
    (1, 32, 16, 16)

    """

    pool: nn.MaxPool2d
    layer: nn.Conv2d
    activation: nn.Module
    upsample: nn.ConvTranspose2d

    def __init__(
        self: _ConvBlock,
        incoming: int,
        outgoing: int,
        pool: bool = False,
        upsample: bool = False,
        activation: bool = True,
    ) -> None:
        """Create the layers.

        Parameters
        ----------
        incoming: int
            Input channels.
        outgoing: int
            Output channels.
        pool: bool, optional
            Max-pool the input first. Defaults to `False`.
        upsample: bool, optional
            Upsample the output by 2. Defaults to `False`.
        activation: bool, optional
            Apply a ReLU. Defaults to `True`.

        """

        super().__init__()
        if pool:
            self.pool = nn.MaxPool2d(2, 2)
        self.layer = nn.Conv2d(incoming, outgoing, 3, padding=1)
        self.activation = nn.ReLU() if activation else nn.Identity()
        if upsample:
            self.upsample = nn.ConvTranspose2d(
                outgoing, outgoing, 2, stride=2
            )

    def forward(self: _ConvBlock, x: torch.Tensor) -> torch.Tensor:
        """Apply the block.

        Parameters
        ----------
        x: torch.Tensor
            Input of shape ``(B, incoming, H, W)``.

        Returns
        -------
        torch.Tensor
            Output with ``outgoing`` channels.

        Examples
        --------
        >>> block = _ConvBlock(8, 4, upsample=True)
        >>> tuple(block(torch.rand(1, 8, 16, 16)).shape)
        (1, 4, 32, 32)

        """

        if hasattr(self, "pool"):
            x = self.pool(x)
        x = self.activation(self.layer(x))
        return self.upsample(x) if hasattr(self, "upsample") else x


class _Blocks(nn.Module):
    """A sequence of blocks with the layer names of Deeplay's ``UNet2d``.

    Parameters
    ----------
    blocks: list[nn.Module]
        The blocks, applied in order.

    Attributes
    ----------
    blocks: nn.ModuleList
        The blocks.

    Methods
    -------
    `forward(x) -> torch.Tensor`
        Apply the blocks in order.

    Examples
    --------
    >>> blocks = _Blocks([_ConvBlock(1, 8), _ConvBlock(8, 8, pool=True)])
    >>> tuple(blocks(torch.rand(1, 1, 16, 16)).shape)
    (1, 8, 8, 8)

    """

    blocks: nn.ModuleList

    def __init__(self: _Blocks, blocks: list[nn.Module]) -> None:
        """Store the blocks.

        Parameters
        ----------
        blocks: list[nn.Module]
            The blocks, applied in order.

        """

        super().__init__()
        self.blocks = nn.ModuleList(blocks)

    def forward(self: _Blocks, x: torch.Tensor) -> torch.Tensor:
        """Apply the blocks in order.

        Parameters
        ----------
        x: torch.Tensor
            Input of the first block.

        Returns
        -------
        torch.Tensor
            Output of the last block.

        Examples
        --------
        >>> blocks = _Blocks([_ConvBlock(1, 4), _ConvBlock(4, 2)])
        >>> tuple(blocks(torch.rand(1, 1, 8, 8)).shape)
        (1, 2, 8, 8)

        """

        for block in self.blocks:
            x = block(x)
        return x


class SimpleUNet(nn.Module):
    """Plain U-Net identical to Deeplay's ``UNet2d``.

    The same layers as ``deeplay.UNet2d(1, [32, 64, 128, 256], 2)``: one
    convolution and ReLU per encoder level, a pooled 256-channel
    bottleneck followed by a transposed convolution, and a decoder that
    concatenates the skip connection before each convolution (outputs
    with 128, 64, 32 and 2 channels). There is no normalisation and no
    residual connection. Input sides must be divisible by 16.

    Attributes
    ----------
    encoder: _Blocks
        The four encoder blocks.
    bottleneck: _Blocks
        The bottleneck block.
    decoder: _Blocks
        The four decoder blocks; the last returns the two logit maps.

    Methods
    -------
    `forward(x) -> torch.Tensor`
        DNA and crossing logits of a batch.

    Examples
    --------
    >>> unet = SimpleUNet()
    >>> round(count_parameters(unet) / 1e6, 1)
    2.1
    >>> tuple(unet(torch.rand(1, 1, 64, 64)).shape)
    (1, 2, 64, 64)

    """

    encoder: _Blocks
    bottleneck: _Blocks
    decoder: _Blocks

    def __init__(self: SimpleUNet) -> None:
        """Create the encoder, bottleneck and decoder.

        The layer names match Deeplay's ``UNet2d``, so its checkpoints load
        directly.

        """

        super().__init__()
        self.encoder = _Blocks(
            [
                _ConvBlock(1, 32),
                _ConvBlock(32, 64, pool=True),
                _ConvBlock(64, 128, pool=True),
                _ConvBlock(128, 256, pool=True),
            ]
        )
        self.encoder.postprocess = nn.Identity()
        self.bottleneck = _Blocks(
            [_ConvBlock(256, 256, pool=True, upsample=True)]
        )
        self.decoder = _Blocks(
            [
                _ConvBlock(512, 128, upsample=True),
                _ConvBlock(256, 64, upsample=True),
                _ConvBlock(128, 32, upsample=True),
                _ConvBlock(64, 2, activation=False),
            ]
        )
        self.decoder.preprocess = nn.Identity()

    def forward(self: SimpleUNet, x: torch.Tensor) -> torch.Tensor:
        """DNA and crossing logits of a batch.

        Parameters
        ----------
        x: torch.Tensor
            Normalised height maps, ``(B, 1, H, W)``.

        Returns
        -------
        torch.Tensor
            Logits of shape ``(B, 2, H, W)``: DNA (channel 0) and
            crossings (channel 1).

        Raises
        ------
        ValueError
            If ``H`` or ``W`` is not divisible by 16.

        Examples
        --------
        >>> unet = SimpleUNet()
        >>> tuple(unet(torch.rand(1, 1, 32, 48)).shape)
        (1, 2, 32, 48)

        """

        if x.shape[-1] % 16 or x.shape[-2] % 16:
            raise ValueError(
                "SimpleUNet requires dimensions divisible by 16."
            )
        skips = []
        for block in self.encoder.blocks:
            x = block(x)
            skips.append(x)
        x = self.decoder.preprocess(
            self.bottleneck(self.encoder.postprocess(x))
        )
        for skip, block in zip(reversed(skips), self.decoder.blocks):
            x = block(torch.cat([skip, x], dim=1))
        return x


class TorchUNetPredictor:
    """A segmentation checkpoint, packaged as TopoStats' U-Net.

    TopoStats creates the predictor from the `model_path` in its
    configuration. The network (simple U-Net or Res-U-Net) is built from
    the checkpoint's metadata and its weights are loaded.
    `native_probability()` preprocesses one grain crop exactly as during
    training and returns the DNA probability at the crop's own pixels.

    Parameters
    ----------
    model_path: str | Path
        Checkpoint of the segmentation tutorial (``checkpoints/*.pt``).
    input_size: int | None, optional
        Network input size in pixels. Defaults to `None`, which uses the
        size stored in the checkpoint (or ``TARGET_SIZE``).
    device: str | None, optional
        Device for the network. Defaults to `None`, which uses the GPU if
        one is available.

    Attributes
    ----------
    metadata: dict[str, Any]
        The checkpoint's metadata.
    model: nn.Module
        The network, in evaluation mode.
    input_shape: tuple[int | None, int, int, int]
        ``(None, size, size, 1)``, the Keras-style shape TopoStats reads.
    output_shape: tuple[int | None, int, int, int]
        Same as ``input_shape``.

    Methods
    -------
    `native_probability(image, ...) -> np.ndarray`
        DNA probability of one grain crop at its own pixels.

    Examples
    --------
    >>> predictor = TorchUNetPredictor(
    ...     "../segmentation/checkpoints/md_simple_unet.pt", device="cpu"
    ... )
    >>> predictor.input_shape
    (None, 512, 512, 1)
    >>> crop = np.zeros((90, 120), dtype=np.float32)
    >>> predictor.native_probability(crop).shape
    (90, 120)

    """

    metadata: dict[str, Any]
    model: nn.Module
    input_shape: tuple[int | None, int, int, int]
    output_shape: tuple[int | None, int, int, int]

    def __init__(
        self: TorchUNetPredictor,
        model_path: str | Path,
        input_size: int | None = None,
        device: str | None = None,
    ) -> None:
        """Build the network from a checkpoint and load its weights.

        Parameters
        ----------
        model_path: str | Path
            Checkpoint of the segmentation tutorial.
        input_size: int | None, optional
            Network input size in pixels. Defaults to `None` (from the
            checkpoint).
        device: str | None, optional
            Device for the network. Defaults to `None` (GPU if
            available).

        """

        payload = torch.load(
            model_path, map_location="cpu", weights_only=True
        )
        self.metadata = (
            payload.get("metadata", {}) if isinstance(payload, dict) else {}
        )
        architecture = str(self.metadata.get("architecture", ""))
        if architecture.startswith("SimpleUNet"):
            self.model = SimpleUNet()
        else:
            model_config = self.metadata.get(
                "model_config", DEFAULT_RES_UNET_CONFIG
            )
            self.model = ResUNetTwoHeads(**model_config)
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        load_checkpoint(self.model, model_path, device)
        size = int(input_size or self.metadata.get("input_size", TARGET_SIZE))
        self.input_shape = (None, size, size, 1)
        self.output_shape = (None, size, size, 1)

    def native_probability(
        self: TorchUNetPredictor,
        image: np.ndarray,
        lower_norm_bound: float = -1.0,
        upper_norm_bound: float = 5.0,
    ) -> np.ndarray:
        """DNA probability of one grain crop at its own pixels.

        The crop is normalised, resized and padded as during training
        (`prepare_height`), passed through the network, and the
        probability is restored to the crop's shape.

        Parameters
        ----------
        image: np.ndarray
            Grain crop (heights in nm).
        lower_norm_bound: float, optional
            Height mapped to 0 in nm. Defaults to -1.0.
        upper_norm_bound: float, optional
            Height mapped to 1 in nm. Defaults to 5.0.

        Returns
        -------
        np.ndarray
            DNA probability with the shape of ``image``.

        Examples
        --------
        >>> predictor = TorchUNetPredictor(
        ...     "../segmentation/checkpoints/md_simple_unet.pt", device="cpu"
        ... )
        >>> crop = np.zeros((90, 120), dtype=np.float32)
        >>> probability = predictor.native_probability(crop)
        >>> bool(probability.min() >= 0 and probability.max() <= 1)
        True

        """

        dna_prob, _ = predict_native(
            self.model,
            np.asarray(image, dtype=np.float32),
            (lower_norm_bound, upper_norm_bound),
            self.input_shape[1],
        )
        return dna_prob


def trace_images(
    images: dict[str, np.ndarray],
    nm_per_pixel: float,
    config: dict[str, Any],
    padding_px: int = 40,
    background_nm: float | dict[str, float] = 0.0,
    quiet: bool = True,
) -> dict[str, dict[str, Any]]:
    """Run TopoStats on height maps held in memory.

    Each height map is padded with ``padding_px`` pixels of background
    (TopoStats needs room around a grain for its crops) and processed
    with ``topostats.processing.process_scan``: filtering, grain
    detection (with the U-Net if the configuration names one), grain
    statistics, tracing, crossings and splines. No input file is read;
    TopoStats writes its own outputs under ``config["output_dir"]``.

    Parameters
    ----------
    images: dict[str, np.ndarray]
        Name to height map in nm.
    nm_per_pixel: float
        Pixel size in nm (the same for all images).
    config: dict[str, Any]
        Configuration from :func:`prepare_topostats_config`.
    padding_px: int, optional
        Background margin added on every side. Defaults to 40.
    background_nm: float | dict[str, float], optional
        Height of the margin, for all images or per name. Defaults to
        0.0.
    quiet: bool, optional
        Hide TopoStats' information messages. Defaults to `True`.

    Returns
    -------
    dict[str, dict[str, Any]]
        Per name: ``topostats`` (the processed object), ``grains`` and
        ``molecules`` (data frames), ``pixel_nm`` and ``padding_px``.
        An image that TopoStats fails on gets ``error`` instead.

    Raises
    ------
    RuntimeError
        If the configuration names a PyTorch checkpoint but
        :func:`install_topostats_unet_patch` has not been called.

    Examples
    --------
    >>> import numpy as np
    >>> import dna_segmentation_helpers as seg

    >>> config = seg.prepare_topostats_config(
    ...     seg.load_topostats_config(
    ...         "../segmentation/configs/topostats_relaxed.yaml"),
    ...     "in_memory.topostats", None, "topostats_output",
    ... )  # doctest: +SKIP
    >>> results = seg.trace_images(
    ...     {"ring": ring_heights}, 2.0, config
    ... )  # doctest: +SKIP
    >>> seg.traced_grains(results["ring"])  # doctest: +SKIP

    """

    prepare_colab_import_hooks()
    from topostats.classes import TopoStats
    from topostats.processing import process_scan

    model_path = config["grains"]["unet_config"].get("model_path")
    if (
        model_path
        and str(model_path).lower().endswith(PYTORCH_SUFFIXES)
        and not _PATCH_INSTALLED
    ):
        raise RuntimeError(
            "TopoStats cannot load a PyTorch checkpoint by itself. Run "
            "seg.install_topostats_unet_patch(seg.TorchUNetPredictor) "
            "first."
        )
    if quiet:
        quiet_topostats()
    results = {}
    for name, image in images.items():
        bg = (
            background_nm.get(name, 0.0)
            if isinstance(background_nm, dict)
            else background_nm
        )
        raw = np.pad(
            np.asarray(image, np.float32),
            padding_px,
            constant_values=np.float32(bg),
        )
        # TopoStats reads the configuration from the image object and
        # removes keys from it while it runs: every image gets a copy.
        cfg = deepcopy(config)
        topo = TopoStats(
            filename=name,
            image_name=name,
            img_path=Path(cfg["output_dir"]) / name,
            image=raw.copy(),
            image_original=raw.copy(),
            pixel_to_nm_scaling=float(nm_per_pixel),
            config=cfg,
        )
        try:
            _, grain_df, topo, _, _, _, molecule_df = process_scan(
                topo,
                base_dir=cfg["base_dir"],
                filter_config=cfg["filter"],
                grains_config=cfg["grains"],
                grainstats_config=cfg["grainstats"],
                disordered_tracing_config=cfg["disordered_tracing"],
                nodestats_config=cfg["nodestats"],
                ordered_tracing_config=cfg["ordered_tracing"],
                splining_config=cfg["splining"],
                curvature_config=cfg["curvature"],
                plotting_config=cfg["plotting"],
                output_dir=cfg["output_dir"],
            )
        except Exception as error:  # noqa: BLE001
            results[name] = dict(error=repr(error))
            continue
        results[name] = dict(
            topostats=topo,
            grains=grain_df,
            molecules=molecule_df,
            pixel_nm=float(nm_per_pixel),
            padding_px=int(padding_px),
        )
    return results


def traced_grains(result: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Contour length and mask of every traced grain of one image.

    A grain's contour length is the sum of its molecules' spline lengths
    (TopoStats' total contour length); its mask is the grain's final
    mask placed on the image grid without the padding added by
    :func:`trace_images`.

    Parameters
    ----------
    result: dict[str, Any]
        One entry of the output of :func:`trace_images`.

    Returns
    -------
    dict[int, dict[str, Any]]
        Grain number to ``contour_nm`` (float), ``molecules`` (number of
        traced molecules), ``complete`` (`False` if a molecule has no
        contour length, so ``contour_nm`` is too short) and ``mask``
        (bool array); empty if nothing was traced or TopoStats failed.

    Examples
    --------
    >>> import dna_segmentation_helpers as seg

    >>> seg.traced_grains(dict(error="no grains"))
    {}

    """

    topo = result.get("topostats")
    molecules = result.get("molecules")
    crops = getattr(topo, "grain_crops", None) or {}
    if topo is None or molecules is None or not len(molecules) or not crops:
        return {}
    if "contour_length" not in molecules:
        return {}
    lengths = molecules.groupby("grain_number").contour_length.agg(["sum"])
    pad = int(result.get("padding_px", 0))
    shape = np.asarray(topo.image).shape
    out = {}
    for number, row in lengths.iterrows():
        crop = crops.get(int(number))
        if crop is None or not (np.isfinite(row["sum"]) and row["sum"] > 0):
            continue
        r0, c0, r1, c1 = map(int, crop.bbox)
        full = np.zeros(shape, bool)
        full[r0:r1, c0:c1] = (
            np.asarray(crop.mask)[..., 1][: r1 - r0, : c1 - c0] > 0
        )
        if pad:
            full = full[pad:-pad, pad:-pad]
        traced = molecules[molecules.grain_number == number]
        out[int(number)] = dict(
            contour_nm=float(row["sum"]) * 1e9,
            molecules=int(len(traced)),
            complete=bool(np.isfinite(traced.contour_length).all()),
            mask=full,
        )
    return out


def load_spm_height(
    path: str | Path,
    config_yaml: str | Path,
    channel: str = "Height",
    gaussian_size: float | None = None,
) -> tuple[np.ndarray, float]:
    """Load an ``.spm`` scan and flatten it with TopoStats' filters.

    Only TopoStats' scan reader and filtering stage are used (row
    alignment, tilt removal, flattening and Gaussian smoothing as set in
    the YAML's ``filter`` section), so the lightweight SPM-only TopoStats
    profile is enough.

    Parameters
    ----------
    path: str | Path
        The ``.spm`` file.
    config_yaml: str | Path
        TopoStats YAML whose ``loading`` and ``filter`` sections are used.
    channel: str, optional
        Channel to read. Defaults to "Height".
    gaussian_size: float | None, optional
        Replaces the YAML's Gaussian smoothing size (pixels). Defaults to
        `None`.

    Returns
    -------
    tuple[np.ndarray, float]
        Filtered heights in nm and the pixel size in nm.

    Raises
    ------
    ImportError
        If TopoStats is not installed.
    ValueError
        If no height image can be read from the file.

    Examples
    --------
    >>> import dna_segmentation_helpers as seg

    >>> height, px = seg.load_spm_height(
    ...     "../common-assets/example-spm/"
    ...     "20240513_rel_PJIP37_unknot_4ng_eph_ni__.0_00090.spm",
    ...     "../segmentation/configs/topostats_relaxed.yaml",
    ... )  # doctest: +SKIP
    >>> height.shape, round(px, 3)  # doctest: +SKIP
    ((512, 512), 1.953)

    """

    prepare_colab_import_hooks()
    try:
        from topostats.filters import Filters
        from topostats.io import LoadScans
    except ImportError as error:
        raise ImportError(
            "Loading .spm files needs TopoStats; on Colab run the set-up "
            "cell with TopoStats switched on."
        ) from error
    config = load_topostats_config(config_yaml)
    config["loading"]["channel"] = channel
    scans = LoadScans([Path(path).resolve()], config=config)
    scans.get_data()
    if not scans.img_dict:
        raise ValueError(f"No height image could be read from {path}")
    scan = next(iter(scans.img_dict.values()))
    filtering = dict(config["filter"])
    filtering.pop("run", None)
    if gaussian_size is not None:
        filtering["gaussian_size"] = float(gaussian_size)
    Filters(scan, **filtering).filter_image()
    return np.asarray(scan.image, np.float32), float(scan.pixel_to_nm_scaling)


def install_topostats_spline_fix() -> bool:
    """Let TopoStats' splining accept a point exactly one interval away.

    TopoStats 2.4.2 (``tracing.splining.
    interpolate_between_two_points_distance``) asserts that two trace
    points are *more* than the sampling interval apart, although its
    callers allow them to be exactly that far apart. When rounding makes
    the distance equal to the interval, the molecule is not splined and
    gets no contour length. The article's analyses ran with a TopoStats
    that returns the second point in that case; this applies the same
    fix in memory for the current session. No installed file is
    changed, and installing it twice is harmless.

    Returns
    -------
    bool
        `True` if the fix was applied now, `False` if it already was.

    Raises
    ------
    ImportError
        If TopoStats is not installed.

    Examples
    --------
    >>> import dna_segmentation_helpers as seg

    >>> seg.install_topostats_spline_fix()  # doctest: +SKIP
    True

    """

    prepare_colab_import_hooks()
    from topostats.tracing import splining

    original = splining.interpolate_between_two_points_distance
    if getattr(original, "_asap_spline_fix", False):
        return False

    def interpolate(
        point1: np.ndarray, point2: np.ndarray, distance: float
    ) -> np.ndarray:
        gap = float(np.linalg.norm(np.asarray(point2) - np.asarray(point1)))
        if gap > 0 and np.isclose(gap, distance, rtol=1e-12, atol=1e-12):
            return np.asarray(point2).copy()
        return original(point1, point2, distance)

    interpolate._asap_spline_fix = True
    splining.interpolate_between_two_points_distance = interpolate
    return True
