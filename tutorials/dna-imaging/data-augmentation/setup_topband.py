"""Fetch the top-band tutorial's files and install its packages.

Used by the notebook's set-up cell on Colab or Kaggle. It downloads the
notebook's helper scripts, the shared helpers, the checkpoints, the
reference scenes and the shared assets into the same folder layout as
the repository (``<root>/tutorials/dna-imaging/...``), then installs the
packages. Nothing is cloned.

Examples:
    python setup_topband.py --root /content/ASAP --md --topostats
    python setup_topband.py --root /content/ASAP --no-md

``--source-dir`` copies the files from a local ASAP checkout instead of
downloading them.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

DNA = "tutorials/dna-imaging"
TUTORIAL = f"{DNA}/data-augmentation"
FILES = [
    f"{TUTORIAL}/topband_simulation_helpers.py",
    f"{TUTORIAL}/topband_learning_helpers.py",
    f"{TUTORIAL}/setup_topband.py",
    f"{TUTORIAL}/requirements.txt",
    f"{DNA}/common-helpers/dna_simulation_helpers.py",
    f"{DNA}/common-helpers/dna_segmentation_helpers.py",
    f"{DNA}/common-helpers/dna_diffusion_helpers.py",
    f"{DNA}/common-helpers/setup_topostats.py",
    f"{TUTORIAL}/checkpoints/diffusion/topband_ema.pt",
    f"{TUTORIAL}/checkpoints/diffusion/training_history.json",
    f"{TUTORIAL}/checkpoints/diffusion/provenance.json",
    f"{TUTORIAL}/assets/reference-scenes/manifest.csv",
    f"{DNA}/segmentation/checkpoints/md_res_unet.pt",
    f"{DNA}/segmentation/configs/topostats_relaxed.yaml",
    f"{DNA}/common-assets/noise/20240411_blank_water.0_00000.spm",
    f"{DNA}/common-assets/noise/psd_noise_model.npz",
    f"{DNA}/common-assets/example-frames/relaxed_scan55.npz",
    f"{DNA}/common-assets/example-frames/relaxed_scan55.json",
]
FILES += [
    f"{TUTORIAL}/assets/reference-scenes/scenes/{split}_{i:03d}.npz"
    for split, count in (("validation", 12), ("test", 4))
    for i in range(count)
]
CHECKSUMS = {
    f"{TUTORIAL}/checkpoints/diffusion/topband_ema.pt": (
        "a0283ac550e0038b7c9c95de524e9e75d5d52688de85808d8ccaa4e919a6c12b"
    ),
    f"{DNA}/segmentation/checkpoints/md_res_unet.pt": (
        "3f67ba3fa3a289c0fd2a2c3127d0eab935d186db2630b951b3f4a4582ef3cee9"
    ),
    f"{DNA}/common-assets/example-frames/relaxed_scan55.npz": (
        "6915a946be6006a0605c54bf8ff264e0f7222c39b7786e3df7358e5aec591501"
    ),
}


def _sha256(path: Path) -> str:
    """SHA-256 of a file.

    Parameters
    ----------
    path: Path
        The file.

    Returns
    -------
    str
        Hexadecimal digest.

    """

    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_bundle(
    root: str | Path,
    ref: str = "main",
    source_dir: str | Path | None = None,
    refresh: bool = True,
) -> Path:
    """Download (or copy) the tutorial's files into the repository layout.

    Code files are fetched again on every run (so a changed helper is
    picked up); data files are kept once present. Large files are
    checked against their SHA-256 checksums.

    Parameters
    ----------
    root: str | Path
        Folder that plays the repository root.
    ref: str, optional
        Branch or tag of the repository. Defaults to "main".
    source_dir: str | Path | None, optional
        Local ASAP checkout to copy from instead. Defaults to `None`.
    refresh: bool, optional
        Fetch code files again even if present. Defaults to `True`.

    Returns
    -------
    Path
        The tutorial folder.

    Raises
    ------
    ValueError
        If a downloaded or cached file has the wrong checksum.

    """

    root = Path(root).resolve()
    source = Path(source_dir).resolve() if source_dir is not None else None
    base = f"https://raw.githubusercontent.com/Prakhar-Dutta/ASAP/{ref}/"
    for relative in FILES:
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        is_code = destination.suffix in (".py", ".txt", ".yaml")
        fetch = not destination.exists() or (refresh and is_code)
        if source is not None and source / relative == destination:
            fetch = False
        if fetch:
            temporary = destination.with_name(destination.name + ".part")
            try:
                if source is not None:
                    shutil.copyfile(source / relative, temporary)
                else:
                    with urllib.request.urlopen(
                        base + relative, timeout=120
                    ) as response, temporary.open("wb") as stream:
                        shutil.copyfileobj(response, stream)
                if (
                    relative in CHECKSUMS
                    and _sha256(temporary) != CHECKSUMS[relative]
                ):
                    raise ValueError(f"Checksum mismatch for {relative}")
                temporary.replace(destination)
                print("Fetched", relative, flush=True)
            finally:
                temporary.unlink(missing_ok=True)
        if (
            relative in CHECKSUMS
            and _sha256(destination) != CHECKSUMS[relative]
        ):
            raise ValueError(
                f"{destination} differs from the tutorial's file; delete it "
                "and run the set-up again."
            )
    return root / TUTORIAL


def main() -> None:
    """Command-line entry point.

    Returns
    -------
    None
        Files are fetched and packages installed.

    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[3]
    )
    parser.add_argument("--ref", default="main")
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--no-refresh", action="store_true")
    parser.add_argument(
        "--topostats",
        action="store_true",
        help="Install the ASAP TopoStats profile (contour lengths).",
    )
    pathway = parser.add_mutually_exclusive_group()
    pathway.add_argument("--md", action="store_true")
    pathway.add_argument("--no-md", action="store_true")
    args = parser.parse_args()
    folder = prepare_bundle(
        args.root, args.ref, args.source_dir, refresh=not args.no_refresh
    )
    if not args.skip_install:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "-r",
                str(folder / "requirements.txt"),
            ],
            check=True,
        )
        if not args.no_md:
            package = (
                "openmm[cuda12]>=8.1"
                if sys.platform.startswith("linux")
                else "openmm>=8.1"
            )
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", package],
                check=True,
            )
        if args.topostats:
            subprocess.run(
                [
                    sys.executable,
                    str(folder.parent / "common-helpers/setup_topostats.py"),
                    "--cache-dir",
                    str(folder / ".topostats-build"),
                ],
                check=True,
            )
    print(f"Tutorial ready in {folder}", flush=True)


if __name__ == "__main__":
    main()
