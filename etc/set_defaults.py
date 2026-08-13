"""Default paths and plotting/solver settings for Python CIlib."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class CILibDefaults:
    root_path: Path
    data_path: Path
    output_path: Path
    image_format: str = "png"
    font_size: int = 14
    line_width: float = 2.0
    spgl1_verbosity: int = 0
    random_seed: int = 0


def set_defaults(root_path: str | Path | None = None, *, save: bool = True) -> CILibDefaults:
    """Create portable repository defaults and optionally store them as JSON."""

    root = (
        Path(root_path).resolve() if root_path is not None else Path(__file__).resolve().parents[1]
    )
    defaults = CILibDefaults(root, root / "data", root / "outputs")
    defaults.output_path.mkdir(parents=True, exist_ok=True)
    if save:
        serialised = {
            key: str(value) if isinstance(value, Path) else value
            for key, value in asdict(defaults).items()
        }
        (root / "cilib_defaults.json").write_text(
            json.dumps(serialised, indent=2) + "\n", encoding="utf-8"
        )
    return defaults


if __name__ == "__main__":
    print(set_defaults())
