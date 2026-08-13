"""Install the Python rewrite and initialise its portable defaults."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def install(*, editable: bool = True, test: bool = False) -> None:
    root = Path(__file__).resolve().parent
    command = [sys.executable, "-m", "pip", "install"]
    if editable:
        command.append("-e")
    command.append(str(root) + ("[test]" if test else ""))
    subprocess.run(command, check=True)
    sys.path.insert(0, str(root / "etc"))
    from set_defaults import set_defaults

    set_defaults(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wheel", action="store_true", help="perform a regular rather than editable install"
    )
    parser.add_argument("--test", action="store_true", help="also install test dependencies")
    arguments = parser.parse_args()
    install(editable=not arguments.wheel, test=arguments.test)
