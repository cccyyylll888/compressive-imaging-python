"""Generate TikZ code for Paley- or sequency-ordered Walsh functions."""

from pathlib import Path

import numpy as np


def _validate_order(n: int) -> int:
    """Return ``log2(n)`` and reject non-dyadic matrix sizes."""
    if n < 1 or n & (n - 1):
        raise ValueError("n must be a positive power of two")
    return n.bit_length() - 1


def _hadamard(n: int) -> np.ndarray:
    """Construct the natural-order Sylvester Hadamard matrix."""
    _validate_order(n)
    matrix = np.ones((1, 1), dtype=float)
    while matrix.shape[0] < n:
        matrix = np.block([[matrix, matrix], [matrix, -matrix]])
    return matrix


def _bit_reverse(values: np.ndarray, bits: int) -> np.ndarray:
    """Reverse the lowest ``bits`` binary digits of each integer."""
    result = np.zeros_like(values)
    for bit in range(bits):
        result |= ((values >> bit) & 1) << (bits - bit - 1)
    return result


def palmat(n: int) -> np.ndarray:
    """Return the ``n x n`` Walsh matrix in Paley (dyadic) order."""
    indices = np.arange(n, dtype=int)
    gray_code = indices ^ (indices >> 1)
    return _hadamard(n)[gray_code]


def seqmat(n: int) -> np.ndarray:
    """Return the ``n x n`` Walsh matrix in sequency order."""
    bits = _validate_order(n)
    indices = np.arange(n, dtype=int)
    gray_code = indices ^ (indices >> 1)
    return _hadamard(n)[_bit_reverse(gray_code, bits)]


def sign_changes(x: np.ndarray) -> int:
    """Count adjacent sign changes in a vector whose entries are +/-1."""
    values = np.asarray(x)
    if values.ndim != 1 or not np.all(np.isin(values, (-1, 1))):
        raise ValueError("x must be a one-dimensional +/-1 vector")
    return int(np.count_nonzero(values[:-1] != values[1:]))


def signChanges(x: np.ndarray) -> int:
    """Compatibility alias for the original MATLAB-style function name."""
    return sign_changes(x)


def _paley_index(x: np.ndarray) -> int:
    """Find the Paley-order index of a Walsh vector."""
    matches = np.all(palmat(len(x)) == x, axis=1)
    return int(np.flatnonzero(matches)[0])


def create_tikz_string(
    x: np.ndarray,
    had_height: float,
    total_width: float,
    y: float,
    number: int,
    paley: bool,
) -> str:
    """Convert one Walsh vector to a TikZ step plot with basis labels."""
    values = np.asarray(x)
    segment_width = total_width / len(values)

    def level(value: float) -> float:
        """Map a Walsh value to its vertical TikZ coordinate."""
        return y - 0.5 * (1 - value) * had_height

    points = [f"({0:g}, {level(values[0]):g})"]
    for i, value in enumerate(values, start=1):
        xpos = i * segment_width
        points.append(f"({xpos:g}, {level(value):g})")
        if i < len(values) and values[i] != value:
            points.append(f"({xpos:g}, {level(values[i]):g})")

    line = r"\draw[very thick] " + " -- ".join(points) + ";"
    if paley:
        left_label = rf"v_{{{number}}}^{{P}}"
        right_label = rf"v_{{{sign_changes(values)}}}^{{S}}"
    else:
        left_label = rf"v_{{{number}}}^{{S}}"
        right_label = rf"v_{{{_paley_index(values)}}}^{{P}}"

    labels = (
        rf"\draw (-0.4, {y:g}) node {{$ {left_label} $}};"
        "\n"
        rf"\draw ({total_width:g}, {y:g}) node[right] {{$ {right_label} $}};"
    )
    return f"{line}\n{labels}\n"


def createTikzString(
    x: np.ndarray,
    had_height: float,
    width: float,
    y: float,
    numb: int,
    paley: bool,
) -> str:
    """Compatibility wrapper for the original script entry point."""
    return create_tikz_string(x, had_height, width, y, numb, paley)


def createTikzStringV2(
    x: np.ndarray,
    had_height: float,
    total_width: float,
    y: float,
    numb: int,
    paley: bool,
) -> str:
    """Compatibility wrapper for the corrected V2 entry point."""
    return create_tikz_string(x, had_height, total_width, y, numb, paley)


def main() -> None:
    """Write the 16 Paley-ordered Walsh functions to ``paley.tex``."""
    # MATLAB notation from the book: N = 2^nu.
    nu = 4
    n = 2**nu
    height = 12.0
    width = 14.0
    vertical_space_percent = 60.0

    had_height = height * (100 - vertical_space_percent) / (100 * n)
    vertical_space = height * vertical_space_percent / (100 * (n - 1))
    matrix = palmat(n)

    output = Path(__file__).with_name("figure_tex_files") / "paley.tex"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as outfile:
        y = height
        for row, values in enumerate(matrix):
            outfile.write(create_tikz_string(values, had_height, width, y, row, paley=True))
            y -= had_height + vertical_space


if __name__ == "__main__":
    main()
