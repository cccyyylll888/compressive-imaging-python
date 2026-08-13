"""Small CIlib Python sensing and reconstruction example."""

from __future__ import annotations

import numpy as np
from cilib import cil_op_fourier_2d, cil_sample_fourier_wavelet, cil_spf2_power_law


def main() -> None:
    """Run a small Fourier-wavelet reconstruction example."""
    n = 32
    image = np.zeros((n, n), dtype=float)
    image[8:24, 11:21] = 1
    indices, name = cil_spf2_power_law(n, n * n // 3, alpha=1.0, rng=7)
    measurements = cil_op_fourier_2d(image.reshape(-1, order="F"), 1, n, indices)
    print(
        f"pattern={name}, samples={len(indices)}, measurement_norm={np.linalg.norm(measurements):.3f}"
    )

    try:
        reconstruction, _ = cil_sample_fourier_wavelet(
            image, 0.0, indices, vm=2, nres=3, iterations=100, regularization=1e-3
        )
    except ImportError as error:
        print(error)
        print('Install the wavelet extra with: python -m pip install -e ".[wavelets]"')
        return
    relative_error = np.linalg.norm(reconstruction.real - image) / np.linalg.norm(image)
    print(f"relative reconstruction error={relative_error:.3f}")


if __name__ == "__main__":
    main()
