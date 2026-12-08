"""Chapter 6, section 6.1.1: convolving one image with one filter on the GPU.

    conv2d_basic(device_id, image, filt, _SRC)    listing 6.2. Compile kernels.cu,
                                                  allocate the output and launch
                                                  listing 6.1 with 16 ✕ 16 blocks,
                                                  enough of them to cover the image.

The filter is square with an odd side, 2r + 1, and the output has the image's shape.
Values outside the image count as zeros.
"""

from __future__ import annotations

from pathlib import Path

import cupy as cp
import numpy as np

_SRC = Path(__file__).with_name("kernels.cu").read_text()


def conv2d_basic(device_id, image, filt, _SRC):
    with cp.cuda.Device(device_id):
        _MODULE = cp.RawModule(code=_SRC, options=("--std=c++14",))
        _conv = _MODULE.get_function("Conv2DBasicKernel")
        X = cp.asarray(image, dtype=cp.float32)
        F = cp.asarray(filt, dtype=cp.float32)
        Y = cp.empty_like(X)
        m, n = X.shape
        r = F.shape[0] // 2
        block = (16, 16)
        grid = ((n + 15) // 16, (m + 15) // 16)
        _conv(grid, block, (X, F, Y, np.int32(m), np.int32(n),
                            np.int32(r)))
        return Y


if __name__ == "__main__":
    # Figure 6.1: x = [1, 2, 3, 4, 5, 6] and f = [0.35, 0.50, 0.15], as a one-row
    # image and a 3 ✕ 3 filter whose only nonzero row is f.
    x = np.array([[1, 2, 3, 4, 5, 6]], dtype=np.float32)
    f = np.array([[0, 0, 0], [0.35, 0.50, 0.15], [0, 0, 0]], dtype=np.float32)
    y = cp.asnumpy(conv2d_basic(0, x, f, _SRC))[0]
    print("figure 6.1, y =", [f"{v:.2f}" for v in y])

    # Figure 6.2: a 3 ✕ 3 input holding 1 to 9 and a 3 ✕ 3 filter.
    X = np.arange(1, 10, dtype=np.float32).reshape(3, 3)
    F = np.array([[0.1, 0.2, 0.1], [0.2, 0.5, 0.2], [0.1, 0.2, 0.1]], dtype=np.float32)
    Y = cp.asnumpy(conv2d_basic(0, X, F, _SRC))
    print(f"figure 6.2, Y[1][1] = {Y[1, 1]:.2f}")

    # A 1,000 ✕ 700 image with a 5 ✕ 5 filter, against equation 6.2 in NumPy.
    rng = np.random.default_rng(0)
    image = rng.uniform(0, 1, (1000, 700)).astype(np.float32)
    filt = rng.normal(0, 1, (5, 5)).astype(np.float32)
    padded = np.pad(image.astype(np.float64), 2)
    ref = sum(filt[p, q] * padded[p:p + 1000, q:q + 700] for p in range(5) for q in range(5))
    got = cp.asnumpy(conv2d_basic(0, image, filt, _SRC))
    print(f"1,000 x 700 image, 5 x 5 filter, largest difference from a float64 "
          f"reference: {np.abs(got - ref).max():.1e}")
