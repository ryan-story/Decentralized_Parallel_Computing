"""Chapter 6, section 6.1.3: the network on one GPU.

    conv_layer(device_id, x_padded, w, b, _SRC, block=(16, 16))
                                                  listing 6.4. Compile listing 6.3
                                                  for the filters' radius and run
                                                  one layer over a padded input:
                                                  convolution, bias and ReLU.
    max_pool(y, s=2)                              listing 6.4. Keep the largest
                                                  value of every s ✕ s window.
    Net, NET                                      listing 6.5. The network's design:
                                                  channels, filter radii and where
                                                  the pools go.
    head(features, params)                        listing 6.5. Global average pooling
                                                  and the linear layer.
    cnn_forward(device_id, image, params, _SRC, net=NET)
                                                  listing 6.5. The whole network.
                                                  Returns the final feature map and
                                                  the 10 logits.

`params` holds the trained parameters as NumPy arrays; model.load_weights() reads
them from model/weights.npz.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cupy as cp
import numpy as np

_SRC = Path(__file__).with_name("kernels.cu").read_text()


def conv_layer(device_id, x_padded, w, b, _SRC, block=(16, 16)):
    with cp.cuda.Device(device_id):
        K, r = w.shape[0], w.shape[2] // 2
        name = f"ConvLayerKernel<{r}>"
        _MODULE = cp.RawModule(code=_SRC, options=("--std=c++14",),
                               name_expressions=(name,))
        _layer = _MODULE.get_function(name)
        x = cp.ascontiguousarray(cp.asarray(x_padded, dtype=cp.float32))
        C, m, n = x.shape[0], x.shape[1] - 2 * r, x.shape[2] - 2 * r
        y = cp.empty((K, m, n), dtype=cp.float32)
        grid = ((n + block[0] - 1) // block[0],
                (m + block[1] - 1) // block[1], K)
        _layer(grid, block + (1,), (x, cp.asarray(w), cp.asarray(b), y,
                                    np.int32(C), np.int32(m), np.int32(n)))
        return y


def max_pool(y, s=2):
    K, m, n = y.shape
    return y.reshape(K, m // s, s, n // s, s).max(axis=(2, 4))


@dataclass(frozen=True)
class Net:
    channels: tuple = (3, 32, 32, 64, 64, 128, 128)
    radii: tuple = (1, 1, 1, 1, 1, 1)
    pool_after: tuple = (1, 3)
    pool: int = 2


NET = Net()


def head(features, params):
    pooled = features.mean(axis=(1, 2))
    w, b = cp.asarray(params["head_w"]), cp.asarray(params["head_b"])
    return (w * pooled).sum(axis=1) + b


def cnn_forward(device_id, image, params, _SRC, net=NET):
    with cp.cuda.Device(device_id):
        x = cp.asarray(image, dtype=cp.float32)
        for k, r in enumerate(net.radii):
            x = cp.pad(x, ((0, 0), (r, r), (r, r)))
            x = conv_layer(device_id, x, params[f"w{k}"], params[f"b{k}"], _SRC)
            if k in net.pool_after:
                x = max_pool(x, net.pool)
        return x, head(x, params)


if __name__ == "__main__":
    from model import CLASS_NAMES, image, load_weights, validation_images

    _, labels = validation_images()
    params = load_weights()
    for i in range(0, len(labels), len(labels) // 8)[:8]:
        features, logits = cnn_forward(0, image(i), params, _SRC)
        print(f"image {i:4d}: predicted {CLASS_NAMES[int(cp.argmax(logits))]:<16s}"
              f" label {CLASS_NAMES[labels[i]]}")
    print("final feature map:", " x ".join(map(str, features.shape)))
