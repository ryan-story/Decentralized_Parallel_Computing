"""Chapter 6, section 6.3.2: the network split across 16 workers.

    pad_with_halos(tiles, i, grid, r=1)           listing 6.6. Tile i's padded input:
                                                  its own values, an r-cell halo
                                                  from each of its 8 neighbors, and
                                                  zeros at the image's edge.
    distributed_cnn(device_ids, image, params, _SRC, grid=4, net=NET)
                                                  listing 6.7. The distributed
                                                  coordinator. Before every
                                                  convolution it assembles every
                                                  tile's padded input, runs the 16
                                                  convolutions concurrently and waits
                                                  for all of them.

The image is cut into a 4 ✕ 4 grid of tiles, one worker each, numbered row by row.
Device IDs may repeat: `[0] * 16` gives 16 workers that share one GPU.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cupy as cp

from cnn import NET, conv_layer, head, max_pool


def pad_with_halos(tiles, i, grid, r=1):
    C, T, _ = tiles[i].shape
    row, col = divmod(i, grid)
    span = {-1: (slice(T - r, T), slice(0, r)), 0: (slice(0, T), slice(r, T + r)),
            1: (slice(0, r), slice(T + r, T + 2 * r))}
    p = cp.zeros((C, T + 2 * r, T + 2 * r), dtype=cp.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            y, x = row + dy, col + dx
            if 0 <= y < grid and 0 <= x < grid:
                (sy, ty), (sx, tx) = span[dy], span[dx]
                p[:, ty, tx] = tiles[y * grid + x][:, sy, sx]
    return p


def distributed_cnn(device_ids, image, params, _SRC, grid=4, net=NET):
    x = cp.asarray(image, dtype=cp.float32)
    T = x.shape[1] // grid
    tiles = [x[:, i * T:(i + 1) * T, j * T:(j + 1) * T]
             for i in range(grid) for j in range(grid)]
    with ThreadPoolExecutor(max_workers=len(tiles)) as pool:
        for k, r in enumerate(net.radii):
            padded = [pad_with_halos(tiles, i, grid, r) for i in range(len(tiles))]
            futures = [pool.submit(conv_layer, device_ids[i], padded[i],
                                   params[f"w{k}"], params[f"b{k}"], _SRC)
                       for i in range(len(tiles))]
            tiles = [f.result() for f in futures]
            if k in net.pool_after:
                tiles = [max_pool(t, net.pool) for t in tiles]
    rows = [cp.concatenate(tiles[i * grid:(i + 1) * grid], axis=2)
            for i in range(grid)]
    features = cp.concatenate(rows, axis=1)
    return features, head(features, params)


if __name__ == "__main__":
    from cnn import _SRC, cnn_forward
    from model import image, load_weights

    params = load_weights()
    same = 0
    for i in range(8):
        f1, l1 = cnn_forward(0, image(i), params, _SRC)
        f2, l2 = distributed_cnn([0] * 16, image(i), params, _SRC)
        same += bool(cp.array_equal(f1, f2) and cp.array_equal(l1, l2))
    print(f"16 workers, 8 validation images: feature map and logits bitwise equal "
          f"to cnn_forward on {same} of 8")
