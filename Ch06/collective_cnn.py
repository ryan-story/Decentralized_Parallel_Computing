"""Chapter 6, section 6.3.2: the halo exchange with MPI.

    mpi_halo_exchange(cart, tile, r=1)            listing 6.8. Pad one tile and fill
                                                  its halo from its neighbors in 2
                                                  phases: columns with the left and
                                                  right neighbors, then full-width
                                                  rows with the neighbors above and
                                                  below, so each corner arrives in 2
                                                  hops.
    collective_cnn(device_id, image_tile, params, _SRC, comm, grid=4, net=NET)
                                                  not a listing. The network's layer
                                                  loop around listing 6.8, one tile
                                                  per MPI rank: exchange, convolve
                                                  on the GPU, pool.

Run it with one process per tile:

    mpiexec -n 16 python collective_cnn.py

Every rank classifies the same validation image from its own tile. Rank 0 gathers
the 16 final tiles and compares the assembled feature map with listing 6.5's
`cnn_forward` on one GPU. The exchange moves host arrays, so each layer copies the
tile from the GPU before the exchange and back after it.
"""

from __future__ import annotations

import cupy as cp
import numpy as np

from cnn import NET, conv_layer, max_pool


def mpi_halo_exchange(cart, tile, r=1):
    C, T, _ = tile.shape
    inner, first, last = slice(r, T + r), slice(r, 2 * r), slice(T, T + r)
    lo, hi = slice(0, r), slice(T + r, T + 2 * r)                # the 2 halo bands
    p = np.zeros((C, T + 2 * r, T + 2 * r), dtype=np.float32)
    p[:, inner, inner] = tile
    up, down = cart.Shift(0, 1)
    left, right = cart.Shift(1, 1)
    for send, dest, src, recv in ((last, right, left, lo), (first, left, right, hi)):
        buf = np.zeros((C, T, r), dtype=np.float32)
        cart.Sendrecv(np.ascontiguousarray(p[:, inner, send]), dest=dest,
                      recvbuf=buf, source=src)
        p[:, inner, recv] = buf
    for send, dest, src, recv in ((last, down, up, lo), (first, up, down, hi)):
        buf = np.zeros((C, r, T + 2 * r), dtype=np.float32)
        cart.Sendrecv(np.ascontiguousarray(p[:, send, :]), dest=dest,
                      recvbuf=buf, source=src)
        p[:, recv, :] = buf
    return p


def collective_cnn(device_id, image_tile, params, _SRC, comm, grid=4, net=NET):
    cart = comm.Create_cart((grid, grid), periods=(False, False))
    t = cp.asarray(image_tile, dtype=cp.float32)
    for k, r in enumerate(net.radii):
        p = mpi_halo_exchange(cart, cp.asnumpy(t), r)
        t = conv_layer(device_id, p, params[f"w{k}"], params[f"b{k}"], _SRC)
        if k in net.pool_after:
            t = max_pool(t, net.pool)
    return cart, t


if __name__ == "__main__":
    from mpi4py import MPI

    from cnn import _SRC, cnn_forward
    from model import image, load_weights

    comm = MPI.COMM_WORLD
    grid = 4
    if comm.Get_size() != grid * grid:
        raise SystemExit(f"run with {grid * grid} ranks: mpiexec -n {grid * grid} "
                         f"python collective_cnn.py")
    cp.get_default_memory_pool().set_limit(size=1024 ** 3)
    params = load_weights()
    img = image(0)
    T = img.shape[1] // grid
    row, col = divmod(comm.Get_rank(), grid)      # Create_cart keeps this rank order
    cart, t = collective_cnn(0, img[:, row * T:(row + 1) * T, col * T:(col + 1) * T],
                             params, _SRC, comm, grid)
    parts = comm.gather((row * grid + col, cp.asnumpy(t)), root=0)
    if comm.Get_rank() == 0:
        parts = dict(parts)
        got = np.concatenate([np.concatenate([parts[i * grid + j] for j in range(grid)],
                                             axis=2) for i in range(grid)], axis=1)
        ref, _ = cnn_forward(0, img, params, _SRC)
        print(f"{comm.Get_size()} ranks, final feature map {' x '.join(map(str, got.shape))}, "
              f"bitwise equal to cnn_forward: {bool(np.array_equal(got, cp.asnumpy(ref)))}")
