"""Chapter 6, sections 6.4.1 and 6.4.2: the input a region depends on, and computing
the region from it alone.

    Rect                                          listing 6.9. A rectangle of cells,
                                                  rows r0 to r1 and columns c0 to c1,
                                                  end excluded. grow() widens it by a
                                                  radius, clipped to the layer, and
                                                  scale() maps it to the cells a pool
                                                  reads.
    region_plan(final, side, net=NET)             listing 6.9. Trace a rectangle of the
                                                  final feature map back through the
                                                  network. out[k] is the rectangle
                                                  convolution k must produce, inp[k]
                                                  the input it reads, inp[0] the
                                                  patch the worker must receive.
    region_forward(device_id, patch, params, _SRC, final, side, net=NET)
                                                  listing 6.10. Run every layer on
                                                  the patch alone and return the
                                                  region's final cells.

Coordinates are in cells of each layer, and `side` is the input image's side. Zero
padding is applied only where a rectangle meets the image's edge, so every cell the
region computes equals the same cell of `cnn_forward` on the whole image, bit for
bit.
"""

from __future__ import annotations

from dataclasses import dataclass

import cupy as cp

from cnn import NET, conv_layer, max_pool


@dataclass(frozen=True)
class Rect:
    r0: int
    r1: int
    c0: int
    c1: int
    h = property(lambda self: self.r1 - self.r0)
    w = property(lambda self: self.c1 - self.c0)

    def grow(self, r, side):
        return Rect(max(self.r0 - r, 0), min(self.r1 + r, side),
                    max(self.c0 - r, 0), min(self.c1 + r, side))

    def scale(self, s):
        return Rect(self.r0 * s, self.r1 * s, self.c0 * s, self.c1 * s)


def region_plan(final, side, net=NET):
    sides = []
    for k in range(len(net.radii)):
        sides.append(side)
        side //= net.pool if k in net.pool_after else 1
    out, inp, R = [None] * len(sides), [None] * len(sides), final
    for k in reversed(range(len(sides))):
        if k in net.pool_after:
            R = R.scale(net.pool)
        out[k], inp[k] = R, R.grow(net.radii[k], sides[k])
        R = inp[k]
    return out, inp


def region_forward(device_id, patch, params, _SRC, final, side, net=NET):
    out, inp = region_plan(final, side, net)
    with cp.cuda.Device(device_id):
        x = cp.asarray(patch, dtype=cp.float32)
        for k, r in enumerate(net.radii):
            o, i = out[k], inp[k]
            p = cp.zeros((x.shape[0], o.h + 2 * r, o.w + 2 * r), dtype=cp.float32)
            dy, dx = i.r0 - (o.r0 - r), i.c0 - (o.c0 - r)
            p[:, dy:dy + i.h, dx:dx + i.w] = x
            x = conv_layer(device_id, p, params[f"w{k}"], params[f"b{k}"], _SRC)
            if k in net.pool_after:
                x = max_pool(x, net.pool)
        return x


if __name__ == "__main__":
    from cnn import _SRC, cnn_forward
    from model import image, load_weights

    # An interior 8 ✕ 8 tile of the 32 ✕ 32 final map of a 128 ✕ 128 image.
    out, inp = region_plan(Rect(8, 16, 8, 16), 128)
    print("interior tile Rect(8, 16, 8, 16): input patch "
          f"{inp[0].h} x {inp[0].w}, rows {inp[0].r0} to {inp[0].r1}")
    print("  rectangles the 6 convolutions produce:",
          ", ".join(f"{o.h} x {o.w}" for o in out))

    # Figure 6.10: 2 final cells of 3 convolutions with a pool after the second.
    small = type(NET)(channels=(1, 1, 1, 1), radii=(1, 1, 1), pool_after=(1,))
    out, inp = region_plan(Rect(0, 1, 2, 4), 16, small)
    print(f"figure 6.10, 2 final cells: a patch {inp[0].w} cells wide, and the 3 "
          f"convolutions produce {', '.join(str(o.w) for o in out)} cells")

    # Every tile and every pair of tiles from its patch alone, against the whole image.
    params = load_weights()
    img = image(0)
    features, _ = cnn_forward(0, img, params, _SRC)
    rects = ([Rect(i * 8, i * 8 + 8, j * 8, j * 8 + 8) for i in range(4) for j in range(4)]
             + [Rect(i * 8, i * 8 + 8, j * 16, j * 16 + 16) for i in range(4) for j in range(2)])
    same = 0
    for R in rects:
        _, inp = region_plan(R, 128)
        patch = img[:, inp[0].r0:inp[0].r1, inp[0].c0:inp[0].c1]
        y = region_forward(0, patch, params, _SRC, R, 128)
        same += bool(cp.array_equal(y, features[:, R.r0:R.r1, R.c0:R.c1]))
    print(f"16 tiles and 8 pairs of one validation image: {same} of {len(rects)} "
          f"bitwise equal to cnn_forward")
