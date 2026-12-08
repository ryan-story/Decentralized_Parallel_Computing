"""Chapter 6, section 6.4.2: tasks, channel sums from a region, and the head from the
sums.

    tasks_for(final_side, grid=4, pair=False)     listing 6.11. Cut the final map into
                                                  the 16 tiles of a 4 ✕ 4 grid, row by
                                                  row, or with pair=True into 8 tasks
                                                  of 2 adjacent tiles.
    region_sums(device_id, image, params, _SRC, final, net=NET)
                                                  listing 6.11. Cut the region's patch
                                                  from the image, compute the region
                                                  and return its 128 channel sums.
    combine_head(sums, n_cells, params)           listing 6.11. Add the sums in task
                                                  order, divide by the number of
                                                  final cells and apply the linear
                                                  layer, on the host.

Each final cell must belong to exactly one task's result, so every cell is counted
once. Adding the sums region by region changes the order of the additions in the
average, so the logits can differ from `cnn_forward`'s in their last bits.
"""

from __future__ import annotations

import cupy as cp
import numpy as np

from cnn import NET
from regions import Rect, region_forward, region_plan


def tasks_for(final_side, grid=4, pair=False):
    t = final_side // grid
    w = 2 * t if pair else t
    return [Rect(i * t, (i + 1) * t, j, j + w)
            for i in range(grid) for j in range(0, final_side, w)]


def region_sums(device_id, image, params, _SRC, final, net=NET):
    side = image.shape[1]
    _, inp = region_plan(final, side, net)
    patch = image[:, inp[0].r0:inp[0].r1, inp[0].c0:inp[0].c1]
    y = region_forward(device_id, patch, params, _SRC, final, side, net)
    return cp.asnumpy(y.sum(axis=(1, 2)))


def combine_head(sums, n_cells, params):
    total = sums[0].copy()
    for s in sums[1:]:
        total += s
    pooled = total / np.float32(n_cells)
    return (params["head_w"] * pooled).sum(axis=1) + params["head_b"]


if __name__ == "__main__":
    from cnn import _SRC, cnn_forward
    from model import CLASS_NAMES, image, load_weights

    params = load_weights()
    for pair in (False, True):
        tasks = tasks_for(32, pair=pair)
        worst, agree = 0.0, 0
        for i in range(8):
            img = image(i)
            _, ref = cnn_forward(0, img, params, _SRC)
            ref = cp.asnumpy(ref)
            sums = [region_sums(0, img, params, _SRC, R) for R in tasks]
            logits = combine_head(sums, sum(R.h * R.w for R in tasks), params)
            worst = max(worst, float(np.abs(logits - ref).max()))
            agree += int(np.argmax(logits) == np.argmax(ref))
        print(f"{len(tasks)} tasks{' of paired tiles' if pair else ''}, 8 validation images: "
              f"largest logit difference from cnn_forward {worst:.1e}, same class on {agree} of 8")
