"""Chapter 6, section 6.4.3: the coordinator for independent regions.

    run_regions(device_ids, spare_ids, image, params, _SRC, tasks, copies=2,
                expected=0.5, slack=1.5, net=NET)
                                                  listing 6.12. Run every task as one
                                                  or 2 copies on different workers.
                                                  The first copy to succeed supplies
                                                  the task's sums, a task whose
                                                  copies have all failed goes to a
                                                  spare, and with one copy a task
                                                  still running `slack` times its
                                                  `expected` time gets a backup on a
                                                  spare. Returns the logits.

Copy c of task i runs on device_ids[(i * copies + c) % len(device_ids)], so on a
machine with one GPU, `[0] * 16` gives 16 workers that take turns on it. A copy that
is already running cannot be stopped from Python: it runs to the end and its result
is ignored.
"""

from __future__ import annotations

import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from cnn import NET
from independent_regions import combine_head, region_sums


def run_regions(device_ids, spare_ids, image, params, _SRC, tasks, copies=2,
                expected=0.5, slack=1.5, net=NET):
    pool = ThreadPoolExecutor(max_workers=len(tasks) * copies + len(spare_ids))
    spares, start, sums, backed_up = list(spare_ids), time.monotonic(), {}, set()
    def launch(i, device_id):
        return pool.submit(region_sums, device_id, image, params, _SRC, tasks[i], net)
    live = {launch(i, device_ids[(i * copies + c) % len(device_ids)]): i
            for i in range(len(tasks)) for c in range(copies)}
    while len(sums) < len(tasks):
        done, _ = wait(live, timeout=0.01, return_when=FIRST_COMPLETED)
        for f in done:
            i = live.pop(f)
            if f.exception() is None:
                sums.setdefault(i, f.result())
            elif i not in sums and i not in live.values():
                if not spares:
                    raise RuntimeError(f"task {i} failed and no spare is left")
                live[launch(i, spares.pop())] = i
        if copies == 1 and time.monotonic() - start > slack * expected:
            for i in set(live.values()) - set(sums) - backed_up:
                if spares:
                    live[launch(i, spares.pop())] = i
                    backed_up.add(i)
        live = {f: i for f, i in live.items() if i not in sums}
    pool.shutdown(wait=False, cancel_futures=True)
    cells = sum(R.h * R.w for R in tasks)
    return combine_head([sums[i] for i in range(len(tasks))], cells, params)


if __name__ == "__main__":
    import cupy as cp
    import numpy as np

    from cnn import _SRC, cnn_forward
    from independent_regions import tasks_for
    from model import CLASS_NAMES, image, load_weights

    params = load_weights()
    img = image(0)
    _, ref = cnn_forward(0, img, params, _SRC)
    ref = cp.asnumpy(ref)
    tiles, pairs = tasks_for(32), tasks_for(32, pair=True)
    BROKEN = cp.cuda.runtime.getDeviceCount() + 7   # no such GPU: the worker fails

    runs = {
        "16 tiles, 1 copy, every worker present": (tiles, 1, [0] * 16),
        "16 tiles, 1 copy, worker 5 fails": (tiles, 1, [0] * 5 + [BROKEN] + [0] * 10),
        "8 pairs, 2 copies, worker 4 fails": (pairs, 2, [0] * 4 + [BROKEN] + [0] * 11),
        "16 tiles, 2 copies, worker 10 fails": (tiles, 2, [0] * 10 + [BROKEN] + [0] * 21),
    }
    for name, (tasks, copies, devices) in runs.items():
        t0 = time.monotonic()
        logits = run_regions(devices, [0] * 4, img, params, _SRC, tasks, copies=copies)
        print(f"{name:<40s} predicted {CLASS_NAMES[int(np.argmax(logits))]}, "
              f"largest logit difference from cnn_forward "
              f"{float(np.abs(logits - ref).max()):.1e}, {time.monotonic() - t0:.2f} s")
