"""Chapter 6, sections 6.2 to 6.5: the experiment harness behind the chapter's results.

Plumbing for the notebook rather than a listing. One function per result the chapter
reports, in chapter order:

    geometry()            halo sizes and halo sends (6.3), the receptive field, patch
                          sides and patch areas (6.4.1), and the multiply-adds of
                          an interior tile and of the 16 tiles (6.5)
    working_example()     table 6.3 and figure 6.6, with the completion and
                          confidence-interval checks quoted after table 6.3
    exactness(limit)      logits from 16 tiles' channel sums against cnn_forward
                          over the 3,925 validation images, and accuracy (6.4.2)
    redundancy()          table 6.4, the per-layer cost fits, and the cost model's
                          error against the measured whole network (6.5)
    communication()       exchanging before every convolution against exchanging
                          once, at 128 ✕ 128, on a wide-area and an NVLink-class
                          link; the 5 ms and 200 ms round trips at 4,096 ✕ 4,096
    receptive_field_results()
                          table 6.5 and the 2 deeper networks: exactness, extra
                          multiply-adds, the 200 ms round trip, and the cost fits'
                          error
    uplink()              one shared 1 Gb/s uplink at 4,096 ✕ 4,096
    failures()            table 6.6, the other single-worker faults, completion at
                          p = 0.10, and the GPU work of 2 copies
    budgets()             memory of the whole network and of tasks, and the time and
                          multiply-adds of a pair task against 2 tile tasks
    containment()         one changed input pixel against its predicted reach

Real: every convolution, pool and head runs through the chapter's listings on the
GPU in float32 (exactness, the deeper networks' exactness, pair timing, containment).

Modeled (simulated_decentralized): time, in serving_sim.py. Worker compute is the
per-layer cost fits measured on the book's RTX 5070 (model/cost_fits.json), times a
seeded speed per worker; delivery is latency with seeded jitter plus bytes over
bandwidth; failures are seeded. 4,000 requests per condition, the same draws for
every arm. Nothing crosses a network.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cupy as cp
import numpy as np

import serving_sim as S
from cnn import NET, Net, _SRC, cnn_forward, conv_layer, max_pool
from independent_regions import combine_head, region_sums, tasks_for
from model import image, load_weights, validation_images
from regions import Rect, region_forward, region_plan

HERE = Path(__file__).resolve().parent
FITS = json.loads((HERE / "model" / "cost_fits.json").read_text())
DEV = 0
cp.get_default_memory_pool().set_limit(size=10 * 1024 ** 3)   # past ~11 GB Windows pages

N_REQ = 4000
SEED = 2026                      # the working example's requests
SCHEDULE_SEED = 2027             # the exchange schedules' requests
SIDES = (128, 256, 512, 1024, 2048, 4096)
DEEP_SIDES = (256, 512, 1024, 2048, 4096)
LINKS = {"wide area": (50e-3, 125e6), "NVLink class": (0.05e-3, 200e9)}   # rtt s, bytes/s
FAULTS = {
    "none": S.Fault("none"),
    "one worker failed": S.Fault("fail"),
    "a worker 10 times slower": S.Fault("slow"),
    "a 1 s stall": S.Fault("stall"),
    "a failure halfway through a task": S.Fault("halfway"),
    "each worker fails, p = 0.10": S.Fault("independent", p=0.10),
}
WHOLE, HALO, REGIONS = "whole image", "halo exchange", "independent regions"
REGIONS_2, PAIRS_2 = "regions, 2 copies", "pairs, 2 copies"


# ------------------------------------------------------------------ the 3 networks

def stage_net(stages, widths=(64, 128, 256, 512, 512)):
    """3 ✕ 3 convolutions with VGG-16's channel widths, a 2 ✕ 2 pool after every stage."""
    channels, pool_after, k = [3], [], -1
    for n, width in zip(stages, widths):
        channels += [width] * n
        k += n
        pool_after.append(k)
    return Net(channels=tuple(channels), radii=(1,) * len(channels[1:]),
               pool_after=tuple(pool_after), pool=2)


NETS = {"6 convolutions": NET,
        "13 convolutions": stage_net((2, 2, 3, 3, 3)),     # VGG-16's layout
        "21 convolutions": stage_net((2, 2, 3, 6, 8))}
DESIGNS = {"6 convolutions": S.Design(NET, FITS["chapter"]["layer_fits"]),
           "13 convolutions": S.Design(NETS["13 convolutions"], FITS["D212"]["layer_fits"]),
           "21 convolutions": S.Design(NETS["21 convolutions"], FITS["D420"]["layer_fits"])}
FIT_KEY = {"13 convolutions": "D212", "21 convolutions": "D420"}


def receptive_field(net):
    """R and J of one final cell, from R_k = R_{k-1} + (w_k - 1) J_{k-1}, J_k = J_{k-1} s_k."""
    R, J = 1, 1
    for k, r in enumerate(net.radii):
        R += 2 * r * J
        if k in net.pool_after:
            R += (net.pool - 1) * J
            J *= net.pool
    return R, J


def random_params(net, seed=11, classes=10):
    """He-initialized random weights: a direct convolution does the same arithmetic
    whatever its weights hold, so the deeper networks measure time and exactness."""
    rng = np.random.default_rng(seed)
    p = {}
    for k, r in enumerate(net.radii):
        C, K, fw = net.channels[k], net.channels[k + 1], 2 * r + 1
        p[f"w{k}"] = (rng.standard_normal((K, C, fw, fw)) * np.sqrt(2.0 / (C * fw * fw))).astype(np.float32)
        p[f"b{k}"] = np.zeros(K, np.float32)
    C = net.channels[-1]
    p["head_w"] = (rng.standard_normal((classes, C)) * np.sqrt(1.0 / C)).astype(np.float32)
    p["head_b"] = np.zeros(classes, np.float32)
    return p


# ------------------------------------------------------------------ simulation

def _pct(T, q):
    with np.errstate(invalid="ignore"):
        v = np.percentile(T, q)
    return float(v) if np.isfinite(v) else math.inf


def _ci(T, q, n=300):
    rng = np.random.default_rng(0)
    vals = [np.percentile(rng.choice(T, len(T)), q) for _ in range(n)]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


_RUNS = {}


def simulate(arm, side, fault="none", rtt=0.05, uplink="parallel", design="6 convolutions"):
    """4,000 seeded requests of one arm in one condition. Times in seconds."""
    key = (arm, side, fault, rtt, uplink, design)
    if key not in _RUNS:
        d, st, f = DESIGNS[design], S.Setup(side=side, rtt=rtt, uplink=uplink), FAULTS[fault]
        ex = S.expected(d, arm, st)
        rows = [S.run_request(d, arm, st, f, SEED, r, ex) for r in range(N_REQ)]
        T = np.array([r["T"] for r in rows])
        _RUNS[key] = {"T": T, "complete": float(np.isfinite(T).mean()), "p50": _pct(T, 50),
                      "p99": _pct(T, 99), "work": float(np.mean([r["work"] for r in rows])),
                      "bytes": float(np.mean([r["bytes"] for r in rows]))}
    return _RUNS[key]


def _ms(x):
    return None if not math.isfinite(x) else x * 1e3


# ------------------------------------------------------------------ 6.3 and 6.4.1

def geometry():
    net, d = NET, DESIGNS["6 convolutions"]
    R, J = receptive_field(net)
    tile = Rect(8, 16, 8, 16)
    _, inp = region_plan(tile, 128)
    sends = bytes_ = 0
    for k, (s, r) in enumerate(zip(S.sides(128), net.radii)):
        T = s // S.GRID
        for t in range(S.GRID * S.GRID):
            i, j = divmod(t, S.GRID)
            for dy, dx in S.NEIGH:
                if 0 <= i + dy < S.GRID and 0 <= j + dx < S.GRID:
                    sends += 1
                    bytes_ += 4 * net.channels[k] * (r * r if dy and dx else r * T)
    whole = S.region_macs(S.whole_rect(d, 128), 128)
    return {
        "halo_cells": {T: 4 * 1 * (T + 1) for T in (32, 8)},       # equation 6.4, r = 1
        "halo_sends_128": sends, "halo_bytes_128": bytes_,
        "R": R, "J": J, "patch_side_interior_8": R + 7 * J, "patch_from_plan": f"{inp[0].h} ✕ {inp[0].w}",
        "margin": (R - J) // 2,
        "patch_area": {"8 ✕ 8 tiles, 128 px": (1 + (R - J) / (J * 8)) ** 2,
                       "256 ✕ 256 tiles, 4,096 px": (1 + (R - J) / (J * 256)) ** 2},
        "interior_tile_macs": S.region_macs(tile, 128), "whole_macs_128": whole,
        "tiles_macs_ratio_128": sum(S.region_macs(S.tile_rect(d, t, 128), 128) for t in range(16)) / whole,
    }


# ------------------------------------------------------------------ 6.2.3

def working_example():
    rows = {arm: [simulate(arm, s) for s in SIDES] for arm in (WHOLE, HALO, REGIONS)}
    ci = 0.0
    for arm in rows:
        r = rows[arm][-1]
        lo, hi = _ci(r["T"], 99)
        ci = max(ci, (r["p99"] - lo) / r["p99"], (hi - r["p99"]) / r["p99"])
    return {
        "sides": SIDES,
        "p99_ms": {arm: [_ms(r["p99"]) for r in rs] for arm, rs in rows.items()},
        "gpu_work_4096_ms": {arm: rs[-1]["work"] * 1e3 for arm, rs in rows.items()},
        "workers": {arm: S.WORKERS[arm] for arm in rows},
        "all_complete": all(r["complete"] == 1.0 for rs in rows.values() for r in rs),
        "widest_ci_4096": ci,
        "whole_gpu_work_128_ms": rows[WHOLE][0]["work"] * 1e3,
    }


# ------------------------------------------------------------------ 6.4.2

def exactness(limit=None, checked=200):
    """Logits from listing 6.11 (16 tiles' channel sums and combine_head) against
    cnn_forward on every validation image. On the first `checked` images it also
    checks that a repeated run reproduces its own logits bitwise and that every
    tile's cells from region_forward equal cnn_forward's."""
    params = load_weights()
    _, labels = validation_images()
    n = len(labels) if limit is None else limit
    tasks = tasks_for(32)
    cells = sum(R.h * R.w for R in tasks)
    worst, same, right_whole, right_split, bitwise, repeat, tiles_equal = 0.0, 0, 0, 0, 0, 0, 0
    for i in range(n):
        img = image(i)
        features, ref = cnn_forward(DEV, img, params, _SRC)
        ref = cp.asnumpy(ref)
        logits = combine_head([region_sums(DEV, img, params, _SRC, R) for R in tasks], cells, params)
        worst = max(worst, float(np.abs(logits - ref).max()))
        bitwise += bool(np.array_equal(logits, ref))
        same += int(np.argmax(logits) == np.argmax(ref))
        right_whole += int(np.argmax(ref) == labels[i])
        right_split += int(np.argmax(logits) == labels[i])
        if i < checked:
            again = combine_head([region_sums(DEV, img, params, _SRC, R) for R in tasks], cells, params)
            repeat += bool(np.array_equal(again, logits))
            for R in tasks:
                _, inp = region_plan(R, 128)
                y = region_forward(DEV, img[:, inp[0].r0:inp[0].r1, inp[0].c0:inp[0].c1],
                                   params, _SRC, R, 128)
                tiles_equal += bool(cp.array_equal(y, features[:, R.r0:R.r1, R.c0:R.c1]))
    m = min(n, checked)
    return {"images": n, "max_logit_diff": worst, "logits_bitwise_equal": bitwise,
            "same_class": same, "accuracy_whole": right_whole / n, "accuracy_tiles": right_split / n,
            "repeat_checked": m, "repeat_bitwise": repeat,
            "tiles_checked": m * len(tasks), "tiles_bitwise": tiles_equal}


# ------------------------------------------------------------------ 6.5

def _time_gpu(fn, launches=30, warmup=5):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(launches):
        s, e = cp.cuda.Event(), cp.cuda.Event()
        s.record()
        fn()
        e.record()
        e.synchronize()
        ts.append(cp.cuda.get_elapsed_time(s, e))
    return float(np.median(ts))


def whole_network_ms(side, seed=5):
    """Median time of region_forward over the whole final map of a random image."""
    params = load_weights()
    img = cp.asarray(np.random.default_rng(seed).standard_normal((3, side, side), dtype=np.float32))
    R = Rect(0, side // 4, 0, side // 4)
    ms = _time_gpu(lambda: region_forward(DEV, img, params, _SRC, R, side),
                   launches=30 if side <= 1024 else 6, warmup=2)
    del img
    cp.get_default_memory_pool().free_all_blocks()
    return ms


def redundancy(remeasure=False):
    """Table 6.4 and the cost model's checks. With remeasure=True the whole network is
    also timed on this GPU, next to the book's RTX 5070 measurements."""
    d, fits = DESIGNS["6 convolutions"], FITS["chapter"]
    table = []
    for s in SIDES:
        w, r = simulate(WHOLE, s), simulate(REGIONS, s)
        table.append({"side": s, "gpu_work": r["work"] / w["work"], "bytes_sent": r["bytes"] / w["bytes"]})
    model = []
    for s in SIDES:
        m = S.task_time(d, S.whole_rect(d, s), s) * 1e3
        row = {"side": s, "model_ms": m, "measured_ms": fits["whole_network_measured_ms"][str(s)]}
        row["model_below"] = 1 - m / row["measured_ms"]
        if remeasure:
            row["this_gpu_ms"] = whole_network_ms(s)
            row["model_below_this_gpu"] = 1 - m / row["this_gpu_ms"]
        model.append(row)
    lf = fits["layer_fits"].values()
    from_256 = [r["model_below"] for r in model if r["side"] >= 256]
    return {"table": table,
            "layer_fixed_cost_ms": (min(f["a_ms"] for f in lf), max(f["a_ms"] for f in lf)),
            "layer_fit_worst_error": max(f["max_abs_rel_err"] for f in lf),
            "whole_network": model, "model_below_from_256": (min(from_256), max(from_256)),
            "model_below_128": model[0]["model_below"]}


def communication():
    d, out = DESIGNS["6 convolutions"], {"schedules": {}}
    for link, (rtt, bw) in LINKS.items():
        st = S.Setup(side=128, rtt=rtt, bw=bw, uplink="parallel")
        for name, exchange in S.SCHEDULES.items():
            Ts = [S.run_staged(d, S.Request(st, SCHEDULE_SEED, r, S.Fault("none")), exchange)
                  for r in range(N_REQ)]
            out["schedules"][(link, name)] = float(np.median(Ts)) * 1e3
    w = out["schedules"]
    out["once_macs_ratio"] = (S.schedule_macs(d, 128, S.SCHEDULES["once"])
                              / S.schedule_macs(d, 128, S.SCHEDULES["every convolution"]))
    out["ms_per_extra_exchange"] = (w[("wide area", "every convolution")] - w[("wide area", "once")]) / 5
    out["rtt"] = {rtt: {arm: _ms(simulate(arm, 4096, rtt=rtt)["p99"]) for arm in (HALO, REGIONS)}
                  for rtt in (0.005, 0.2)}
    return out


def deep_exactness(name, sides=(256, 512, 1024)):
    """Every tile and pair from region_forward against cnn_forward, bit for bit."""
    net = NETS[name]
    params = random_params(net)
    rng = np.random.default_rng(2026)
    out = []
    for side in sides:
        img = rng.standard_normal((3, side, side)).astype(np.float32)
        feats, _ = cnn_forward(DEV, img, params, _SRC, net)
        feats = cp.asnumpy(feats)
        f = side // (net.pool ** len(net.pool_after)) // 4
        rects = ([Rect(i * f, (i + 1) * f, j * f, (j + 1) * f) for i in range(4) for j in range(4)]
                 + [Rect(i * f, (i + 1) * f, 2 * j * f, (2 * j + 2) * f) for i in range(4) for j in range(2)])
        ok = 0
        for R in rects:
            _, inp = region_plan(R, side, net)
            y = region_forward(DEV, img[:, inp[0].r0:inp[0].r1, inp[0].c0:inp[0].c1],
                               params, _SRC, R, side, net)
            ok += int(np.array_equal(cp.asnumpy(y), feats[:, R.r0:R.r1, R.c0:R.c1]))
        out.append({"side": side, "rectangles": len(rects), "bitwise_equal": ok})
        del feats
        cp.get_default_memory_pool().free_all_blocks()
    return out


def receptive_field_results(check_exactness=True):
    out = {"R_J": {n: receptive_field(net) for n, net in NETS.items()}, "table": {}, "rtt_200": {}}
    for n in NETS:
        out["table"][n] = {s: (_ms(simulate(REGIONS, s, design=n)["p99"]),
                               _ms(simulate(HALO, s, design=n)["p99"])) for s in (1024, 4096)}
        out["rtt_200"][n] = {s: (_ms(simulate(REGIONS, s, rtt=0.2, design=n)["p99"]),
                                 _ms(simulate(HALO, s, rtt=0.2, design=n)["p99"])) for s in DEEP_SIDES}
    out["ratio_1024"] = {n: t[1024][1] / t[1024][0] for n, t in out["table"].items()}
    out["regions_first_at_200ms"] = {n: all(a < b for a, b in v.values()) for n, v in out["rtt_200"].items()}
    margins = list(out["ratio_1024"].values()) + [b / a for v in out["rtt_200"].values() for a, b in v.values()]
    out["smallest_margin"] = min(margins)
    out["tiles_macs_ratio_4096"], out["fit_below_measured"], out["exactness"] = {}, {}, {}
    for n in ("13 convolutions", "21 convolutions"):
        d = DESIGNS[n]
        whole = S.region_macs(S.whole_rect(d, 4096), 4096, d.net)
        out["tiles_macs_ratio_4096"][n] = sum(S.region_macs(S.tile_rect(d, t, 4096), 4096, d.net)
                                              for t in range(16)) / whole
        rows = []
        for m in FITS[FIT_KEY[n]]["measured_ms"]:
            s = m["side"]
            rows.append((1 - S.task_time(d, S.whole_rect(d, s), s) * 1e3 / m["whole"],
                         1 - S.task_time(d, S.tile_rect(d, 5, s), s) * 1e3 / m["tile"]))
        out["fit_below_measured"][n] = rows
        if check_exactness:
            out["exactness"][n] = deep_exactness(n)
    return out


def uplink():
    st = {arm: _ms(simulate(arm, 4096, uplink="shared")["p99"])
          for arm in (WHOLE, REGIONS, REGIONS_2, PAIRS_2)}
    return {"p99_ms": st, "image_send_s": 4 * 3 * 4096 * 4096 / 125e6}


def failures():
    arms = (HALO, REGIONS, PAIRS_2, REGIONS_2)
    conds = ("none", "one worker failed", "each worker fails, p = 0.10")
    table = {c: {a: _ms(simulate(a, 4096, fault=c)["p99"]) for a in arms} for c in conds}
    complete = {a: simulate(a, 4096, fault="each worker fails, p = 0.10")["complete"] for a in arms}
    others = {c: {a: _ms(simulate(a, 4096, fault=c)["p99"]) for a in (PAIRS_2, REGIONS_2)}
              for c in ("a worker 10 times slower", "a 1 s stall", "a failure halfway through a task")}
    w = {a: simulate(a, 4096)["work"] for a in (WHOLE, REGIONS, REGIONS_2)}
    return {"table": table, "workers": {a: S.WORKERS[a] for a in arms}, "complete_p10": complete,
            "other_faults": others, "work_2_copies_over_whole": w[REGIONS_2] / w[WHOLE],
            "work_2_copies_over_1_copy": w[REGIONS_2] / w[REGIONS]}


def budgets(launches=30, rounds_=7):
    d = DESIGNS["6 convolutions"]
    memory = {s: S.arm_peak(d, WHOLE, s) / 1e9 for s in (1024, 2048, 4096)}
    tasks = {"tile": S.arm_peak(d, REGIONS, 4096) / 1e9, "pair": S.arm_peak(d, PAIRS_2, 4096) / 1e9}
    params = load_weights()
    rng = np.random.default_rng(3)
    pair = {}
    for side in (128, 1024):
        t = side // 16                                   # final tile side
        img = rng.standard_normal((3, side, side), dtype=np.float32)
        runs, macs = {}, {}
        for kind, R in (("tile", Rect(t, 2 * t, t, 2 * t)), ("pair", Rect(t, 2 * t, t, 3 * t))):
            _, inp = region_plan(R, side)
            patch = cp.asarray(img[:, inp[0].r0:inp[0].r1, inp[0].c0:inp[0].c1])
            runs[kind] = lambda patch=patch, R=R: region_forward(DEV, patch, params, _SRC, R, side)
            macs[kind] = S.region_macs(R, side)
        # small tasks are dominated by launch overhead, which drifts, so the 2 kinds
        # are timed in alternating rounds and each takes the median of its rounds
        rounds = {"tile": [], "pair": []}
        for _ in range(rounds_):
            for kind in rounds:
                rounds[kind].append(_time_gpu(runs[kind], launches, warmup=10))
        ms = {kind: float(np.median(v)) for kind, v in rounds.items()}
        pair[side] = {"time": ms["pair"] / (2 * ms["tile"]), "macs": macs["pair"] / (2 * macs["tile"]),
                      "tile_ms": ms["tile"], "pair_ms": ms["pair"]}
    return {"whole_network_gb": memory, "task_gb_4096": tasks, "pair_vs_2_tiles": pair,
            "gpu": cp.cuda.runtime.getDeviceProperties(DEV)["name"].decode()}


def _layer_outputs(img, params, net=NET):
    x, outs = cp.asarray(img), []
    for k, r in enumerate(net.radii):
        x = conv_layer(DEV, cp.pad(x, ((0, 0), (r, r), (r, r))), params[f"w{k}"], params[f"b{k}"], _SRC)
        outs.append(x)
        if k in net.pool_after:
            x = max_pool(x, net.pool)
    return outs


def containment(n_images=200, pixel=(40, 31), delta=1.0, net=NET):
    """Add `delta` to channel 0 of one input pixel and run the network twice. At every
    convolution, count the cells that changed outside the predicted reach: the changed
    rectangle grown by the radius at each convolution and mapped to the pooled cells
    that cover it at each pool."""
    params = load_weights()
    r0, r1, c0, c1, s, pred = pixel[0], pixel[0] + 1, pixel[1], pixel[1] + 1, 128, []
    for k, r in enumerate(net.radii):
        r0, r1, c0, c1 = max(r0 - r, 0), min(r1 + r, s), max(c0 - r, 0), min(c1 + r, s)
        m = np.zeros((s, s), bool)
        m[r0:r1, c0:c1] = True
        pred.append(m)
        if k in net.pool_after:
            p = net.pool
            r0, r1, c0, c1, s = r0 // p, -(-r1 // p), c0 // p, -(-c1 // p), s // p
    outside, changed = np.zeros(len(pred), int), np.zeros(len(pred), int)
    for i in range(n_images):
        img = image(i)
        dirty = img.copy()
        dirty[0, pixel[0], pixel[1]] += delta
        a, b = _layer_outputs(img, params), _layer_outputs(dirty, params)
        for k in range(len(pred)):
            ch = cp.asnumpy((a[k] != b[k]).any(axis=0))
            outside[k] += int((ch & ~pred[k]).sum())
            changed[k] = max(changed[k], int(ch.sum()))
    return {"images": n_images, "predicted_cells": [int(m.sum()) for m in pred],
            "most_changed": changed.tolist(), "changed_outside": outside.tolist()}
