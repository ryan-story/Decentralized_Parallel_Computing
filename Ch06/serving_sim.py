"""Chapter 6, sections 6.2 and 6.5: the seeded serving simulator.

Plumbing for the harness rather than a listing. It times one request served by each
of the chapter's strategies over a simulated wide-area network:

    "whole image"          the whole image on 1 worker
    "halo exchange"        4 ✕ 4 tiles, a halo exchanged with every neighbor before
                           each convolution, the interior computed while halos are in
                           flight; a silent worker is replaced by a spare that
                           restarts its tile
    "independent regions"  4 ✕ 4 tiles, each computed from its own input patch with
                           no exchange, one copy per tile (16 workers)
    "regions, 2 copies"    every tile on 2 workers, first result wins (32 workers)
    "pairs, 2 copies"      the 8 tasks of 2 adjacent tiles, every task on 2 workers
                           (16 workers)

The one-copy arms follow listing 6.12's rules: a worker silent for `deadline`
seconds has its task assigned to a spare, which starts `startup` seconds later, and
a task still running `spec` times its expected time gets a backup copy. Every arm
takes spares from one pool of `spares` per request.

Geometry comes from the chapter's own code: every task's rectangles are
`region_plan`'s (listing 6.9), on the network `Net` (listing 6.5) describes.

Network. The coordinator sends every input and receives every answer. A message pays
a one-way latency (rtt / 2 times lognormal jitter) and its bytes over the bandwidth.
The coordinator's uplink is either "parallel" (one link to each worker, the working
example) or "shared" (its messages leave one after another). A worker's uplink is
its own. Spatial tasks return 4 bytes per final channel, 512 bytes for the chapter's
network; the whole image returns its 10 logits.

Compute. A task's time is the measured layer cost (`Design.layers`, one fit per layer
of ConvLayerKernel plus its max pool, t = a + b * multiply-adds) summed over the
rectangles the task computes, times a seeded lognormal speed per worker.

Every arm sees the same seeded draws for the same request: the worker speeds, the
jitter and the failures depend only on (seed, request).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from cnn import NET
from regions import Rect, region_plan

GRID = 4
ARMS = ("whole image", "halo exchange", "independent regions",
        "regions, 2 copies", "pairs, 2 copies")
WORKERS = {"whole image": 1, "halo exchange": 16, "independent regions": 16,
           "regions, 2 copies": 32, "pairs, 2 copies": 16}
COPIES = {"whole image": 1, "halo exchange": 1, "independent regions": 1,
          "regions, 2 copies": 2, "pairs, 2 copies": 2}
NEIGH = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]
LOGIT_BYTES = 40


class Design:
    """A network and its measured per-layer costs."""

    def __init__(self, net, layer_fits):
        self.net = net
        self.layers = {int(k): (v["a_ms"] * 1e-3, v["b_ms_per_mac"] * 1e-3)
                       for k, v in layer_fits.items()}
        self.sums_bytes = 4 * net.channels[-1]
        self.stride = net.pool ** len(net.pool_after)   # input pixels between final cells


# ------------------------------------------------------------------ geometry and costs

def sides(side, net=NET):
    """Output side of each convolution for a side ✕ side input."""
    out, s = [], side
    for k in range(len(net.radii)):
        out.append(s)
        if k in net.pool_after:
            s //= net.pool
    return out


def region_macs(final, side, net=NET):
    """Multiply-adds to compute `final` from its patch with direct convolution."""
    out, _ = region_plan(final, side, net)
    ch = net.channels
    return sum(o.h * o.w * (2 * r + 1) ** 2 * ch[k] * ch[k + 1]
               for k, (o, r) in enumerate(zip(out, net.radii)))


def whole_rect(d, side):
    return Rect(0, side // d.stride, 0, side // d.stride)


def tile_rect(d, t, side):
    f = side // d.stride // GRID
    i, j = divmod(t, GRID)
    return Rect(i * f, (i + 1) * f, j * f, (j + 1) * f)


def pair_rect(d, p, side):
    f = side // d.stride // GRID
    i, j = divmod(p, GRID // 2)
    return Rect(i * f, (i + 1) * f, 2 * j * f, (2 * j + 2) * f)


def task_time(d, rect, side):
    """The measured layer costs over the rectangles a task computes, in seconds."""
    out, _ = region_plan(rect, side, d.net)
    ch = d.net.channels
    return sum(d.layers[k][0] + d.layers[k][1] * o.h * o.w * (2 * r + 1) ** 2 * ch[k] * ch[k + 1]
               for k, (o, r) in enumerate(zip(out, d.net.radii)))


def task_peak(d, rect, side):
    """Largest live set of one layer, in bytes: its input, the padded copy, its output."""
    out, inp = region_plan(rect, side, d.net)
    ch, best = d.net.channels, 0
    for k, r in enumerate(d.net.radii):
        o, i = out[k], inp[k]
        best = max(best, ch[k] * i.h * i.w + ch[k] * (o.h + 2 * r) * (o.w + 2 * r) + ch[k + 1] * o.h * o.w)
    return 4 * best


def patch_bytes(d, rect, side):
    _, inp = region_plan(rect, side, d.net)
    return 4 * d.net.channels[0] * inp[0].h * inp[0].w


def layer_tile_sides(d, side):
    return [s // GRID for s in sides(side, d.net)]


def arm_peak(d, arm, side):
    """Device memory the arm's largest task needs, in bytes."""
    if arm == "halo exchange":
        ch, best = d.net.channels, 0
        for k, (n, r) in enumerate(zip(layer_tile_sides(d, side), d.net.radii)):
            best = max(best, ch[k] * n * n + ch[k] * (n + 2 * r) ** 2 + ch[k + 1] * n * n)
        return 4 * best
    if arm in ("independent regions", "regions, 2 copies"):
        return max(task_peak(d, tile_rect(d, t, side), side) for t in range(GRID * GRID))
    if arm == "pairs, 2 copies":
        return max(task_peak(d, pair_rect(d, p, side), side) for p in range(GRID * GRID // 2))
    return task_peak(d, whole_rect(d, side), side)


def arm_tasks(d, arm, side):
    """(compute s, input bytes, output bytes) per task."""
    if arm in ("independent regions", "regions, 2 copies"):
        return [(task_time(d, tile_rect(d, t, side), side), patch_bytes(d, tile_rect(d, t, side), side),
                 d.sums_bytes) for t in range(GRID * GRID)]
    if arm == "pairs, 2 copies":
        return [(task_time(d, pair_rect(d, p, side), side), patch_bytes(d, pair_rect(d, p, side), side),
                 d.sums_bytes) for p in range(GRID * GRID // 2)]
    return [(task_time(d, whole_rect(d, side), side), 4 * 3 * side * side, LOGIT_BYTES)]


# The worker that a single-worker fault hits: the one computing final tile 5 (copy 0).
TARGET = {"whole image": (0, 0), "halo exchange": (5, 0), "independent regions": (5, 0),
          "regions, 2 copies": (5, 0), "pairs, 2 copies": (2, 0)}


# ------------------------------------------------------------------ the request model

@dataclass
class Setup:
    side: int = 128
    rtt: float = 0.050               # s
    bw: float = 125e6                # bytes/s per link (1 Gb/s)
    uplink: str = "parallel"         # the coordinator's uplink: parallel or shared
    jitter: float = 0.25             # lognormal log-space spread on one-way latency
    speed_sigma: float = 0.25        # lognormal log-space spread of worker speed
    deadline: float = 0.25           # s of silence before a worker counts as failed
    startup: float = 0.45            # s from assigning a spare to its start
    spec: float = 1.5                # backup copy after spec x expected task time
    spares: int = 4
    window: float = 30.0             # s observation window


@dataclass
class Fault:
    kind: str = "none"               # none, slow, stall, fail, halfway, independent
    p: float = 0.0                   # failure probability of every worker (independent)
    stall: float = 1.0               # s
    slow: float = 10.0               # times slower
    mid_frac: float = 0.5            # fails this far through its own work (halfway)


class Request:
    def __init__(self, st: Setup, seed, req, fault: Fault, deterministic=False):
        self.st, self.fault, self.det = st, fault, deterministic
        rng = np.random.default_rng([seed, req])
        self.speeds = rng.lognormal(0.0, 1.0, 128)
        self.fail_u = rng.random(128)
        self.jit = np.random.default_rng([seed, req, 7])
        self.bytes = self.msgs = 0
        self.work = 0.0
        self.spares_left = st.spares
        self.next_spare = 100
        self.src_free = 0.0
        self.up_free = {}

    def send(self, t, nbytes, src="source"):
        """Arrival time of a message handed to `src`'s uplink at time t."""
        self.bytes += nbytes
        self.msgs += 1
        ser = nbytes / self.st.bw
        if src == "source" and self.st.uplink == "shared":
            depart = max(t, self.src_free)
            self.src_free = depart + ser
        elif src != "source":
            depart = max(t, self.up_free.get(src, 0.0))
            self.up_free[src] = depart + ser
        else:
            depart = t
        j = 1.0 if self.det else self.jit.lognormal(0.0, self.st.jitter)
        return depart + ser + self.st.rtt / 2 * j

    def speed(self, w):
        return 1.0 if self.det else math.exp(self.st.speed_sigma * math.log(self.speeds[w]))

    def spare(self):
        if self.spares_left == 0:
            return None
        self.spares_left -= 1
        self.next_spare += 1
        return self.next_spare

    def state(self, w, role, arm):
        """(silent_from, silent_until, slow) for worker index w playing `role`."""
        f = self.fault
        if f.kind == "independent":
            return (0.0, math.inf, 1.0) if self.fail_u[w] < f.p else (math.inf, math.inf, 1.0)
        if f.kind == "none" or role is None or role != TARGET[arm]:
            return (math.inf, math.inf, 1.0)
        if f.kind == "slow":
            return (math.inf, math.inf, f.slow)
        if f.kind == "stall":
            return (0.0, f.stall, 1.0)
        if f.kind == "fail":
            return (0.0, math.inf, 1.0)
        if f.kind == "halfway":
            return (math.nan, math.inf, 1.0)            # dies halfway through its own work
        raise ValueError(f.kind)


# ------------------------------------------------------------------ independent tasks

def run_tasks(rq: Request, arm, tasks, copies, expected):
    st = rq.st
    sends = []                                         # inputs leave the source in task order
    for ti, (comp, nin, nout) in enumerate(tasks):
        for c in range(copies):
            sends.append((ti, c, rq.send(0.0, nin)))
    arrive = {(ti, c): t for ti, c, t in sends}
    runs, done, pending = [], [], []
    for ti, (comp, nin, nout) in enumerate(tasks):
        results, silent = [], []
        for c in range(copies):
            w = ti * copies + c
            s_from, s_until, slow = rq.state(w, (ti, c), arm)
            start = arrive[(ti, c)]
            if math.isnan(s_from):
                s_from = start + rq.fault.mid_frac * comp * rq.speed(w)
            if s_from <= start < s_until:
                start = s_until
            fin = start + comp * rq.speed(w) * slow
            if s_until == math.inf and s_from < fin:        # dies before it finishes
                silent.append(s_from)
                runs.append((start, max(start, min(fin, s_from))))
                continue
            if s_from < math.inf:
                silent.append(s_from)
            results.append(rq.send(fin, nout, src=w))
            runs.append((start, fin))
        best = min(results, default=math.inf)

        def launch(order_t, comp=comp, nin=nin, nout=nout):
            # a spare that is itself silent is detected after the deadline and replaced,
            # until the pool is empty
            while True:
                sp = rq.spare()
                if sp is None:
                    return math.inf
                s_from, _, _ = rq.state(sp, None, arm)
                start = rq.send(order_t + st.startup, nin)
                fin = start + comp * rq.speed(sp)
                if s_from == math.inf:
                    runs.append((start, fin))
                    return rq.send(fin, nout, src=sp)
                runs.append((start, start))
                order_t = start + st.deadline

        if len(silent) == copies:                          # every copy silent: a spare
            detect = max(silent) + st.deadline
            if detect < best:
                best = min(best, launch(detect))
        done.append(best)
        pending.append((ti, launch, best))
    # backups after every replacement, so they never take a spare a failed task needs
    if copies == 1 and expected is not None:
        for ti, launch, best in pending:
            t_spec = st.spec * expected[ti]
            if best > t_spec:
                done[ti] = min(done[ti], launch(t_spec))
    T = max(done)
    stop = T if T < math.inf else st.window
    rq.work = sum(max(0.0, min(f, stop) - s) for s, f in runs)
    return T if T <= st.window else math.inf


# ------------------------------------------------------------------ halo exchange

def run_halo_exchange(d, rq: Request, mid_t):
    st, side, net = rq.st, rq.st.side, d.net
    ch, n_t = net.channels, GRID * GRID
    S = layer_tile_sides(d, side)
    comp = []
    for k, (n, r) in enumerate(zip(S, net.radii)):
        a, b = d.layers[k]
        comp.append((a + b * n * n * (2 * r + 1) ** 2 * ch[k] * ch[k + 1], max(n - 2 * r, 0) ** 2 / (n * n)))
    in_bytes = 4 * 3 * S[0] * S[0]

    def halo(k, dy, dx):
        return 4 * ch[k] * (net.radii[k] ** 2 if dy and dx else net.radii[k] * S[k])

    inc = {t: [] for t in range(n_t)}                  # incarnations of each tile's worker
    for t in range(n_t):
        s_from, s_until, slow = rq.state(t, (t, 0), "halo exchange")
        start = rq.send(0.0, in_bytes)
        if math.isnan(s_from):
            s_from = mid_t                              # busy for the whole request: fail mid-request
        if s_from == 0.0 and s_until < math.inf:
            start = max(start, s_until)
        inc[t].append({"w": t, "T": [start], "sp": rq.speed(t) * slow, "start": start,
                       "dead": s_from if s_until == math.inf else math.inf})
        if s_from < math.inf:
            detect = s_from + st.deadline
            if not (s_until < math.inf and detect >= s_until):
                order_t = detect
                while True:                             # replace silent spares until the pool is empty
                    sp = rq.spare()
                    if sp is None:
                        break
                    sf, _, _ = rq.state(sp, None, "halo exchange")
                    s2 = rq.send(order_t + st.startup, in_bytes)
                    if sf == math.inf:
                        inc[t].append({"w": sp, "T": [s2], "sp": rq.speed(sp), "start": s2, "dead": math.inf})
                        break
                    order_t = s2 + st.deadline

    for k in range(len(net.radii)):
        full, inner = comp[k]
        sent = {}
        if k > 0:                                       # every live incarnation sends its halos
            for t in range(n_t):
                for c in inc[t]:
                    tk = c["T"][k]
                    if tk <= c["dead"]:
                        i, j = divmod(t, GRID)
                        for dy, dx in NEIGH:
                            if 0 <= i + dy < GRID and 0 <= j + dx < GRID:
                                nt = (i + dy) * GRID + j + dx
                                a = rq.send(tk, halo(k, dy, dx), src=c["w"])
                                sent[(t, nt)] = min(sent.get((t, nt), math.inf), a)
        for t in range(n_t):
            i, j = divmod(t, GRID)
            for c in inc[t]:
                prev = c["T"][k]
                ready = prev
                if k > 0:
                    for dy, dx in NEIGH:
                        if 0 <= i + dy < GRID and 0 <= j + dx < GRID:
                            nt = (i + dy) * GRID + j + dx
                            # a halo sent before this incarnation existed is resent to it
                            a = sent.get((nt, t), math.inf)
                            if a < c["start"]:
                                a = rq.send(c["start"], halo(k, dy, dx), src=f"replay{nt}")
                            ready = max(ready, a)
                dur = full * c["sp"]
                c["T"].append(max(prev + inner * dur, ready) + (1 - inner) * dur)
                if c["T"][-1] <= c["dead"]:
                    c["busy"] = c.get("busy", 0.0) + dur          # GPU time, not time spent waiting
    finals = []
    for t in range(n_t):
        best = math.inf
        for c in inc[t]:
            if c["T"][-1] <= c["dead"]:
                best = min(best, rq.send(c["T"][-1], d.sums_bytes, src=c["w"]))
        finals.append(best)
    T = max(finals)
    rq.work = sum(c.get("busy", 0.0) for t in inc for c in inc[t])
    return T if T <= st.window else math.inf


# ------------------------------------------------------------------ one request, one arm

def expected(d, arm, st: Setup):
    """The arm's completion time with no jitter, unit speeds and no fault, and each
    task's own expected completion, which sets the backup threshold."""
    rq = Request(st, 0, 0, Fault("none"), deterministic=True)
    if arm == "halo exchange":
        return run_halo_exchange(d, rq, math.inf), None
    tasks = arm_tasks(d, arm, st.side)
    T = run_tasks(rq, arm, tasks, COPIES[arm], None)
    rq2 = Request(st, 0, 0, Fault("none"), deterministic=True)
    per = []
    for comp, nin, nout in tasks:
        a = rq2.send(0.0, nin)
        per.append(a + comp + st.rtt / 2 + nout / st.bw)
    return T, per


def run_request(d, arm, st: Setup, fault: Fault, seed, req, exp):
    T_exp, per = exp
    rq = Request(st, seed, req, fault)
    mid_t = fault.mid_frac * T_exp if fault.kind == "halfway" else math.inf
    if arm == "halo exchange":
        T = run_halo_exchange(d, rq, mid_t)
    else:
        T = run_tasks(rq, arm, arm_tasks(d, arm, st.side), COPIES[arm], per)
    return {"T": T, "work": rq.work, "bytes": rq.bytes, "msgs": rq.msgs}


# ------------------------------------------------------------------ exchange schedules

SCHEDULES = {"every convolution": (0, 1, 2, 3, 4, 5), "once": (0,)}


def _inter(a, b):
    h = max(0, min(a.r1, b.r1) - max(a.r0, b.r0))
    w = max(0, min(a.c1, b.c1) - max(a.c0, b.c0))
    return h * w


def stage_plan(d, t, side, exchange):
    """For tile t, per stage between exchanges: (first layer, rectangle computed at each
    layer, rectangle of input read at the first layer, the tile's own cells there). A
    stage computes the tile's own output at its last layer plus whatever the later
    layers of the same stage need."""
    net = d.net
    S = sides(side, net)
    i, j = divmod(t, GRID)
    own = lambda k: Rect(i * S[k] // GRID, (i + 1) * S[k] // GRID, j * S[k] // GRID, (j + 1) * S[k] // GRID)
    starts = sorted(exchange)
    bounds = starts + [len(net.radii)]
    plan = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        comp = {}
        R = own(b - 1)
        for k in range(b - 1, a - 1, -1):
            if k < b - 1 and k in net.pool_after:
                R = R.scale(net.pool)
            comp[k] = R
            inp = R.grow(net.radii[k], S[k])
            R = inp
        plan.append((a, comp, inp, own(a)))
    return plan


def schedule_macs(d, side, exchange):
    ch, total = d.net.channels, 0
    for t in range(GRID * GRID):
        for a, comp, _, _ in stage_plan(d, t, side, exchange):
            total += sum(R.h * R.w * (2 * d.net.radii[k] + 1) ** 2 * ch[k] * ch[k + 1]
                         for k, R in comp.items())
    return total


def run_staged(d, rq: Request, exchange):
    """Every worker present: before each stage, a worker receives from every neighbor
    the cells of the neighbor's region its stage reads, then computes the stage's
    layers on rectangles enlarged by the stage's receptive field."""
    st, side, net = rq.st, rq.st.side, d.net
    ch, n_t = net.channels, GRID * GRID
    S = sides(side, net)
    plans = [stage_plan(d, t, side, exchange) for t in range(n_t)]
    T = [rq.send(0.0, 4 * 3 * (S[0] // GRID) ** 2) for t in range(n_t)]
    rq.work = 0.0
    for si in range(len(plans[0])):
        sent = {}
        a = plans[0][si][0]
        for t in range(n_t):                               # neighbors send what t's stage reads
            _, _, inp_t, own_t = plans[t][si]
            i, j = divmod(t, GRID)
            for dy, dx in NEIGH:
                if 0 <= i + dy < GRID and 0 <= j + dx < GRID:
                    nt = (i + dy) * GRID + j + dx
                    cells = _inter(inp_t, plans[nt][si][3])
                    if cells:
                        src_ready = T[nt] if si > 0 else 0.0
                        sent[(nt, t)] = rq.send(src_ready, 4 * ch[a] * cells, src=nt)
        newT = []
        for t in range(n_t):
            a, comp, inp, own = plans[t][si]
            durs = []
            for k, R in sorted(comp.items()):
                A, B = d.layers[k]
                durs.append((A + B * R.h * R.w * (2 * net.radii[k] + 1) ** 2 * ch[k] * ch[k + 1]) * rq.speed(t))
            rq.work += sum(durs)
            inner_rect = Rect(own.r0 + net.radii[a], own.r1 - net.radii[a], own.c0 + net.radii[a], own.c1 - net.radii[a])
            first = comp[a]
            inner = _inter(inner_rect, first) / (first.h * first.w) if inner_rect.h > 0 and inner_rect.w > 0 else 0.0
            ready = max([T[t]] + [v for (src, dst), v in sent.items() if dst == t])
            newT.append(max(T[t] + inner * durs[0], ready) + (1 - inner) * durs[0] + sum(durs[1:]))
        T = newT
    return max(rq.send(T[t], d.sums_bytes, src=t) for t in range(n_t))
