# Chapter 6: Independence Geometry

The code for Chapter 6 of *Decentralized Parallel Programming*. It builds convolution
on one GPU, extends it to a trained convolutional network, splits the network across
16 workers that exchange halos before every convolution, and then gives each worker
the input patch its region of the final feature map depends on, so that every region
is computed with no messages to any other worker. A coordinator runs those
independent regions as one or 2 copies, takes the first copy to succeed, and gives a
failed task to a spare.

Section 6.2.1 of the book refers to this folder,
`Decentralized_Parallel_Computing/Ch06/`, as the chapter's companion code.

## The files, in the order the chapter builds them

| file | chapter section | listings | what it is |
|---|---|---|---|
| `kernels.cu` | 6.1.1, 6.1.3 | 6.1, 6.3 | `Conv2DBasicKernel`, direct convolution with one thread per output, and `ConvLayerKernel<R>`, one layer of the network over a padded input region. The only device code in the chapter. |
| `image_convolution.py` | 6.1.1 | 6.2 | `conv2d_basic`: launch listing 6.1. Its demo runs the examples of figures 6.1 and 6.2. |
| `cnn.py` | 6.1.3 | 6.4, 6.5 | `conv_layer`, `max_pool`, `Net`, `head` and `cnn_forward`: the whole network on one GPU. |
| `model.py` | 6.1.3, 6.2.2 | | The Imagenette download and preprocessing, and `load_weights()`. |
| `distributed_cnn.py` | 6.3.2 | 6.6, 6.7 | `pad_with_halos` and `distributed_cnn`: the network across a 4 ✕ 4 grid of workers, exchanging halos before every convolution. |
| `collective_cnn.py` | 6.3.2 | 6.8 | `mpi_halo_exchange`: the same exchange with MPI, in 2 phases so the corners arrive. Its driver runs the network's layer loop around it on 16 ranks. |
| `regions.py` | 6.4.1, 6.4.2 | 6.9, 6.10 | `Rect`, `region_plan` and `region_forward`: the rectangles a region of the final map depends on, and the region computed from its input patch alone. |
| `independent_regions.py` | 6.4.2 | 6.11 | `tasks_for`, `region_sums` and `combine_head`: tasks, a region's 128 channel sums, and the head from the sums. |
| `region_coordinator.py` | 6.4.3 | 6.12 | `run_regions`: the coordinator for independent regions, with copies, spares and backups. |
| `serving_sim.py` | 6.2, 6.5 | | The seeded serving simulator: the whole image, the halo exchange and independent regions, with one or 2 copies, on a simulated wide-area network. Task geometry comes from listing 6.9. |
| `conv_experiments.py` | 6.2, 6.4, 6.5 | | The experiment harness: runs the listings and the simulator and returns each result the chapter reports. |
| `experiment_harness.ipynb` | | | Runs the harness and prints the chapter's experiment results: tables 6.3 to 6.6, figure 6.6, and the results quoted in sections 6.2 to 6.5. Nothing else. |
| `test_listings.py` | | | A maintainer check that every listing in the chapter matches the code here. |
| `model/weights.npz` | | | The trained weights every number in the book was measured with (87.3% of the validation images classified correctly). |
| `model/cost_fits.json` | | | Per-layer costs of `ConvLayerKernel` and the max pool, measured on the book's RTX 5070 for the chapter's network and the 2 deeper networks of section 6.5, which the simulator uses as worker compute times, and the measured network times the chapter checks them against. |

Tables 6.1 and 6.2 list the execution strategies and the experiment's settings, and
figures 6.1 to 6.5 and 6.7 to 6.10 are diagrams, so none of these is generated here.

## Getting started

```bash
pip install -r requirements.txt
```

The chapter needs an NVIDIA GPU with CuPy: every convolution runs through
`kernels.cu`, compiled at run time, and the exactness results compare GPU outputs bit
for bit. There is no CPU fallback. The book's numbers were measured on an RTX 5070.

The first run downloads Imagenette (https://github.com/fastai/imagenette, fast.ai's
10-class subset of ImageNet, 160 px version, about 94 MB) into `data/`, and decodes
the 3,925 validation images once into a cache there. `data/` is never committed.

**Reproduce the book's numbers:**

```bash
jupyter lab experiment_harness.ipynb
```

It runs in about 5 minutes on an RTX 5070. The results the notebook prints, section by
section:

- **6.2.3** Table 6.3 and figure 6.6, every request completed within the 30 s window,
  the widest 95% confidence interval at 4,096 px, the whole image's GPU time at
  128 px, and the extra GPU work of independent regions at 4,096 px.
- **6.3** The halo of a 32 ✕ 32 and an 8 ✕ 8 tile, and the halo sends and bytes of one
  128 ✕ 128 request.
- **6.4.1** R and J, the patch of an interior 8 ✕ 8 tile, and the patch's area at
  128 and 4,096 px.
- **6.4.2** Logits from 16 tiles' channel sums against `cnn_forward` over the 3,925
  validation images: the largest difference, the predicted class, accuracy, and a
  repeated run.
- **6.5, predictable redundancy** The multiply-adds of an interior tile and of the 16
  tiles, table 6.4, the per-layer fits' fixed costs and error, and the model against
  the measured whole network.
- **6.5, communication** Exchanging before every convolution against exchanging once,
  on a wide-area and an NVLink-class link, the multiply-adds of exchanging once, the
  time each extra exchange adds, and the 5 ms and 200 ms round trips at 4,096 px.
- **6.5, receptive field** Table 6.5, the speedups at 1,024 px, the deeper networks'
  extra multiply-adds, the 200 ms round trip, the fits' error against measured times,
  and exactness of every tile and pair of the deeper networks.
- **6.5, the coordinator's uplink** The shared 1 Gb/s uplink at 4,096 px.
- **6.5, failures** Table 6.6, the other single-worker faults, the requests finished
  at p = 0.10, and the GPU work of 2 copies.
- **6.5, budgets** Memory of the whole network and of tile and pair tasks, and the
  time and multiply-adds of a pair task against 2 tile tasks.
- **6.5, containment** One changed input pixel against its predicted reach.

Every simulated result reproduces exactly: the simulator charges the per-layer costs
measured on the book's RTX 5070 (`model/cost_fits.json`), not your GPU's, and every
draw is seeded. The exactness, containment and deeper-network checks run on your GPU
and give the same counts. The pair-task timing under budgets times your GPU, so it
varies from run to run and will not match the book's RTX 5070 figures exactly. The
exactness check over all 3,925 images takes about a minute; the notebook says how to
shorten it.

**Run the listings directly:**

```bash
python image_convolution.py                  # figures 6.1 and 6.2, and a 5 ✕ 5 filter
python cnn.py                                # classify 8 validation images
python distributed_cnn.py                    # listing 6.7, bitwise against one GPU
mpiexec -n 16 python collective_cnn.py       # listing 6.8, 16 MPI ranks, bitwise against one GPU
python regions.py                            # listings 6.9 and 6.10, every tile and pair bitwise
python independent_regions.py                # listing 6.11, logits from channel sums
python region_coordinator.py                 # listing 6.12, with a worker that fails
```

## Running on fewer GPUs than the book assumes

Listings 6.7 and 6.12 give each worker a device ID, and IDs may repeat: `[0] * 16`
gives 16 workers that share one GPU, and `run_regions` can use device 0 for its
spares. The arithmetic is identical; only the concurrency differs.

Listing 6.8 needs `mpi4py` and an MPI runtime. On Linux and macOS, install Open MPI
or MPICH and then `pip install mpi4py`. On Windows, `pip install mpi4py impi_rt`
installs Intel MPI with its `mpiexec`. All 16 ranks may share one GPU.

## Where the code differs from the book's listings

The function and class bodies are the listings'. The differences are what it takes
to run them:

- Each listing's imports sit at the top of its module, and each module imports the
  earlier listings it calls.
- `model.py` holds the data handling and `load_weights()`, which the chapter
  describes in prose.
- `collective_cnn.py` adds `collective_cnn`, the network's layer loop around listing
  6.8 that the chapter runs to check the exchange against `cnn_forward`.
- Each module's demo, under `if __name__ == "__main__":`, is not part of a listing.

The notebook's harness runs the serving comparisons in simulated time rather than on
the wall clock. Each strategy's tasks are the rectangles `region_plan` gives, their
compute times the measured costs of the layers those rectangles need, and the
one-copy strategies follow listing 6.12's rules for spares and backups. The halo
exchange is modeled with the overlapped schedule section 6.3.2 describes: each
worker waits only for its own 8 neighbors and computes its interior while it waits.

## What is real and what is modeled

Every serving result in this chapter carries the label `simulated_decentralized`, and
it means something specific:

- **Real.** Every convolution, pool and head that the exactness, containment and
  deeper-network checks run, on the GPU through the chapter's listings, and the
  geometry of every task, from listing 6.9.
- **Modeled.** Time and failure. Delivery times are a link's one-way latency with
  seeded jitter plus bytes over bandwidth; worker compute times are the measured
  layer costs scaled by a seeded speed per worker; a failed worker never responds;
  a spare starts a fixed 0.45 seconds after it is assigned. Nothing crosses a
  network.

No number here rests on a real multi-node deployment, and none of it should be
quoted as if it did.

## The one thing worth remembering

An output depends only on the inputs in its receptive field, so a worker given the
input patch of its region can compute every layer of that region alone, bit for bit.
The price is the repeated arithmetic near the region's edges, which the receptive
field fixes before anything runs; what it buys is that no worker waits for another,
so a late or failed worker costs only its own task, and a second copy can absorb it.
