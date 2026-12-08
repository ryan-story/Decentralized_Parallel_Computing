"""Chapter 6: the data and the trained weights behind the chapter's network.

    validation_images()    the 3,925 Imagenette validation images, uint8
                           (N, 160, 160, 3), and their labels
    image(i)               validation image i as the network's input: the center
                           128 ✕ 128 crop, normalized, float32 (3, 128, 128)
    load_weights()         the trained parameters as NumPy arrays: w0 to w5 and b0
                           to b5 for the 6 convolutions, head_w and head_b for the
                           linear layer

The network is the one listing 6.5 defines: 6 convolutions of radius 1, each with a
bias and a ReLU, 2 ✕ 2 max pools after the second and fourth, and a head over 10
classes. The weights in model/weights.npz are the ones every number in the book was
measured with. They classify 87.3% of the validation images correctly.

Data: Imagenette (https://github.com/fastai/imagenette), fast.ai's 10-class subset of
ImageNet, 160 px version. The first call downloads the archive (about 94 MB) into
data/, decodes the validation split once and caches it there as one array. Every
image is resized so its short side is 160 pixels and center-cropped to 160 ✕ 160;
the network sees the center 128 ✕ 128 crop, normalized with the ImageNet channel
means and standard deviations. data/ is never committed.
"""

from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
WEIGHTS = HERE / "model" / "weights.npz"

CLASS_NAMES = ["tench", "English springer", "cassette player", "chain saw", "church",
               "French horn", "garbage truck", "gas pump", "golf ball", "parachute"]
SIDE = 160
CROP = 128
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_weights(path=WEIGHTS):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def download(data=DATA):
    """Fetch the archive into `data` and unpack its validation split, once."""
    root = data / "imagenette2-160"
    if (root / "val").exists():
        return root
    data.mkdir(exist_ok=True)
    archive = data / "imagenette2-160.tgz"
    if not archive.exists():
        print("downloading", URL)
        urllib.request.urlretrieve(URL, archive)
    with tarfile.open(archive) as tar:
        members = [m for m in tar.getmembers() if m.name.startswith("imagenette2-160/val/")]
        tar.extractall(data, members=members, filter="data")
    return root


def decode_split(root, split="val"):
    """Every image of one split, resized and center-cropped to 160 ✕ 160."""
    from PIL import Image

    root = Path(root) / split
    classes = sorted(p.name for p in root.iterdir() if p.is_dir())
    xs, ys = [], []
    for label, cls in enumerate(classes):
        for f in sorted((root / cls).glob("*.JPEG")):
            im = Image.open(f).convert("RGB")
            w, h = im.size
            s = SIDE / min(w, h)
            im = im.resize((max(SIDE, round(w * s)), max(SIDE, round(h * s))),
                           Image.BILINEAR)
            w, h = im.size
            l, t = (w - SIDE) // 2, (h - SIDE) // 2
            xs.append(np.asarray(im.crop((l, t, l + SIDE, t + SIDE)), dtype=np.uint8))
            ys.append(label)
    return np.stack(xs), np.array(ys, dtype=np.int64)


_VAL = None


def validation_images(data=DATA):
    global _VAL
    if _VAL is None:
        cache = data / "imagenette2-160-val.npz"
        if not cache.exists():
            xva, yva = decode_split(download(data))
            np.savez(cache, xva=xva, yva=yva)
        z = np.load(cache)
        _VAL = (z["xva"], z["yva"])
    return _VAL


def normalize(images_uint8):
    """(N, H, W, 3) uint8 to (N, 3, H, W) float32, normalized per channel."""
    x = images_uint8.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def center_crop(images):
    t = (SIDE - CROP) // 2
    return images[:, t:t + CROP, t:t + CROP]


def image(i):
    xva, _ = validation_images()
    return normalize(center_crop(xva[i:i + 1]))[0]


if __name__ == "__main__":
    xva, yva = validation_images()
    params = load_weights()
    print(f"validation images: {len(xva):,}, {xva.shape[1]} x {xva.shape[2]} pixels")
    print("weights          :", ", ".join(f"{k} {v.shape}" for k, v in params.items()))
