"""
URC unseen-object detector (v6): image in -> raw anomaly map out (no smoothing, no threshold).
FP16 on GPU (Jetson), FP32 on CPU.

    python anomaly_detector.py img.jpg        # shows the map, saves img_map.png, prints the time per frame

    from anomaly_detector import anomaly_map
    amap = anomaly_map("img.jpg")             # HxW array, same size as the image; high = not normal terrain
    # camera frames: anomaly_map(frame_rgb) with an HxWx3 uint8 RGB array (OpenCV gives BGR: frame[..., ::-1])
"""
import os
import sys
import time
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "model", "ae_semisup_best.pt")
STATS = os.path.join(HERE, "model", "stats", "enc_stats.pt")
MODEL_SIZE = (576, 768)     # (height, width) the model runs at
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
torch.backends.cudnn.benchmark = True   # input size is fixed: let cuDNN pick the fastest kernels


# ---------------------------------------------------------------------------
def down(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 4, 2, 1, bias=False), nn.BatchNorm2d(cout), nn.LeakyReLU(0.2))


def up(cin, cout):
    return nn.Sequential(nn.ConvTranspose2d(cin, cout, 4, 2, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU())


class ConvAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(down(3, 64), down(64, 128), down(128, 256), down(256, 512),
                                     down(512, 1024), nn.Conv2d(1024, 16, 3, 1, 1))
        self.decoder = nn.Sequential(nn.ConvTranspose2d(16, 1024, 3, 1, 1, bias=False), nn.BatchNorm2d(1024), nn.ReLU(),
                                     up(1024, 512), up(512, 256), up(256, 128), up(128, 64),
                                     nn.ConvTranspose2d(64, 3, 4, 2, 1), nn.Sigmoid())

    def forward(self, x):
        return self.decoder(self.encoder(x))


# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def load_model():
    """Autoencoder (FP16 on GPU) + per-channel feature mean/std (FP32), loaded once."""
    ae = ConvAE()
    weights = torch.load(WEIGHTS, map_location="cpu")
    ae.load_state_dict(weights.get("model", weights))
    ae.eval().to(DEVICE, DTYPE)
    stats = torch.load(STATS, map_location="cpu")
    mu = [m.to(DEVICE) for m in stats["mu"]]
    sigma = [s.to(DEVICE) for s in stats["sigma"]]
    return ae, mu, sigma


def preprocess(image):
    """Path / PIL image / HxWx3 uint8 RGB -> (1,3,576,768) tensor in [0,1] on the GPU, original (height, width)."""
    if isinstance(image, str):
        image = Image.open(image)
    rgb = np.asarray(image.convert("RGB")) if isinstance(image, Image.Image) else image
    x = torch.from_numpy(np.require(rgb, np.uint8, ["C", "W"])).to(DEVICE).permute(2, 0, 1)[None].float() / 255
    x = F.interpolate(x, size=MODEL_SIZE, mode="bilinear", align_corners=False, antialias=True)
    return x.to(DTYPE), rgb.shape[:2]


def encoder_features(ae, x):
    """Outputs of the first 4 encoder blocks (64/128/256/512 channels)."""
    feats = []
    for block in ae.encoder[:4]:
        x = block(x)
        feats.append(x)
    return feats


def feature_difference(f_in, f_rec, mu, sigma):
    """Relative L1 between normalised features of input and reconstruction, upsampled to model size (FP32)."""
    f_in, f_rec = (f_in.float() - mu) / sigma, (f_rec.float() - mu) / sigma
    diff = (f_in - f_rec).abs().mean(1, keepdim=True) / (f_in.abs().mean() + 1e-8)
    return F.interpolate(diff, size=MODEL_SIZE, mode="bilinear", align_corners=False)


def resize_map(m, size):
    """9x9 box blur (always on), then (1,1,576,768) -> HxW at `size`."""
    m = F.avg_pool2d(m, 9, 1, 4, count_include_pad=False)
    if tuple(size) != MODEL_SIZE:
        m = F.interpolate(m, size=tuple(size), mode="bilinear", align_corners=False)
    return m[0, 0]



@torch.no_grad()
def anomaly_map(image, full_res=True):
    """Raw anomaly map for one image. full_res=False returns it at 576x768 (cheaper)."""
    ae, mu, sigma = load_model()
    x, size = preprocess(image)
    recon = ae(x)
    diffs = [feature_difference(a, b, m, s)
             for a, b, m, s in zip(encoder_features(ae, x), encoder_features(ae, recon), mu, sigma)]
    m = resize_map(torch.stack(diffs).mean(0), size if full_res else MODEL_SIZE)
    return m.cpu().numpy()


if __name__ == "__main__":
    path = sys.argv[1]
    rgb = np.asarray(Image.open(path).convert("RGB"))
    amap = anomaly_map(rgb)
    t = time.perf_counter()
    for _ in range(10):
        anomaly_map(rgb)
    ms = (time.perf_counter() - t) / 10 * 1000
    print(f"map min {amap.min():.3f} | median {np.median(amap):.3f} | max {amap.max():.3f} "
          f"| {ms:.1f} ms/frame on {DEVICE} ({str(DTYPE).split('.')[-1]})")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].imshow(rgb)
    ax[0].set_title("Input")
    ax[1].imshow(amap, cmap="inferno", vmin=0, vmax=amap.max())
    ax[1].set_title("Anomaly map")
    for a in ax:
        a.axis("off")
    plt.tight_layout()
    out = os.path.splitext(path)[0] + "_map.png"
    fig.savefig(out, dpi=120)
    print("saved", out)
    plt.show()