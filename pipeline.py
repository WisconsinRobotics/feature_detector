"""
URC detection pipeline: camera frame -> anomaly map (anomaly_detector.py) -> boxes (detections.py).

1) Calibrate once per model + camera, on frames with NO objects (~200 is good):
       python pipeline.py calibrate --clean path/to/clean_frames --out thresholds.json
   Picks the threshold T so that ~5% of clean frames give a false box (--fpr to change).
   Add --horizon 0.25 if the camera sees sky (ignores the top quarter of the frame).

2) Run on images (saves drawn boxes + a results.json):
       python pipeline.py detect path/to/image_or_folder --thresholds thresholds.json --out det_out

3) From code (e.g. the tracker):
       from pipeline import Detector
       det = Detector("thresholds.json")
       boxes, mask = det(frame_rgb)      # frame_rgb: HxWx3 uint8 RGB (OpenCV frames: frame[..., ::-1])
   boxes: list of dicts (box, center, peak_xy, score, mean, area), sorted by score
   mask:  bool HxW of detected pixels
   Both are in the input frame's own pixels.
   Region growing (boxes cover whole objects): "grow": 0.8 in thresholds.json (or Detector(..., grow=0.8),
   or --grow 0.8). No recalibration needed.

4) Live video on the rover: turn on the adaptive threshold, so T follows the terrain:
       det = Detector("thresholds.json", adaptive=True)     # or "adaptive": true in thresholds.json
       for frame in stream: boxes, mask = det(frame)       # det.thr = threshold used on this frame
   Uses the fixed T for the first 50 frames, then median + k*MAD of the last 50 frames.
   Only for consecutive frames from one camera: leave it off for folders of unrelated images.
   det.reset() when the stream restarts.

The map is computed at model resolution (576x768) and boxes/mask are scaled back to the frame size, so
min_area / merge_px are in 576x768 pixels. All settings are saved in thresholds.json and reused by
Detector, so calibration and detection always match. Recalibrate whenever the model or camera changes.
"""
import argparse
import glob
import json
import os
import time

import numpy as np
from PIL import Image

import detections as D

# Which model makes the maps. Default: Aarav's v6 (anomaly_detector.py).
# To compare models: AD_MODULE=anomaly_detector_old python3 pipeline.py ...
_AD = __import__(os.environ.get("AD_MODULE", "anomaly_detector"))
WEIGHTS, anomaly_map = _AD.WEIGHTS, _AD.anomaly_map

EXTS = (".png", ".jpg", ".jpeg")


def _rgb(path):
    return np.asarray(Image.open(path).convert("RGB"))


def _files(path):
    if os.path.isdir(path):
        return sorted(f for f in glob.glob(os.path.join(path, "**", "*"), recursive=True)
                      if f.lower().endswith(EXTS) and not os.path.splitext(f)[0].endswith("_map"))
    return [path]


def _map(rgb):
    # model-resolution map; anomaly_detector.py already applies the 9x9 blur
    return anomaly_map(rgb, full_res=False)


class Detector:
    def __init__(self, thresholds="thresholds.json", grow=None, max_grow=None, adaptive=None):
        with open(thresholds) as f:
            self.cfg = json.load(f)
        self.adaptive = adaptive if adaptive is not None else self.cfg.get("adaptive", False)
        self._at = None
        self.thr = self.cfg["thr"]
        # region growing: argument > thresholds.json > off
        self.grow = grow if grow is not None else self.cfg.get("grow", 1.0)
        self.max_grow = max_grow if max_grow is not None else self.cfg.get("max_grow", 8.0)
        if os.path.basename(self.cfg.get("weights", "")) != os.path.basename(WEIGHTS):
            print(f"WARNING: {thresholds} was calibrated for {self.cfg.get('weights')}, "
                  f"but anomaly_detector.py loads {WEIGHTS}. Recalibrate.")
        self._ground = None

    def __call__(self, rgb):
        amap = _map(rgb)
        if self._ground is None or self._ground.shape != amap.shape:
            self._ground = D.ground_mask(amap.shape, self.cfg["horizon"])
        c = self.cfg
        if self.adaptive and self._at is None:
            self._at = D.AdaptiveThreshold(c["thr"], c.get("adaptive_window", 50), c.get("adaptive_k", 2.25),
                                           self._ground, smooth_k=1, min_area=c["min_area"], merge_px=c["merge_px"])
        self.thr = self._at.threshold() if self.adaptive else c["thr"]
        out = D.detect_objects(amap, self.thr, self._ground, smooth_k=1, min_area=c["min_area"],
                               merge_px=c["merge_px"], max_dets=c["max_dets"], out_size=rgb.shape[:2],
                               grow=self.grow, max_grow=self.max_grow)
        if self.adaptive:
            self._at.update(amap)
        return out

    def reset(self):
        """Forget the adaptive threshold's history (new stream / new place)."""
        if self._at is not None:
            self._at.reset()


def calibrate_cmd(a):
    files = _files(a.clean)
    assert files, f"no images in {a.clean}"
    t0 = time.time()
    maps = [_map(_rgb(f)) for f in files]
    ground = D.ground_mask(maps[0].shape, a.horizon)
    thr = D.calibrate(maps, a.fpr, ground, smooth_k=1, min_area=a.min_area, merge_px=a.merge_px)
    cfg = dict(thr=thr, fpr=a.fpr, horizon=a.horizon, min_area=a.min_area, merge_px=a.merge_px,
               max_dets=a.max_dets, n_clean_frames=len(files), clean_dir=os.path.abspath(a.clean),
               weights=WEIGHTS, map_size=list(maps[0].shape), date=time.strftime("%Y-%m-%d %H:%M"))
    with open(a.out, "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"T = {thr:.4f} from {len(files)} clean frames ({a.fpr:.0%} false-alarm budget, "
          f"{time.time() - t0:.0f}s) -> saved {a.out}")
    if len(files) < 100:
        print(f"note: only {len(files)} clean frames; ~200 gives a more stable T")


def detect_cmd(a):
    det = Detector(a.thresholds, a.grow, a.max_grow, a.adaptive or None)
    files = _files(a.input)
    assert files, f"no images at {a.input}"
    os.makedirs(a.out, exist_ok=True)
    results = {}
    for f in files:
        rgb = _rgb(f)
        t0 = time.perf_counter()
        boxes, _ = det(rgb)
        ms = (time.perf_counter() - t0) * 1000
        stem = os.path.splitext(os.path.basename(f))[0]
        Image.fromarray(D.draw(rgb, boxes)).save(os.path.join(a.out, f"{stem}_boxes.jpg"), quality=90)
        results[stem] = boxes
        print(f"{stem}: {len(boxes)} box(es), {ms:.0f} ms" + (f", T={det.thr:.3f}" if det.adaptive else "") +
              "".join(f"\n    box {d['box']}  center ({d['center'][0]:.0f}, {d['center'][1]:.0f})  "
                      f"score {d['score']:.3f}" for d in boxes))
    with open(os.path.join(a.out, "results.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    print(f"saved {len(files)} images + results.json to {a.out}/")


def main():
    ap = argparse.ArgumentParser(description="anomaly map -> boxes")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate", help="pick the threshold from object-free frames")
    c.add_argument("--clean", required=True, help="folder of frames with NO objects (same camera + model)")
    c.add_argument("--out", default="thresholds.json")
    c.add_argument("--fpr", type=float, default=0.05, help="share of clean frames allowed a false box")
    c.add_argument("--horizon", type=float, default=0.0, help="ignore this top fraction of the frame (sky)")
    c.add_argument("--min-area", type=int, default=30, help="smallest box, in 576x768 pixels")
    c.add_argument("--merge-px", type=int, default=8, help="merge fragments closer than this, 576x768 px")
    c.add_argument("--max-dets", type=int, default=10)
    d = sub.add_parser("detect", help="run on an image or a folder")
    d.add_argument("input")
    d.add_argument("--thresholds", default="thresholds.json")
    d.add_argument("--out", default="det_out")
    d.add_argument("--grow", type=float, default=None,
                   help="region growing: extend boxes into pixels above grow*T (e.g. 0.85; 1 = off)")
    d.add_argument("--max-grow", type=float, default=None, help="max grown size / original size")
    d.add_argument("--adaptive", action="store_true",
                   help="adaptive threshold: only for a folder of CONSECUTIVE frames from one drive (sorted by name)")
    a = ap.parse_args()
    calibrate_cmd(a) if a.cmd == "calibrate" else detect_cmd(a)


if __name__ == "__main__":
    main()
