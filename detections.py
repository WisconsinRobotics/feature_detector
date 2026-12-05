"""
Anomaly map -> bounding boxes, with a fixed, calibrated threshold.

Steps, in order:
    1. smooth      9x9 box average, so isolated hot pixels don't count as objects
    2. threshold   pixel is anomalous if smoothed score > T
    3. ground      optional: ignore the top of the frame (sky / horizon)
    4. boxes       connected regions -> merge fragments within `merge_px` -> drop regions under `min_area`
    5. grow        optional (grow < 1): extend each box into connected pixels above grow * T,
                   so it covers the whole object instead of just its hottest core
T is not hand-picked: calibrate() chooses it from object-free frames so that only `fpr` (default 5%)
of them produce any box. Recalibrate whenever the model or the camera changes.

Optional adaptive threshold (AdaptiveThreshold) for a live video stream: T follows the terrain, set from
the last `window` frames as median + k * MAD of their critical thresholds. A fixed T calibrated on one
MADMAX drive gave 17.6% / 0.4% false alarms on another; the adaptive one held 4.0% / 6.4% (target 5%).

Works on any anomaly map: a 2D float numpy array (H, W), higher = more anomalous.
NOTE: anomaly_detector.py already applies a 9x9 blur, so pass smooth_k=1 for its maps
(pipeline.py does this for you).

Each detection is a dict:
    box      (x0, y0, x1, y1)   pixels; x1, y1 are one past the last pixel
    center   (cx, cy)           centroid of the detected region
    peak_xy  (x, y)             hottest pixel in the region
    score    float              peak (smoothed) anomaly score in the region
    mean     float              mean score in the region
    area     int                region size in pixels
"""
import cv2
import numpy as np


def smooth(amap, k=9):
    """k x k box average (k <= 1: no smoothing)."""
    a = np.asarray(amap, dtype=np.float32)
    return cv2.blur(a, (k, k)) if k and k > 1 else a


def ground_mask(shape, horizon_frac=0.0):
    """Bool (H, W) mask of pixels to search. Ignores the top `horizon_frac` of the frame (0 = whole frame)."""
    g = np.ones(shape[:2], bool)
    g[: int(round(horizon_frac * shape[0])), :] = False
    return g


def _label(m, merge_px):
    """Connected components after a merge_px dilation (pieces a few px apart count as one region)."""
    m = m.astype(np.uint8)
    src = cv2.dilate(m, np.ones((merge_px, merge_px), np.uint8)) if merge_px > 1 else m
    return cv2.connectedComponents(src, connectivity=8)


def _det(reg, score_map):
    ys, xs = np.nonzero(reg)
    vals = score_map[ys, xs]
    j = int(vals.argmax())
    return dict(box=(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),
                center=(float(xs.mean()), float(ys.mean())),
                peak_xy=(int(xs[j]), int(ys[j])),
                score=float(vals[j]), mean=float(vals.mean()), area=int(reg.sum()))


def boxes_from_mask(mask, score_map, min_area=30, merge_px=8, max_dets=10, low=None, max_grow=8.0,
                    return_regions=False):
    """
    Connected regions of `mask` -> detections, sorted by peak score (highest first).
    low: optional bool mask of weaker pixels (score > grow * T). Each kept region grows into the weaker
         pixels connected to it, so the box covers the whole object, not just its hottest core.
         Growing never creates a detection (only kept regions grow; regions that touch merge),
         so the false-alarm rate from calibrate() still holds.
    max_grow: if a region would grow to more than max_grow x its size, it is bleeding into the terrain;
         keep it ungrown.
    """
    n, lab = _label(mask, merge_px)
    seeds = np.zeros(mask.shape, bool)
    regions = []
    for i in range(1, n):
        reg = (lab == i) & mask                      # measure only the real (undilated) pixels
        if reg.sum() >= min_area:
            regions.append(reg)
            seeds |= reg
    if low is not None and regions:
        grown_src = low | seeds
        n2, lab2 = _label(grown_src, merge_px)
        regions = []
        for i in np.unique(lab2[seeds]):
            comp = lab2 == i
            seed_part = comp & seeds
            grown = comp & grown_src
            regions.append(grown if grown.sum() <= max_grow * seed_part.sum() else seed_part)
    dets = [(_det(r, score_map), r) for r in regions]
    dets.sort(key=lambda dr: -dr[0]["score"])
    dets = dets[:max_dets]
    if return_regions:
        return [d for d, _ in dets], [r for _, r in dets]
    return [d for d, _ in dets]


def _rescale(dets, mask, out_size):
    """Scale boxes/points to `out_size` (H, W), e.g. native camera resolution; resize the mask to match."""
    sy, sx = out_size[0] / mask.shape[0], out_size[1] / mask.shape[1]
    for d in dets:
        x0, y0, x1, y1 = d["box"]
        d["box"] = (int(x0 * sx), int(y0 * sy), int(np.ceil(x1 * sx)), int(np.ceil(y1 * sy)))
        d["center"] = (d["center"][0] * sx, d["center"][1] * sy)
        d["peak_xy"] = (int(d["peak_xy"][0] * sx), int(d["peak_xy"][1] * sy))
        d["area"] = int(round(d["area"] * sx * sy))
    mask = cv2.resize(mask.astype(np.uint8), (out_size[1], out_size[0]), interpolation=cv2.INTER_NEAREST) > 0
    return dets, mask


def detect_objects(amap, thr, ground=None, smooth_k=9, min_area=30, merge_px=8, max_dets=10, out_size=None,
                   grow=1.0, max_grow=8.0):
    """
    amap: (H, W) float anomaly map. thr: threshold from calibrate().
    ground: optional bool (H, W) search mask, same shape as amap.
    out_size: optional (H, W) to return boxes AND mask in another resolution (e.g. the camera's).
    grow: < 1 turns on region growing: each detection extends into connected pixels above grow * thr
          (e.g. 0.85). 1.0 = off. Does not change which frames get a box, so no recalibration needed.
    Returns (dets, mask). With grow < 1, mask is the union of the grown detections.
    min_area / merge_px are in amap pixels and must match calibration.
    """
    s = smooth(amap, smooth_k)
    mask = s > thr
    if ground is not None:
        mask &= ground
    if grow < 1.0:
        low = s > grow * thr
        if ground is not None:
            low &= ground
        dets, regs = boxes_from_mask(mask, s, min_area, merge_px, max_dets, low, max_grow, return_regions=True)
        mask = np.zeros_like(mask)
        for r in regs:
            mask |= r
    else:
        dets = boxes_from_mask(mask, s, min_area, merge_px, max_dets)
    if out_size is not None and tuple(out_size) != mask.shape:
        dets, mask = _rescale(dets, mask, out_size)
    return dets, mask


def calibrate(clean_maps, fpr=0.05, ground=None, smooth_k=9, min_area=30, merge_px=8, iters=30):
    """
    Pick T from object-free maps so that about `fpr` of them produce at least one box.
    Runs the full pipeline (threshold + area filter + merging) at each candidate T, so the false-alarm
    rate holds for real boxes, not single pixels. Bisection: false alarms only go down as T goes up.
    Use the SAME ground / smooth_k / min_area / merge_px later in detect_objects().
    """
    sm = [smooth(m, smooth_k) for m in clean_maps]
    lo = 0.0
    hi = max(float(s[ground].max() if ground is not None else s.max()) for s in sm) + 1e-6

    def fp_rate(t):
        hits = 0
        for s in sm:
            mask = s > t
            if ground is not None:
                mask &= ground
            hits += bool(boxes_from_mask(mask, s, min_area, merge_px, max_dets=1))
        return hits / len(sm)

    for _ in range(iters):                       # smallest T with fp_rate <= fpr
        mid = (lo + hi) / 2
        if fp_rate(mid) <= fpr:
            hi = mid
        else:
            lo = mid
    return float(hi)


def _has_box(s, thr, ground, min_area, merge_px):
    """Fast check: would detect_objects() return at least one box at this threshold?"""
    mask = s > thr
    if ground is not None:
        mask &= ground
    if mask.sum() < min_area:
        return False
    n, lab = _label(mask, merge_px)
    return bool((np.bincount(lab[mask], minlength=n)[1:] >= min_area).any())


def critical_threshold(amap, ground=None, smooth_k=9, min_area=30, merge_px=8, iters=12):
    """
    Highest threshold at which this map would still produce a box (0 if it never would).
    One number per frame that summarizes how "busy" the frame looks to the detector.
    """
    s = smooth(amap, smooth_k)
    hi = float(s[ground].max() if ground is not None else s.max()) + 1e-6
    lo = 0.0
    if not _has_box(s, lo, ground, min_area, merge_px):
        return 0.0
    for _ in range(iters):
        mid = (lo + hi) / 2
        if _has_box(s, mid, ground, min_area, merge_px):
            lo = mid
        else:
            hi = mid
    return lo


class AdaptiveThreshold:
    """
    Threshold that follows the terrain on a live stream (one instance per camera).
        T_t = median(c) + k * MAD(c)   over the critical thresholds c of the previous `window` frames
    Until `window` frames have been seen it returns `base_thr` (the fixed, calibrated T).
    Use:  thr = at.threshold();  dets, mask = detect_objects(amap, thr, ...);  at.update(amap)
    k = 2.25 was tuned on MADMAX drives D-3 / D-4 (2.38 and 2.14) with min_area 250, merge_px 8.
    The median/MAD make it robust to a few frames with objects in the history.
    """

    def __init__(self, base_thr, window=50, k=2.25, ground=None, smooth_k=9, min_area=30, merge_px=8):
        self.base_thr, self.window, self.k = float(base_thr), int(window), float(k)
        self.kw = dict(ground=ground, smooth_k=smooth_k, min_area=min_area, merge_px=merge_px)
        self.hist = []

    def threshold(self):
        if len(self.hist) < self.window:
            return self.base_thr
        h = np.asarray(self.hist[-self.window:])
        med = float(np.median(h))
        return med + self.k * (1.4826 * float(np.median(np.abs(h - med))) + 1e-6)

    def update(self, amap):
        self.hist.append(critical_threshold(amap, **self.kw))
        del self.hist[:-self.window]

    def reset(self):
        """Call when the stream restarts or the rover jumps to a new place."""
        self.hist = []


def draw(img_rgb_uint8, dets, color=(255, 40, 40)):
    """Draw boxes, peak points and scores on an RGB uint8 image (same resolution as the boxes)."""
    out = np.ascontiguousarray(img_rgb_uint8).copy()
    t = max(2, out.shape[1] // 500)
    for d in dets:
        x0, y0, x1, y1 = d["box"]
        cv2.rectangle(out, (x0, y0), (x1, y1), color, t)
        cv2.circle(out, d["peak_xy"], 2 * t, (255, 255, 0), -1)
        cv2.putText(out, f"{d['score']:.2f}", (x0, max(14, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4 * t, color, max(1, t // 2))
    return out
