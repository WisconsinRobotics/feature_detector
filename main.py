# External imports
import time
from collections import deque
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

# Our code
import detections as D
from anomaly_detector import anomaly_map
from CatchUpHomographyTracker import CatchUpHomographyTracker

# Paths
INPUT_FILE_PATH = "sim_recording.mp4"
OUTPUT_DIR = "test_outputs_final_wd"
OUT_TRACKED_PATH = f"{OUTPUT_DIR}/annotated_tracked.mp4"
OUT_HEATMAP_PATH = f"{OUTPUT_DIR}/anomaly_heatmap.mp4"
OUT_PIPELINE_PATH = f"{OUTPUT_DIR}/pipeline_raw.mp4"
THRESHOLDS_PATH = "thresholds.json"


# Timing config
RENDER_FPS = 30
DETECTOR_FPS = 10            # Run autoencoder + box generator once every 3 frames at 30 FPS
SIMULATED_AE_DELAY_FRAMES = 4  # Set to 2 or 3 to simulate live GPU compute delay

# --- Geometry & Enhancement ---
HORIZON_RATIO = 0.15           # Ignore top 52% (sky + horizon seam in your sim footage)
MARGIN_TOP = 0.05      # Keep sky open for tall astronauts / ArUco markers
MARGIN_BOTTOM = 0.14   # Crop out rover wheels/chassis at the bottom corners
MARGIN_LEFT = 0.07     # Left camera-mount / chassis bar
MARGIN_RIGHT = 0.10    # Right bar sticks in farther (eyeball-tune per camera
BORDER_MARGIN_X = 0.03         # Ignore outer 4% left/right edges (posts / camera frame)
TEMPORAL_ALPHA = 0.65          # 45% new frame, 55% homography-warped history
BG_KERNEL = (61, 61)           # Local neighborhood size for center-surround background
HORIZ_BG_KERNEL = (151, 3)  # Wide horizontally to kill the horizon band; thin vertically

# --- Dimensionless Z-Score Detection (works across clean sim & noisy desert) ---
Z_THR = 8.0                    # How many standard deviations above local terrain (try 5.0 - 7.0)
GROW = 0.75                    # Grow boxes down to 0.75 * Z_THR so full tool is covered
MAX_GROW = 8.0
MIN_AREA = 60                  # In 576x768 anomaly-map pixels - for object
MERGE_PX = 8
MAX_DETS = 10                  # Final cap even if noise

DRAW_MASK_OVERLAY = True
SHOW_PREVIEW = False

BoxXYWH = Tuple[int, int, int, int]


def dets_to_xywh(dets: list) -> List[BoxXYWH]:
    """Convert detections.py dicts (x0, y0, x1, y1) -> tracker (x, y, w, h) tuples."""
    return [(int(x0), int(y0), int(x1 - x0), int(y1 - y0))
            for x0, y0, x1, y1 in (d["box"] for d in dets)]

def build_roi_mask(shape: Tuple[int, int]) -> np.ndarray:
    h, w = shape[:2]
    mask = np.ones((h, w), dtype=bool)
    mask[: int(round(MARGIN_TOP * h)), :] = False
    mask[h - int(round(MARGIN_BOTTOM * h)) :, :] = False
    mask[:, : int(round(MARGIN_LEFT * w))] = False
    mask[:, w - int(round(MARGIN_RIGHT * w)) :] = False
    return mask

def build_ground_mask(shape: Tuple[int, int], horizon_ratio: float, margin_x: float) -> np.ndarray:
    """Bool (H, W) mask keeping only the ground below horizon and inside side margins."""
    h, w = shape[:2]
    ground_mask = np.ones((h, w), dtype=bool)
    ground_mask[: int(round(horizon_ratio * h)), :] = False
    mx = int(round(margin_x * w))
    if mx > 0:
        ground_mask[:, :mx] = False
        ground_mask[:, w - mx :] = False
    return ground_mask

def get_homography_between(tracker: CatchUpHomographyTracker, from_fid: int, to_fid: int) -> np.ndarray:
    """
    Chain cached inter-frame homographies from `from_fid` -> `to_fid`
    using tracker.h_history = deque([(frame_id, H_prev_to_curr), ...]).
    """
    H_total = np.eye(3, dtype=np.float64)
    for fid, H in tracker.h_history:
        if from_fid < fid <= to_fid:
            H_total = H @ H_total
    return H_total


def scale_homography(H: np.ndarray, src_wh: Tuple[int, int], dst_wh: Tuple[int, int]) -> np.ndarray:
    """Convert homography from full-res video coords (src_wh) to anomaly-map coords (dst_wh)."""
    if src_wh == dst_wh:
        return H
    sx = dst_wh[0] / src_wh[0]
    sy = dst_wh[1] / src_wh[1]
    S = np.diag([sx, sy, 1.0])
    S_inv = np.diag([1.0 / sx, 1.0 / sy, 1.0])
    return S @ H @ S_inv


def clamp_margins(img: np.ndarray) -> np.ndarray:
    """Fill static rover-chassis margins with adjacent valid pixels so they never warp or bleed."""
    out = img.copy()
    h, w = out.shape
    mt = int(round(MARGIN_TOP * h))
    mb = int(round(MARGIN_BOTTOM * h))
    ml = int(round(MARGIN_LEFT * w))
    mr = int(round(MARGIN_RIGHT * w))
    if ml > 0:
        out[:, :ml] = out[:, ml : ml + 1]
    if mr > 0:
        out[:, w - mr :] = out[:, w - mr - 1 : w - mr]
    if mt > 0:
        out[:mt, :] = out[mt : mt + 1, :]
    if mb > 0:
        out[h - mb :, :] = out[h - mb - 1 : h - mb, :]
    return out

def enhance_anomaly_map(
    amap: np.ndarray,
    roi_mask: np.ndarray,
    prev_accum: Optional[np.ndarray] = None,
    H_prev_to_curr: Optional[np.ndarray] = None,
    alpha: float = TEMPORAL_ALPHA,
) -> Tuple[np.ndarray, np.ndarray]:

    clean_curr = clamp_margins(amap.astype(np.float32, copy=False))

    # 1. Temporal homography EMA
    if prev_accum is not None and H_prev_to_curr is not None:
        h, w = clean_curr.shape
        warped_prev = cv2.warpPerspective(
            prev_accum,
            H_prev_to_curr,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=-1.0,
        )
        valid = warped_prev >= 0.0
        accum = np.where(valid, alpha * clean_curr + (1.0 - alpha) * warped_prev, clean_curr)
    else:
        accum = clean_curr


    accum = clamp_margins(accum)

    # 2. Combined 2D local + 1D horizontal background subtraction (kills both terrain glow & horizon)
    local_bg = cv2.GaussianBlur(accum, BG_KERNEL, 0)
    horiz_bg = cv2.GaussianBlur(accum, HORIZ_BG_KERNEL, 0)
    diff = accum - np.maximum(local_bg, horiz_bg)

    # 3. Robust ROI-only Z-score (median + MAD)
    vals = diff[roi_mask]
    med = float(np.median(vals))
    mad = 1.4826 * float(np.median(np.abs(vals - med))) + 1e-4
    z_map = np.maximum((diff - med) / mad, 0.0)

    return z_map, accum


def render_heatmap_bgr(
    z_map: np.ndarray,
    ground: np.ndarray,
    size_wh: Tuple[int, int],
    z_thr: float,
    frame_id: int,
    source_fid: int,
) -> np.ndarray:
    """Render enhanced Z-score heatmap (masked to ground) with Inferno colormap."""
    vis_z = np.where(ground, z_map, 0.0)
    max_z = float(vis_z.max())
    vmax = max(max_z, z_thr * 1.5, 1.0)
    u8 = (np.clip(vis_z / vmax, 0.0, 1.0) * 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
    if (heat_bgr.shape[1], heat_bgr.shape[0]) != size_wh:
        heat_bgr = cv2.resize(heat_bgr, size_wh, interpolation=cv2.INTER_LINEAR)

    label = f"F{frame_id:04d} | Z-MAP (src F{source_fid:04d}) | maxZ={max_z:.1f} thr={z_thr:.1f}"
    cv2.putText(
        heat_bgr, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA
    )
    return heat_bgr


def draw_pipeline_raw(
    frame_bgr: np.ndarray,
    dets: list,
    raw_mask: Optional[np.ndarray],
    frame_id: int,
    source_fid: int,
) -> np.ndarray:
    """Render raw Z-score detections.py boxes, peaks, scores, and mask directly onto the frame."""
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    vis_rgb = D.draw(frame_rgb, dets, color=(255, 40, 40))
    out = cv2.cvtColor(vis_rgb, cv2.COLOR_RGB2BGR)

    if DRAW_MASK_OVERLAY and raw_mask is not None and np.any(raw_mask):
        overlay = out.copy()
        overlay[raw_mask] = (40, 40, 255)
        cv2.addWeighted(overlay, 0.3, out, 0.7, 0, out)

    status = "FRESH AE" if frame_id == source_fid else f"HELD (from F{source_fid:04d})"
    label = f"F{frame_id:04d} | PIPELINE ONLY ({status}) | boxes: {len(dets)}"
    cv2.putText(
        out, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 220, 255), 2, cv2.LINE_AA
    )
    return out


def draw_tracked(
    frame_bgr: np.ndarray,
    boxes: List[BoxXYWH],
    mask: Optional[np.ndarray] = None,
    is_sync_frame: bool = False,
    frame_id: int = 0,
) -> np.ndarray:
    """Render CatchUpHomographyTracker boxes and warped mask onto a BGR frame."""
    out = np.ascontiguousarray(frame_bgr).copy()
    t = max(2, out.shape[1] // 500)
    color = (40, 80, 255)

    # if DRAW_MASK_OVERLAY and mask is not None:
    #     m = mask > 0
    #     if np.any(m):
    #         overlay = out.copy()
    #         overlay[m] = color
    #         cv2.addWeighted(overlay, 0.3, out, 0.7, 0, out)

    for x, y, w, h in boxes:
        cv2.rectangle(out, (x, y), (x + w, y + h), color, t)

    status = "SYNC (AE)" if is_sync_frame else "TRACKED (LK+H)"
    label = f"F{frame_id:04d} | {status} | boxes: {len(boxes)}"
    cv2.putText(
        out, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, max(1, t), cv2.LINE_AA
    )
    return out


def main():
    in_path = Path(INPUT_FILE_PATH)
    assert in_path.exists(), f"Input video was not found at {in_path}"
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(in_path))
    assert cap.isOpened(), f"Failed to open video at {in_path}"

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or RENDER_FPS
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    detect_stride = max(1, int(round(RENDER_FPS / DETECTOR_FPS)))
    fourcc = cv2.VideoWriter.fourcc(*"mp4v")

    writer_tracked = cv2.VideoWriter(OUT_TRACKED_PATH, fourcc, RENDER_FPS, (width, height))
    writer_heatmap = cv2.VideoWriter(OUT_HEATMAP_PATH, fourcc, RENDER_FPS, (width, height))
    writer_pipeline = cv2.VideoWriter(OUT_PIPELINE_PATH, fourcc, RENDER_FPS, (width, height))
    assert writer_tracked.isOpened(), f"Failed to open {OUT_TRACKED_PATH}"
    assert writer_heatmap.isOpened(), f"Failed to open {OUT_HEATMAP_PATH}"
    assert writer_pipeline.isOpened(), f"Failed to open {OUT_PIPELINE_PATH}"

    tracker = CatchUpHomographyTracker(horizon_ratio=HORIZON_RATIO)
    pending_ae: deque = deque()

    # Temporal accumulation & visualization state
    ground: Optional[np.ndarray] = None
    prev_accum: Optional[np.ndarray] = None
    last_ae_fid: Optional[int] = None
    last_z_map: Optional[np.ndarray] = None
    last_dets: list = []
    last_raw_mask: Optional[np.ndarray] = None

    print(
        f"Processing {in_path.name} ({width}x{height}, src={src_fps:.1f}fps -> out={RENDER_FPS:.1f}fps, "
        f"AE every {detect_stride} frames, horizon={HORIZON_RATIO}, Z_THR={Z_THR})"
    )

    frame_id = 0
    t_start = time.perf_counter()

    try:
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            # 1. Advance 30 FPS tracker first (records H_{prev -> curr} in tracker.h_history)
            boxes, mask = tracker.update(frame_bgr, frame_id)
            is_sync_frame = False

            # 2. Run autoencoder + enhancement + box generator every `detect_stride` frames
            if frame_id % detect_stride == 0:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                px_l = int(round(0.035 * width))   # just wide enough to cover the physical left pillar
                px_r = int(round(0.045 * width))   # just wide enough to cover the physical right pillar
                frame_rgb_clean = frame_rgb.copy()
                if px_l > 0:
                    frame_rgb_clean[:, :px_l] = frame_rgb_clean[:, px_l : px_l + 1]
                if px_r > 0:
                    frame_rgb_clean[:, width - px_r :] = frame_rgb_clean[:, width - px_r - 1 : width - px_r]
                
                amap = anomaly_map(frame_rgb_clean, full_res=False)

                if ground is None or ground.shape != amap.shape:
                    ground = build_roi_mask(amap.shape)

                # Chain homographies from previous keyframe -> current keyframe, scaled to amap size
                H_map = None
                if last_ae_fid is not None:
                    H_full = get_homography_between(tracker, last_ae_fid, frame_id)
                    H_map = scale_homography(H_full, (width, height), (amap.shape[1], amap.shape[0]))

                z_map, prev_accum = enhance_anomaly_map(
                    amap, ground, prev_accum=prev_accum, H_prev_to_curr=H_map
                )

                dets, raw_mask = D.detect_objects(
                    z_map,
                    Z_THR,
                    ground=ground,
                    smooth_k=1,
                    min_area=MIN_AREA,
                    merge_px=MERGE_PX,
                    max_dets=MAX_DETS,
                    out_size=frame_rgb.shape[:2],
                    grow=GROW,
                    max_grow=MAX_GROW,
                )

                last_z_map = z_map
                last_dets = dets
                last_raw_mask = raw_mask
                last_ae_fid = frame_id

                ae_boxes = dets_to_xywh(dets)
                ae_mask = (raw_mask.astype(np.uint8) * 255) if raw_mask is not None else None
                pending_ae.append((frame_id + SIMULATED_AE_DELAY_FRAMES, frame_id, ae_boxes, ae_mask))

            # 3. Sync ready detections into the tracker
            while pending_ae and pending_ae[0][0] <= frame_id:
                _, det_frame_id, ae_boxes, ae_mask = pending_ae.popleft()
                boxes, mask = tracker.synchronize(det_frame_id, ae_boxes, ae_mask)
                is_sync_frame = True

            # 4. Write all 3 video streams
            vis_tracked = draw_tracked(
                frame_bgr, boxes, mask=mask, is_sync_frame=is_sync_frame, frame_id=frame_id
            )
            vis_heatmap = (
                render_heatmap_bgr(last_z_map, ground, (width, height), Z_THR, frame_id, last_ae_fid)
                if last_z_map is not None and ground is not None and last_ae_fid is not None
                else np.zeros_like(frame_bgr)
            )
            vis_pipeline = draw_pipeline_raw(
                frame_bgr, last_dets, last_raw_mask, frame_id, last_ae_fid or 0
            )

            writer_tracked.write(vis_tracked)
            writer_heatmap.write(vis_heatmap)
            writer_pipeline.write(vis_pipeline)

            if SHOW_PREVIEW:
                cv2.imshow("1: Tracked", vis_tracked)
                cv2.imshow("2: Enhanced Z-Map", vis_heatmap)
                cv2.imshow("3: Pipeline Raw", vis_pipeline)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_id += 1
            if frame_id % 60 == 0:
                pct = f"/{total_frames}" if total_frames > 0 else ""
                print(f"  processed {frame_id}{pct} frames...")
    finally:
        cap.release()
        writer_tracked.release()
        writer_heatmap.release()
        writer_pipeline.release()
        if SHOW_PREVIEW:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - t_start
    print(
        f"Done: {frame_id} frames written to {OUTPUT_DIR}/ in {elapsed:.1f}s "
        f"({frame_id / max(elapsed, 1e-6):.1f} fps offline)"
    )


if __name__ == "__main__":
    main()