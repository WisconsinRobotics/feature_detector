# External imports
import os
import time
from collections import deque
from typing import List, Tuple, Optional
from pathlib import Path
import cv2 # Reading and writing the video feed
import numpy as np

# Our code
from pipeline import Detector
from CatchUpHomographyTracker import CatchUpHomographyTracker


INPUT_FILE_PATH = "sim_recording.mp4"
OUTPUT_FILE_PATH = "annotated_sim_recording.mp4"
THRESHOLDS_PATH = "thresholds.json"

RENDER_FPS = 30
DETECTOR_FPS = 10 # Run autonecoder + box generator once every 3 frames at 30 FPS (10 FPS)
SIMULATED_AE_DELAY_FRAMES = 0 # Set to 2 or 3 to test how the catch up part works - simulate live feed compute delay
DRAW_MASK_OVERLAY = True # red-tint for the pixel mask
SHOW_PREVIEW = False

BoxXYWH = Tuple[int, int, int, int]

def dets_to_xywh(dets : list) -> List[BoxXYWH]:
    """Convert detections.py dicts (x0, y0, x1, y1) -> tracker (x, y, w, h) tuples."""
    boxes: List[BoxXYWH] = []
    for d in dets:
        x0, y0, x1, y1 = d["box"]
        boxes.append((int(x0), int(y0), int(x1 - x0), int(y1 - y0)))
    return boxes

def draw_tracked(
    frame_bgr : np.ndarray,
    boxes : List[BoxXYWH],
    mask : Optional[np.ndarray] = None,
    is_sync_frame : bool = False,
    frame_id : int = 0
) -> np.ndarray:
    """
    Modeled after detections.draw(), adapted for BGR frames and (x, y, w, h) boxes
    returned by CatchUpHomographyTracker.
    """
    out = np.ascontiguousarray(frame_bgr).copy()
    t = max(2, out.shape[1] // 500)

    color = (60, 220, 60) if is_sync_frame else (40, 80, 255)

    # Optional semi transparent overlay for raw anomaly masks
    if DRAW_MASK_OVERLAY and mask is not None:
        m = mask > 0
        if np.any(m):
            overlay = out.copy()
            overlay[m] = color
            cv2.addWeighted(overlay, 0.3, out, 0.7, 0, out)

    for x, y, w, h in boxes:
        cv2.rectangle(out, (x,y), (x+w, y+h), color, t)


    # Debug:
    status = "SYNC (AE)" if is_sync_frame else "TRACKED (LK+H)"
    label = f"F{frame_id:04d} | {status} | boxes: {len(boxes)}"
    cv2.putText(
        out,
        label,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        max(1, t),
        cv2.LINE_AA,
    )
    return out

def main():
    in_path = Path(INPUT_FILE_PATH)
    out_path = Path(OUTPUT_FILE_PATH)
    assert in_path.exists(), f"Input video was not found at {in_path}"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(in_path))
    assert cap.isOpened(), f"Failed to open video at {in_path}"

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or RENDER_FPS
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Run AE every N frames so detector rate ~= DETECTOR_FPS (10fps) or once every 3 frames at 30 FPS
    detect_stride = max(1, int(round(RENDER_FPS / DETECTOR_FPS)))

    fourcc = cv2.VideoWriter.fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, RENDER_FPS, (width, height))

    assert writer.isOpened(), f"Failed to open output writer {out_path}"

    # Load calibrated detector
    detector = Detector(THRESHOLDS_PATH)

    # Match tracker horizon to calibrated detector horizon
    horizon = detector.cfg.get("horizon", 0.25) # Fallback to 0.25
    tracker = CatchUpHomographyTracker(horizon_ratio=horizon)

    # Queue of (deliver_at_frame_id, source_frame_id, xywh boxes, uint8 mask)
    # Simulate async GPU latency offilne when SIMULATED_AE_DELAY_FRAMES > 0
    pending_ae : deque = deque()

    print(
        f"Processing {in_path.name} ({width}x{height}, src={src_fps:.1f}fps -> out={RENDER_FPS:.1f}fps, "
        f"AE every {detect_stride} frames, sim delay={SIMULATED_AE_DELAY_FRAMES}f)"
    )

    frame_id = 0
    t_start = time.perf_counter()

    try:
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            # 1. Always advance 30 FPS tracker first (records H_{prev -> curr})
            boxes, mask = tracker.update(frame_bgr, frame_id)
            is_sync_frame = False

            # 2. Run Autoencoder + box generator at 10 FPS (every 'detect_stride' frame)
            if frame_id % detect_stride == 0:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                dets, raw_mask = detector(frame_rgb)

                ae_boxes = dets_to_xywh(dets)
                ae_mask = (raw_mask.astype(np.uint8) * 255) if raw_mask is not None else None
                deliver_at = frame_id + SIMULATED_AE_DELAY_FRAMES
                pending_ae.append((deliver_at, frame_id, ae_boxes, ae_mask))

            # 3. Sync any ready autoencoder result ready on this frame (warps forward if delayed)
            while pending_ae and pending_ae[0][0] <= frame_id:
                _, det_frame_id, ae_boxes, ae_mask = pending_ae.popleft()
                boxes, mask = tracker.synchronize(det_frame_id, ae_boxes, ae_mask)
                is_sync_frame = True

            # 4. Render tracked boxes onto 30FPS output video
            vis_bgr = draw_tracked(
                frame_bgr,
                boxes,
                mask=mask,
                is_sync_frame=is_sync_frame,
                frame_id=frame_id
            )
            writer.write(vis_bgr)

            if SHOW_PREVIEW:
                cv2.imshow("CatchUpHomographyTracker", vis_bgr)
                if cv2.waitKey(1) & 0xFF == ord('q'): # Press q to quit preview
                    break

            frame_id += 1
            if frame_id % 60 == 0:
                pct = f"/{total_frames}" if total_frames > 0 else ""
                print(f"  processed {frame_id}{pct} frames...")
    finally:
        cap.release()
        writer.release()
        if SHOW_PREVIEW:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - t_start
    print(f"Done: {frame_id} frames written to {out_path} in {elapsed:.1f}s ({frame_id / max(elapsed, 1e-6):.1f} fps offline)")


if __name__ == "__main__":
    main()