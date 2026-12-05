"""
This python file implements a bucket based LK optical flow method with RANSAC homographies between frames for global motion compensation and CLAHE filtering for minimizing wash out effects of desert terrain.

To be implemented in an async manner, autoencoder gives us regions of interest, the CatchUpHomographyTracker keeps track of the frames through classical CV techniques
"""
from typing import List, Optional, Tuple
import cv2
import numpy as np
from collections import deque # For buffer

Box = Tuple[int, int, int, int] # (x_off, y_off, W, H) 

class CatchUpHomographyTracker:
    """
    30 FPS tracker. Assuming autonecoder runs every 6 fps.
    2 key exposed functions:

    1) update : Updates frame with the new bounding boxes
    2) synchronize : synchronizes the autonencoder outputs with the Tracker's inputs
    """
   
    def __init__(
        self,
        scale : float = 1.0, # How much downsampling to do #eg 768X576 -> 384X288 at 0.5
        horizon_ratio : float = 0.25, # How much of the camera feed is sky/distant hills, invalidate those pixels
        grid_shape : Tuple[int, int] = (4, 4),  # Controls grid over which we perform corner detection (used in homography computation) - What features to track in LK
        max_corners_per_cell : int = 12,
        quality_level : float = 0.01, # CV default all corners below this thresh are rejected.
        min_distance : int = 3, # Between corners
        lk_win_size : Tuple[int, int] = float(25, 25), # Window over which to compute flow
        lk_max_level : int = 4, # Image pyramids of downsampling for large motion
        fb_thresh : float = 1.5, # Forward backward error thresh in px
        ransac_thresh : float = 3, # Must have at least 3 points between the 2 images
        min_inliers : int = 12,
        history_len : int = 15, # How big is our buffer
    ):
        self.scale = scale
        self.horizon_ratio = horizon_ratio
        self.grid_rows, self.grid_cols = grid_shape
        self.max_corners_per_cell = max_corners_per_cell
        self.quality_level = quality_level
        self.min_distance = min_distance
        self.fb_thresh = fb_thresh
        self.ransac_thresh = ransac_thresh
        self.min_inliers = min_inliers

        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)) # clipLimit controls cap of contrast amplification - high values = more amplification, tileGridSize is how many tiles image divided into
        self.lk_params = dict(
            winSize = lk_win_size,
            maxLevel = lk_max_level,
            criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, 0.03), # Stop as soon as either max count is met or min epsilon is met. At most 20 iterations are run per pyramid in LK, stop early as soon as estimated pos update is less than 0.03 pixels
        )


        # Scaling matrices for converting back to full scale resolution
        inv_s = 1.0 / self.scale
        self._S = np.diag([inv_s, inv_s, 1.0]) # If inv_s = 2 then self._S = [[2.0, 0, 0], [0, 2.0, 0], [0, 0, 1.0]] 2D array
        self._S_inv = np.diag([self.scale, self.scale, 1.0])

        # Internal state
        self.prev_gray : Optional[np.ndarray] = None
        self.frame_shape : Optional[Tuple[int, int]] = None # (H,W) full size
        self.h_history : deque = deque(maxlen=history_len) # [(frame_id, H_prev_to_curr)]

        self.initialized : bool = False # Not init yet
        self.boxes : List[Box] = []
        self.mask : Optional[np.ndarray] = None


    def _preprocess_frame(self, frame : np.ndarray) -> np.ndarray:
        "Convert to grayscale, downsample, and apply CLAHE"
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if self.scale != 1.0:
            gray = cv2.resize(gray, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        return self.clahe.apply(gray)

    def _extract_grid_points(self, gray : np.ndarray) -> Optional[np.ndarray]:
        "Extract evenly distributed Shi-Tomasi corners (upgraded from Harris) across ground plane ROI"
        h, w = gray.shape
        y_start = int(h*self.horizon_ratio)
        cell_h = (h - y_start) // self.grid_rows
        cell_w = w // self.grid_cols

        pts_list = []
        for r in range(self.grid_rows):
            y0 = y_start + r*cell_h
            y1 = h if r == self.grid_rows - 1 else y0 + cell_h
            for c in range(self.grid_cols):
                x0 = c * cell_w
                x1 = w if c == self.grid_cols - 1 else x0 + cell_w
                cell = gray[y0:y1, x0:x1]
                pts = cv2.goodFeaturesToTrack(
                    cell, 
                    maxCorners=self.max_corners_per_cell,
                    qualityLevel=self.quality_level,
                    minDistance=self.min_distance
                )

                if pts is not None:
                    # Shift local coordinates back to global coords
                    pts[:,0,0] += x0 
                    pts[:,0,1] += y0
                    pts_list.append(pts)
        if not pts_list:
            return None
        return np.vstack(pts_list).astype(np.float32)

    def _estimate_homography(self, prev_gray : np.ndarray, curr_gray : np.ndarray) -> np.ndarray:
        "Estimate full-res homography prev -> curr with guardrails"
        p0 = self._extract_grid_points(prev_gray)
        if p0 is None or len(p0) < self.min_inliers:
            return np.eye(3, dtype=np.float64) # If no features detected then can't do anything

        # Forward, backward pyramidal Lucas Kanade
        p1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, p0, None, **self.lk_params)
        p0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, p1, None, **self.lk_params)

        fb_err = np.linalg.norm(p0 - p0_back, axis=2).ravel() # Calculate norm along all the dx, dy pairings then collapse into a 1D array
        valid = (st_fwd.ravel() == 1) & (st_bwd.ravel() == 1) & (fb_err < self.fb_thresh) # Mask over all the points where the error is less than threshold, these are valid points for homography computation

        if int(valid.sum()) < self.min_inliers:
            return np.eye(3, dtype=np.float64)

        pts0 = p0[valid]
        pts1 = p1[valid]

        H_small, inliers = cv2.findHomography(pts0, pts1, cv2.RANSAC, self.ransac_thresh)

        # Guardrail 1: enough RANSAC inliers and valid normalization

        if (
            H_small is None
            or inliers is None
            or int(inliers.sum()) < self.min_inliers
            or abs(H_small[2,2]) < 1e-6
        ):
            return np.eye(3, dtype=np.float64)

        H_small = H_small / H_small[2,2] # Lock bottom right entry to 1.0 - this is defensive, if later decide to write a custom Homography solver


        # Guardrail 2: reject degenerate/exploding warps in working resolution
        det = np.linalg.det(H_small[:2, :2]) # scales by k^2
        extreme_frame_dissimilarity = not (0.7 <= det <= 1.4)
        extreme_horizontal_distortion = (abs(H_small[2,0]) >= 0.002)
        extreme_vertical_distortion = (abs(H_small[2,1]) >= 0.002)

        if extreme_frame_dissimilarity or extreme_horizontal_distortion or extreme_vertical_distortion: 
            return np.eye(3, dtype=np.float64)

        # Lift back to full res coords
        return self._S @ H_small @ self._S_inv


    @staticmethod
    def _warp_boxes(boxes: List[Box], H: np.ndarray, frame_shape: Tuple[int, int]) -> List[Box]:
        "Project each (x,y,w,h) through H and clamp to image bounds"
        if not boxes:
            return []

        img_h, img_w = frame_shape
        warped: List[Box] = []
        for x,y,w,h in boxes:
            corners = np.array(
                [[[x,y]], [[x + w, y]], [[x + w, y + h]], [[x, y + h]]],
                dtype=np.float32,
            ) # Build like this cause cv2 expects a middle dim which doesn't really exist in python
            dst = cv2.perspectiveTransform(corners, H).reshape(-1, 2) # Warp corners through homography. Let numpy infer rows we want 2 cols tho x,y
            xmin = int(np.clip(np.floor(dst[:, 0].min()), 0, img_w - 1))
            ymin = int(np.clip(np.floor(dst[:, 1].min()), 0, img_h - 1))
            xmax = int(np.clip(np.floor(dst[:, 0].max()), 0, img_w))
            ymax = int(np.clip(np.floor(dst[:, 1].max()), 0, img_h))

            if (xmax - xmin) >= 4 and (ymax - ymin) >= 4: # We have 1 box at the very least
                warped.append((xmin, ymin, xmax - xmin, ymax - ymin))

        return warped

    @staticmethod
    def _warp_mask(mask : Optional[np.ndarray], H : np.ndarray, frame_shape: Tuple[int, int]) -> Optional[np.ndarray]:
        "Warp binary per pixel anomaly mask through H"
        if mask is None:
            return None
        img_h, img_w = frame_shape
        return cv2.warpPerspective(mask, H, (img_w, img_h), flags=cv2.INTER_NEAREST)

    def update(self, frame: np.ndarray, frame_id : int) -> Tuple[List[Box], Optional[np.ndarray]]:
        """
        Call on every camera frame.
        Returns (tracked_boxes, tracked_mask). Empty until first synchronize() call
        """
        self.frame_shape = frame.shape[:2]
        curr_gray = self._preprocess_frame(frame=frame)

        if self.prev_gray is None:
            self.prev_gray = curr_gray
            return self.boxes, self.mask

        H = self._estimate_homography(self.prev_gray, curr_gray)
        self.h_history.append((frame_id, H))
        self.prev_gray = curr_gray

        if self.initialized:
            self.boxes = self._warp_boxes(self.boxes, H, self.frame_shape)
            self.mask = self._warp_mask(self.mask, H, self.frame_shape)

        return self.boxes, self.mask

    def synchronize(
        self,
        det_frame_id : int,
        boxes : List[Box],
        mask : Optional[np.ndarray] = None,
    ) -> Tuple[List[Box], Optional[np.ndarray]]:
        """
        Call whenever async GPU autoencoder finishes processing anomaly maps and 'det_frame_id'.
        Chains cached homographies from (det_frame_id -> current_frame) and resets state
        """
        if self.frame_shape is None:
            return [], None

        # Chain H catchup = H_now @ ... @ H_{det + 2} H_{det + 1}
        H_catchup = np.eye(3, dtype=np.float64)
        for fid, H in self.h_history:
            if fid > det_frame_id:
                H_catchup = H @ H_catchup

        self.boxes = self._warp_boxes(boxes, H_catchup, self.frame_shape)
        self.mask = self._warp_mask(mask, H_catchup, self.frame_shape)
        self.initialized = True
        return self.boxes, self.mask
        