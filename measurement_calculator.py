# measurement_calculator.py
import numpy as np
from typing import Dict, Any
from models import DetectionResult, Measurement3D, CameraView
from config import PipelineConfig


class MeasurementCalculator:
    """Calculates 3D measurements from 2D detections"""

    def __init__(self, config: PipelineConfig):
        self.config = config
        
        
        
    def _estimate_lwh_from_mask_and_depth(self, mask, depth_map, camera_view, resolution, fov):
        """
        Build real 3D bounding box from SAM mask + depth.
        Returns: (L, W, H), center_xyz
        """

        if depth_map is None or mask is None:
            return None, None

        H, W = depth_map.shape
        fx = fy = (resolution[0] / 2) / np.tan(fov / 2)
        cx, cy = resolution[0] / 2, resolution[1] / 2

        cam_pos = camera_view.position.astype(float)
        cam_target = camera_view.target.astype(float)

        forward = cam_target - cam_pos
        forward = forward / np.linalg.norm(forward)

        up = np.array([0, 0, 1], dtype=float)
        right = np.cross(forward, up)
        right = right / np.linalg.norm(right)
        up = np.cross(right, forward)

        ys, xs = np.where(mask > 0)
        if len(xs) < 80:
            return None, None

        pts = []

        for x, y in zip(xs[::3], ys[::3]):   # subsample for speed
            z = depth_map[y, x]
            if z <= 0:
                continue

            X = (x - cx) * z / fx
            Y = (y - cy) * z / fy

            world = cam_pos + forward*z + right*X + up*Y
            pts.append(world)

        if len(pts) < 30:
            return None, None

        pts = np.array(pts)

        min_pt = pts.min(axis=0)
        max_pt = pts.max(axis=0)

        size = max_pt - min_pt
        center = (min_pt + max_pt) / 2

        L = float(abs(size[0]))
        W = float(abs(size[1]))
        H = float(abs(size[2]))

        return (round(L,3), round(W,3), round(H,3)), tuple(round(float(c),3) for c in center)


    def estimate_3d_measurements(self,
                                 detection: DetectionResult,
                                 camera_view: CameraView,
                                 rendered_image: Dict[str, Any]) -> Measurement3D:
        """Estimate 3D position and dimensions for a detection"""

        bbox = detection.bbox
        bbox_width = bbox[2] - bbox[0]
        bbox_height = bbox[3] - bbox[1]

        # ✅ FIX: dict access
        depth_map = rendered_image.get("depth_map", None)
        resolution = rendered_image.get("resolution", None)

        # Get depth information
        object_depth = self._get_object_depth(bbox, depth_map, resolution)

        # Calculate distance to object
        distance_to_object = self._calculate_distance(
            object_depth, camera_view.position, camera_view.target
        )

        mask = rendered_image.get("mask", None)

        # -------- REAL 3D LWH FROM DEPTH + MASK --------
        lwh, center_3d = self._estimate_lwh_from_mask_and_depth(
            mask,
            depth_map,
            camera_view,
            resolution,
            self.config.camera.fov
        )

        if lwh is not None:
            length_m, width_m, height_m = lwh
            dimensions_m = (length_m, width_m, height_m)
            position_m = center_3d
            distance_to_object = float(np.linalg.norm(np.array(center_3d) - camera_view.position))

        else:
            # -------- FALLBACK (old method) --------
            dimensions_m = self._calculate_dimensions_meters(
                bbox_width, bbox_height, distance_to_object,
                resolution, self.config.camera.fov
            )

            position_m = self._calculate_3d_position(
                bbox, distance_to_object, camera_view,
                resolution, self.config.camera.fov
            )


        # Convert to imperial
        dimensions_ft = tuple(d * self.config.measurement.meters_to_feet for d in dimensions_m)
        position_ft = tuple(p * self.config.measurement.meters_to_feet for p in position_m)

        return Measurement3D(
            width_m=dimensions_m[0],
            height_m=dimensions_m[1],
            depth_m=dimensions_m[2],
            width_ft=dimensions_ft[0],
            height_ft=dimensions_ft[1],
            depth_ft=dimensions_ft[2],
            position_m=position_m,
            position_ft=position_ft,
            distance_from_camera_m=distance_to_object,
            distance_from_camera_ft=distance_to_object * self.config.measurement.meters_to_feet,
            bbox_pixels=(bbox_width, bbox_height),
            coverage=(bbox_width * bbox_height) /
                     (resolution[0] * resolution[1])
        )

    def _get_object_depth(self, bbox: tuple, depth_map: np.ndarray,
                          resolution: tuple) -> float:

        if depth_map is None:
            return None

        bbox_center_x = int((bbox[0] + bbox[2]) / 2)
        bbox_center_y = int((bbox[1] + bbox[3]) / 2)

        cx1 = max(0, bbox_center_x - 10)
        cx2 = min(depth_map.shape[1], bbox_center_x + 10)
        cy1 = max(0, bbox_center_y - 10)
        cy2 = min(depth_map.shape[0], bbox_center_y + 10)

        depth_samples = depth_map[cy1:cy2, cx1:cx2]
        valid_depths = depth_samples[depth_samples > 0]

        return float(np.median(valid_depths)) if len(valid_depths) > 0 else None

    def _calculate_distance(self, object_depth: float,
                            camera_pos: np.ndarray,
                            look_at: np.ndarray) -> float:

        if object_depth is not None and object_depth > 0:
            return float(object_depth)

        view_direction = look_at - camera_pos
        return float(np.linalg.norm(view_direction))

    def _calculate_dimensions_meters(self, bbox_width: int, bbox_height: int,
                                  distance: float, resolution: tuple,
                                  fov: float) -> tuple:
        """
        ⚠️ FALLBACK ONLY
        Approximate size from bbox + FOV when real depth/mask is unavailable.
        """

        aspect_ratio = resolution[0] / resolution[1]

        image_height_at_distance = 2 * distance * np.tan(fov / 2)
        image_width_at_distance = image_height_at_distance * aspect_ratio

        meters_per_pixel_width = image_width_at_distance / resolution[0]
        meters_per_pixel_height = image_height_at_distance / resolution[1]

        width_m = bbox_width * meters_per_pixel_width
        height_m = bbox_height * meters_per_pixel_height

        # ⚠️ fake depth (fallback only)
        depth_m = width_m * self.config.measurement.depth_to_width_ratio

        return (round(width_m, 3), round(height_m, 3), round(depth_m, 3))

    def _calculate_3d_position(self, bbox: tuple, distance: float,
                               camera_view: CameraView, resolution: tuple,
                               fov: float) -> tuple:

        bbox_center_x = (bbox[0] + bbox[2]) / 2
        bbox_center_y = (bbox[1] + bbox[3]) / 2

        ndc_x = (bbox_center_x / resolution[0]) * 2 - 1
        ndc_y = 1 - (bbox_center_y / resolution[1]) * 2

        view_direction = camera_view.target - camera_view.position
        view_direction = view_direction / np.linalg.norm(view_direction)

        up = np.array([0, 0, 1], dtype=float)
        right = np.cross(view_direction, up)
        right = right / np.linalg.norm(right)
        up = np.cross(right, view_direction)

        aspect_ratio = resolution[0] / resolution[1]
        image_height_at_distance = 2 * distance * np.tan(fov / 2)
        image_width_at_distance = image_height_at_distance * aspect_ratio

        horizontal_offset = ndc_x * image_width_at_distance / 2
        vertical_offset = ndc_y * image_height_at_distance / 2

        object_position = (
            camera_view.position +
            view_direction * distance +
            right * horizontal_offset +
            up * vertical_offset
        )

        return tuple(round(float(p), 3) for p in object_position)
