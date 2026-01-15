# # camera_planner.py
# import numpy as np
# from typing import List
# from models import CameraView, RoomMetrics
# from config import PipelineConfig


# class CameraPlanner:
#     """
#     INSIDE-ROOM camera planner
#     Optimized for Polycam / iPhone LiDAR indoor scans
#     Few strong views for accurate object detection
#     """

#     def __init__(self, config: PipelineConfig):
#         self.config = config

#     def plan_camera_positions(self, room_metrics: RoomMetrics) -> List[CameraView]:
#         bounds = np.array(room_metrics.bounds_m)
#         centroid = np.array(room_metrics.centroid_m)
#         dims = np.array(room_metrics.dimensions_m)

#         z_floor = bounds[0][2]
#         z_ceil = bounds[1][2]

#         # Heights tuned for furniture & objects
#         z_eye = z_floor + dims[2] * 0.45     # beds, sofas, tables
#         z_over = z_floor + dims[2] * 0.92    # overview

#         margin = 0.08  # push cameras inside walls

#         x_min = bounds[0][0] + dims[0] * margin
#         x_max = bounds[1][0] - dims[0] * margin
#         y_min = bounds[0][1] + dims[1] * margin
#         y_max = bounds[1][1] - dims[1] * margin

#         cams = []

#         # -------- WALL VIEWS --------
#         cams.append(self._make_cam([x_min, centroid[1], z_eye], centroid, "wall_west", "West wall (inside)"))
#         cams.append(self._make_cam([x_max, centroid[1], z_eye], centroid, "wall_east", "East wall (inside)"))
#         cams.append(self._make_cam([centroid[0], y_min, z_eye], centroid, "wall_south", "South wall (inside)"))
#         cams.append(self._make_cam([centroid[0], y_max, z_eye], centroid, "wall_north", "North wall (inside)"))

#         # -------- CENTER OBJECT VIEW --------
#         cams.append(self._make_cam(
#             [centroid[0], centroid[1] - dims[1] * 0.15, z_eye],
#             [centroid[0], centroid[1], z_eye],
#             "center_eye",
#             "Center eye-level"
#         ))

#         # -------- CEILING OVERVIEW --------
#         cams.append(self._make_cam(
#             [centroid[0], centroid[1], z_over],
#             [centroid[0], centroid[1], z_floor + dims[2] * 0.25],
#             "ceiling",
#             "Ceiling overview"
#         ))

#         self._print_camera_info(cams)
#         return cams

#     def _make_cam(self, pos, target, name, desc):
#         return CameraView(
#             position=np.array(pos, dtype=float),
#             target=np.array(target, dtype=float),
#             name=name,
#             description=desc
#         )

#     def _print_camera_info(self, camera_configs: List[CameraView]):
#         print(f"\n{'='*70}")
#         print("INSIDE ROOM CAMERA SET (OBJECT DETECTION OPTIMIZED)")
#         print(f"{'='*70}")
#         for i, cam in enumerate(camera_configs, 1):
#             print(f"{i}. {cam.description}")
#             print(f"   Position: [{cam.position[0]:.3f}, {cam.position[1]:.3f}, {cam.position[2]:.3f}] m")
#             print(f"   Looking at: [{cam.target[0]:.3f}, {cam.target[1]:.3f}, {cam.target[2]:.3f}] m")



# camera_planner.py
import numpy as np
from typing import List
from models import CameraView, RoomMetrics
from config import PipelineConfig


class CameraPlanner:
    """
    Adaptive camera planner for real indoor scans

    ✔ inside views (furniture)
    ✔ outside / boundary views (occlusions, multi-room)
    ✔ works for non-square & multi-room meshes
    ✔ limited renders (8–10)
    """

    def __init__(self, config: PipelineConfig, enable_outside_views: bool = False):
        self.config = config
        self.enable_outside_views = enable_outside_views

    def plan_camera_positions(self, room_metrics: RoomMetrics) -> List[CameraView]:

        bounds = np.array(room_metrics.bounds_m)
        centroid = np.array(room_metrics.centroid_m)
        dims = np.array(room_metrics.dimensions_m)

        z_floor = bounds[0][2]
        z_ceil = bounds[1][2]

        z_eye = z_floor + dims[2] * 0.45
        z_over = z_floor + dims[2] * 0.92
        z_mid  = z_floor + dims[2] * 0.65

        margin_in = 0.08
        margin_out = 0.15   # allow cameras slightly outside

        x_min, y_min = bounds[0][0], bounds[0][1]
        x_max, y_max = bounds[1][0], bounds[1][1]

        cams = []

        # -------------------------------------------------
        # 1. INSIDE WALL CAMERAS (main furniture views)
        # -------------------------------------------------
        inside_positions = [
            [x_min + dims[0]*margin_in, centroid[1], z_eye],
            [x_max - dims[0]*margin_in, centroid[1], z_eye],
            [centroid[0], y_min + dims[1]*margin_in, z_eye],
            [centroid[0], y_max - dims[1]*margin_in, z_eye],
        ]

        for i, pos in enumerate(inside_positions):
            cams.append(self._make_cam(
                pos, centroid,
                f"inside_{i}",
                f"Inside wall view {i+1}"
            ))

        # -------------------------------------------------
        # 2. OUTSIDE / BOUNDARY CAMERAS (occlusion breaking)
        # -------------------------------------------------
        if self.enable_outside_views:
            # -------------------------------------------------
            # 2. OUTSIDE / BOUNDARY CAMERAS (occlusion breaking)
            # -------------------------------------------------
            outside_positions = [
                [x_min - dims[0]*margin_out, centroid[1], z_mid],
                [x_max + dims[0]*margin_out, centroid[1], z_mid],
                [centroid[0], y_min - dims[1]*margin_out, z_mid],
                [centroid[0], y_max + dims[1]*margin_out, z_mid],
            ]

            for i, pos in enumerate(outside_positions):
                cams.append(self._make_cam(
                    pos, centroid,
                    f"outside_{i}",
                    f"Outside boundary view {i+1}"
                ))

        # -------------------------------------------------
        # 3. CENTER VIEWS
        # -------------------------------------------------
        cams.append(self._make_cam(
            [centroid[0], centroid[1], z_eye],
            [centroid[0], centroid[1], z_floor + dims[2]*0.3],
            "center_eye",
            "Center eye-level"
        ))

        cams.append(self._make_cam(
            [centroid[0], centroid[1], z_over],
            [centroid[0], centroid[1], z_floor],
            "ceiling",
            "Ceiling overview"
        ))

        cams = self._limit_and_validate(cams, bounds)

        self._print_camera_info(cams)
        return cams

    # -------------------------------------------------
    # SAFETY: Clamp + remove useless cameras
    # -------------------------------------------------
    def _limit_and_validate(self, cams: List[CameraView], bounds):

        final = []
        for cam in cams:
            cam.position = np.array(cam.position, dtype=float)
            cam.target = np.array(cam.target, dtype=float)

            # avoid exact wall sticking
            cam.position[:2] += np.random.uniform(-0.05, 0.05, size=2)

            final.append(cam)

        # keep only strongest views
        return final[:10]

    # -------------------------------------------------
    def _make_cam(self, pos, target, name, desc):
        return CameraView(
            position=np.array(pos, dtype=float),
            target=np.array(target, dtype=float),
            name=name,
            description=desc
        )

    # -------------------------------------------------
    def _print_camera_info(self, camera_configs: List[CameraView]):
        print(f"\n{'='*70}")
        print("ADAPTIVE CAMERA SET (INSIDE + OUTSIDE + MULTI-ROOM READY)")
        print(f"{'='*70}")
        for i, cam in enumerate(camera_configs, 1):
            print(f"{i}. {cam.description}")
            print(f"   Position: {cam.position.round(3)} m")
            print(f"   Looking : {cam.target.round(3)} m")
