# multi_view_fusion.py
import numpy as np
from collections import defaultdict


class MultiViewFusion:
    """
    Merge same objects detected in multiple camera views
    using 3D distance clustering.
    Output format is FULLY compatible with report_generator.py
    """

    def __init__(self, distance_threshold=0.5, min_views=2, meters_to_feet=3.28084):
        self.distance_threshold = distance_threshold
        self.min_views = min_views
        self.meters_to_feet = meters_to_feet

    def fuse(self, detections: list):
        by_class = defaultdict(list)
        for det in detections:
            by_class[det["class"]].append(det)

        final_objects = []

        for cls, objs in by_class.items():
            clusters = []

            for obj in objs:
                pos = np.array(obj["measurements"]["position_m"])

                matched = False
                for cluster in clusters:
                    center = np.array(cluster["center"])
                    if np.linalg.norm(pos - center) < self.distance_threshold:
                        cluster["items"].append(obj)
                        cluster["positions"].append(pos)
                        cluster["confidences"].append(obj["confidence"])
                        cluster["dimensions"].append([
                            obj["measurements"]["width_m"],
                            obj["measurements"]["height_m"],
                            obj["measurements"]["depth_m"]
                        ])
                        cluster["views"].add(obj["view"])
                        cluster["center"] = np.mean(cluster["positions"], axis=0).tolist()
                        matched = True
                        break

                if not matched:
                    clusters.append({
                        "class": cls,
                        "center": pos.tolist(),
                        "positions": [pos],
                        "confidences": [obj["confidence"]],
                        "dimensions": [[
                            obj["measurements"]["width_m"],
                            obj["measurements"]["height_m"],
                            obj["measurements"]["depth_m"]
                        ]],
                        "views": {obj["view"]},
                        "items": [obj]
                    })

            # finalize clusters
            for c in clusters:
                if len(c["views"]) >= self.min_views:
                    avg_pos_m = np.mean(c["positions"], axis=0)
                    avg_dim_m = np.mean(c["dimensions"], axis=0)
                    avg_conf  = float(np.mean(c["confidences"]))

                    avg_pos_ft = avg_pos_m * self.meters_to_feet
                    avg_dim_ft = avg_dim_m * self.meters_to_feet

                    final_objects.append({
                        "class": c["class"],

                        # fields expected by reports
                        "confidence": avg_conf,
                        "view": "MULTI_VIEW_FUSED",
                        "description": f"Fused from {len(c['views'])} views",
                        "model": "fusion",

                        "count_views": len(c["views"]),
                        "all_views": list(c["views"]),

                        # FULL measurement block (metric + imperial)
                        "measurements": {
                            "width_m":  float(avg_dim_m[0]),
                            "height_m": float(avg_dim_m[1]),
                            "depth_m":  float(avg_dim_m[2]),

                            "width_ft":  float(avg_dim_ft[0]),
                            "height_ft": float(avg_dim_ft[1]),
                            "depth_ft":  float(avg_dim_ft[2]),

                            "position_m": avg_pos_m.tolist(),
                            "position_ft": avg_pos_ft.tolist()
                        },

                        # optional debug
                        "raw_detections": c["items"]
                    })

        return final_objects
