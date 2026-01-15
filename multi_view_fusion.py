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

                        # ✅ SAFE measurement extraction
                        meas = obj["measurements"]
                        w = meas.get("width_m", 0.0)
                        h = meas.get("height_m", 0.0)
                        d = meas.get("depth_m", 0.0)
                        real_len = meas.get("real_length_m", max(w, h, d))
                        diag = meas.get("diagonal_m", (w*w + h*h + d*d) ** 0.5)

                        cluster["dimensions"].append([w, h, d, real_len, diag])

                        cluster["views"].add(obj["view"])
                        cluster["center"] = np.mean(cluster["positions"], axis=0).tolist()
                        matched = True
                        break

                if not matched:
                    meas = obj["measurements"]
                    w = meas.get("width_m", 0.0)
                    h = meas.get("height_m", 0.0)
                    d = meas.get("depth_m", 0.0)
                    real_len = meas.get("real_length_m", max(w, h, d))
                    diag = meas.get("diagonal_m", (w*w + h*h + d*d) ** 0.5)

                    clusters.append({
                        "class": cls,
                        "center": pos.tolist(),
                        "positions": [pos],
                        "confidences": [obj["confidence"]],
                        "dimensions": [[w, h, d, real_len, diag]],
                        "views": {obj["view"]},
                        "items": [obj]
                    })

            # finalize clusters
            for c in clusters:
                if len(c["views"]) >= self.min_views:
                    avg_pos_m = np.mean(c["positions"], axis=0)
                    avg = np.mean(c["dimensions"], axis=0)

                    w, h, d, real_len, diag = avg
                    avg_conf = float(np.mean(c["confidences"]))

                    avg_pos_ft = avg_pos_m * self.meters_to_feet

                    final_objects.append({
                        "class": c["class"],
                        "confidence": avg_conf,
                        "view": "MULTI_VIEW_FUSED",
                        "description": f"Fused from {len(c['views'])} views",
                        "model": "fusion",
                        "count_views": len(c["views"]),
                        "all_views": list(c["views"]),

                        "measurements": {
                            "width_m":  float(w),
                            "height_m": float(h),
                            "depth_m":  float(d),

                            "real_length_m": float(real_len),
                            "diagonal_m": float(diag),

                            "width_ft":  float(w * self.meters_to_feet),
                            "height_ft": float(h * self.meters_to_feet),
                            "depth_ft":  float(d * self.meters_to_feet),

                            "real_length_ft": float(real_len * self.meters_to_feet),
                            "diagonal_ft": float(diag * self.meters_to_feet),

                            "position_m": avg_pos_m.tolist(),
                            "position_ft": avg_pos_ft.tolist()
                        },

                        "raw_detections": c["items"]
                    })

        return final_objects
