# # # detector.py
# # from ultralytics import YOLO
# # import cv2
# # import os
# # import numpy as np
# # from typing import List, Dict, Any
# # from models import DetectionResult
# # from config import PipelineConfig

# # class ObjectDetector:
# #     """Handles object detection using ensemble of models"""
    
# #     def __init__(self, config: PipelineConfig):
# #         self.config = config
# #         self.models = {}
# #         self._load_models()
    
# #     def _load_models(self):
# #         """Load detection models"""
# #         print("\nLoading detection models...")
        
# #         model_paths = {
# #             'rtdetr': 'rtdetr-x.pt',
# #             'yolo11x': 'yolo11x.pt'
# #         }
        
# #         for model_name, model_path in model_paths.items():
# #             if model_name in self.config.detection.models:
# #                 print(f"  Loading {model_name.upper()}...")
# #                 try:
# #                     self.models[model_name] = YOLO(model_path)
# #                 except Exception as e:
# #                     print(f"  Warning: Failed to load {model_name}: {e}")
        
# #         print("✓ Models loaded successfully\n")
    
# #     def detect_ensemble(self, image_path: str) -> List[DetectionResult]:
# #         """Run ensemble detection on an image"""
# #         print(f"\n  Detecting objects: {os.path.basename(image_path)}")
        
# #         all_detections = []
        
# #         # Run each model
# #         for model_name, model in self.models.items():
# #             print(f"    Running {model_name.upper()}...")
# #             model_detections = self._run_single_model(
# #                 model, image_path, model_name
# #             )
# #             all_detections.extend(model_detections)
        
# #         # Merge detections
# #         final_detections = self._merge_detections(all_detections)
        
# #         # Save annotated image
# #         self._save_annotated_image(image_path)
        
# #         print(f"    ✓ Found {len(final_detections)} unique objects")
# #         return final_detections
    
# #     def _run_single_model(self, model, image_path: str, model_name: str) -> List[DetectionResult]:
# #         """Run detection with a single model"""
# #         try:
# #             results = model(
# #                 image_path, 
# #                 conf=self.config.detection.conf_threshold,
# #                 iou=self.config.detection.iou_threshold,
# #                 verbose=False
# #             )
            
# #             detections = []
# #             for result in results:
# #                 if result.boxes is not None:
# #                     for box in result.boxes:
# #                         detection = DetectionResult(
# #                             bbox=tuple(box.xyxy[0].cpu().numpy().astype(int)),
# #                             confidence=float(box.conf[0].cpu().numpy()),
# #                             class_id=int(box.cls[0].cpu().numpy()),
# #                             class_name=result.names[int(box.cls[0].cpu().numpy())],
# #                             model=model_name,
# #                             source_image=os.path.basename(image_path)
# #                         )
# #                         detections.append(detection)
# #             return detections
            
# #         except Exception as e:
# #             print(f"    {model_name} error: {e}")
# #             return []
    
# #     def _merge_detections(self, detections: List[DetectionResult]) -> List[DetectionResult]:
# #         """Merge overlapping detections using NMS"""
# #         if not detections:
# #             return []
        
# #         # Group by class
# #         by_class = {}
# #         for det in detections:
# #             cls = det.class_name
# #             if cls not in by_class:
# #                 by_class[cls] = []
# #             by_class[cls].append(det)
        
# #         merged = []
        
# #         for cls, dets in by_class.items():
# #             # Sort by confidence
# #             dets = sorted(dets, key=lambda x: x.confidence, reverse=True)
            
# #             while dets:
# #                 best = dets.pop(0)
# #                 merged.append(best)
                
# #                 # Remove overlapping detections
# #                 dets = [d for d in dets if 
# #                        self._calculate_iou(best.bbox, d.bbox) < self.config.detection.iou_merge_threshold]
        
# #         return merged
    
# #     def _calculate_iou(self, box1: tuple, box2: tuple) -> float:
# #         """Calculate IoU between two bounding boxes"""
# #         x1 = max(box1[0], box2[0])
# #         y1 = max(box1[1], box2[1])
# #         x2 = min(box1[2], box2[2])
# #         y2 = min(box1[3], box2[3])
        
# #         intersection = max(0, x2 - x1) * max(0, y2 - y1)
        
# #         area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
# #         area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        
# #         union = area1 + area2 - intersection
        
# #         return intersection / union if union > 0 else 0
    
# #     def _save_annotated_image(self, image_path: str):
# #         """Save annotated detection image"""
# #         try:
# #             if 'rtdetr' in self.models:
# #                 results = self.models['rtdetr'](
# #                     image_path, 
# #                     conf=self.config.detection.conf_threshold,
# #                     iou=self.config.detection.iou_threshold,
# #                     verbose=False
# #                 )
# #                 if results and hasattr(results[0], 'plot'):
# #                     annotated_img = results[0].plot()
# #                     annotated_path = image_path.replace('.png', '_detected.png')
# #                     cv2.imwrite(annotated_path, annotated_img)
# #         except:
# #             pass



# # detector.py - updated version
# from ultralytics import YOLO
# import cv2
# import os
# import numpy as np
# from typing import List, Dict, Any
# from models import DetectionResult
# from config import PipelineConfig

# class ObjectDetector:
#     """Handles object detection using furniture-specific models"""
    
#     def __init__(self, config: PipelineConfig):
#         self.config = config
#         self.models = {}
#         self._load_models()
    
#     def _load_models(self):
#         """Load specialized furniture detection models"""
#         print("\nLoading specialized furniture detection models...")
        
#         # Try different model combinations
#         model_options = [
#             # Best for furniture: YOLO models trained on indoor scenes
#             ('yolo_furniture', 'yolov8n.pt'),  # Base YOLO - good for common objects
#             ('yolo_indoor', 'yolov8s.pt'),     # Smaller model for speed
#             # Alternative: COCO-pretrained for basic furniture
#             ('yolo_coco', 'yolov8m.pt'),       # Medium COCO model
#         ]
        
#         for model_name, model_path in model_options:
#             if model_name in self.config.detection.models:
#                 print(f"  Loading {model_name}...")
#                 try:
#                     self.models[model_name] = YOLO(model_path)
#                     print(f"    ✓ Loaded {model_name}")
#                 except Exception as e:
#                     print(f"    ✗ Failed to load {model_name}: {e}")
        
#         # If no models loaded, use default
#         if not self.models:
#             print("  Loading default YOLOv8n...")
#             try:
#                 self.models['yolo_default'] = YOLO('yolov8n.pt')
#             except:
#                 print("  Warning: Could not load any detection models")
        
#         print("✓ Models loaded\n")
    
#     def detect_ensemble(self, image_path: str) -> List[DetectionResult]:
#         """Run detection with furniture-specific filtering"""
#         print(f"\n  Detecting objects: {os.path.basename(image_path)}")
        
#         all_detections = []
        
#         # Run each model
#         for model_name, model in self.models.items():
#             print(f"    Running {model_name}...")
#             model_detections = self._run_single_model_with_filter(
#                 model, image_path, model_name
#             )
#             all_detections.extend(model_detections)
        
#         # Merge detections
#         final_detections = self._merge_detections(all_detections)
        
#         # Apply furniture-specific filtering
#         final_detections = self._filter_furniture_objects(final_detections)
        
#         # Save annotated image
#         self._save_annotated_image(image_path, final_detections)
        
#         print(f"    ✓ Found {len(final_detections)} furniture objects")
#         return final_detections
    
#     def _run_single_model_with_filter(self, model, image_path: str, model_name: str) -> List[DetectionResult]:
#         """Run detection with initial filtering"""
#         try:
#             results = model(
#                 image_path, 
#                 conf=self.config.detection.conf_threshold,
#                 iou=self.config.detection.iou_threshold,
#                 verbose=False
#             )
            
#             detections = []
#             for result in results:
#                 if result.boxes is not None:
#                     for box in result.boxes:
#                         class_id = int(box.cls[0].cpu().numpy())
#                         class_name = result.names[class_id]
                        
#                         # Initial filter: Only keep furniture-related objects
#                         if self._is_furniture_or_room_object(class_name):
#                             detection = DetectionResult(
#                                 bbox=tuple(box.xyxy[0].cpu().numpy().astype(int)),
#                                 confidence=float(box.conf[0].cpu().numpy()),
#                                 class_id=class_id,
#                                 class_name=class_name,
#                                 model=model_name,
#                                 source_image=os.path.basename(image_path)
#                             )
#                             detections.append(detection)
#             return detections
            
#         except Exception as e:
#             print(f"    {model_name} error: {e}")
#             return []
    
#     def _is_furniture_or_room_object(self, class_name: str) -> bool:
#         """Check if object is furniture or room-related"""
#         furniture_keywords = [
#             # Furniture
#             'chair', 'table', 'desk', 'bed', 'sofa', 'couch', 'bench',
#             'cabinet', 'shelf', 'wardrobe', 'dresser', 'drawer',
#             # Room elements
#             'door', 'window', 'light', 'lamp', 'switch', 'outlet',
#             'curtain', 'blind', 'mirror', 'picture', 'painting', 'frame',
#             # Appliances
#             'tv', 'television', 'monitor', 'screen', 'computer',
#             'refrigerator', 'fridge', 'oven', 'stove', 'microwave',
#             'washer', 'dryer', 'dishwasher',
#             # Bathroom
#             'toilet', 'sink', 'bathtub', 'shower', 'faucet',
#             # Misc
#             'book', 'bookcase', 'plant', 'vase', 'clock', 'rug', 'carpet'
#         ]
        
#         class_name_lower = class_name.lower()
#         return any(keyword in class_name_lower for keyword in furniture_keywords)
    
#     def _filter_furniture_objects(self, detections: List[DetectionResult]) -> List[DetectionResult]:
#         """Apply additional furniture-specific filtering"""
#         filtered = []
        
#         for det in detections:
#             # Filter out unlikely objects for interior scenes
#             unlikely_objects = [
#                 'train', 'airplane', 'boat', 'bus', 'truck', 'car',
#                 'horse', 'cow', 'sheep', 'dog', 'cat', 'bird',
#                 'sports ball', 'baseball bat', 'tennis racket',
#                 'kite', 'skateboard', 'surfboard', 'frisbee',
#                 'traffic light', 'stop sign', 'parking meter',
#                 'fire hydrant', 'bench'  # Outdoor bench vs indoor bench
#             ]
            
#             if det.class_name.lower() not in [obj.lower() for obj in unlikely_objects]:
#                 filtered.append(det)
        
#         return filtered
    
#     def _merge_detections(self, detections: List[DetectionResult]) -> List[DetectionResult]:
#         """Merge overlapping detections using NMS"""
#         if not detections:
#             return []
        
#         # Group by class
#         by_class = {}
#         for det in detections:
#             cls = det.class_name
#             if cls not in by_class:
#                 by_class[cls] = []
#             by_class[cls].append(det)
        
#         merged = []
        
#         for cls, dets in by_class.items():
#             # Sort by confidence
#             dets = sorted(dets, key=lambda x: x.confidence, reverse=True)
            
#             while dets:
#                 best = dets.pop(0)
#                 merged.append(best)
                
#                 # Remove overlapping detections
#                 dets = [d for d in dets if 
#                        self._calculate_iou(best.bbox, d.bbox) < self.config.detection.iou_merge_threshold]
        
#         return merged
    
#     def _calculate_iou(self, box1: tuple, box2: tuple) -> float:
#         """Calculate IoU between two bounding boxes"""
#         x1 = max(box1[0], box2[0])
#         y1 = max(box1[1], box2[1])
#         x2 = min(box1[2], box2[2])
#         y2 = min(box1[3], box2[3])
        
#         intersection = max(0, x2 - x1) * max(0, y2 - y1)
        
#         area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
#         area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        
#         union = area1 + area2 - intersection
        
#         return intersection / union if union > 0 else 0
    
#     def _save_annotated_image(self, image_path: str, detections: List[DetectionResult]):
#         """Save annotated image with detections"""
#         try:
#             img = cv2.imread(image_path)
#             if img is None:
#                 return
            
#             # Draw bounding boxes
#             for det in detections:
#                 x1, y1, x2, y2 = det.bbox
#                 confidence = det.confidence
#                 class_name = det.class_name
                
#                 # Draw rectangle
#                 cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
#                 # Draw label
#                 label = f"{class_name} {confidence:.2f}"
#                 cv2.putText(img, label, (x1, y1 - 10),
#                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
#             annotated_path = image_path.replace('.png', '_detected.png')
#             cv2.imwrite(annotated_path, img)
            
#         except Exception as e:
#             print(f"    Could not save annotated image: {e}")





# detector.py
import os
import cv2
import torch
import numpy as np
from typing import List
from models import DetectionResult
from config import PipelineConfig

# GroundingDINO
from groundingdino.util.inference import load_model, load_image, predict

# SAM
from segment_anything import sam_model_registry, SamPredictor


class ObjectDetector:
    """
    HIGH ACCURACY INDOOR OBJECT DETECTOR
    GroundingDINO (what) + SAM (exact shape) + Geometry (reject walls)
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        #self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = 'cpu'

        self._load_models()

        # Furniture + indoor prompt
        self.text_prompt = (
            "bed . sofa . chair . stool . pipe . fan . "
            "table . chair . pillar . "
            "door . window . "
            "lamp . light . ceiling light . fan . air conditioner . switch . socket . "
            "refrigerator . fridge . "
            "human . child . Laptop . computer . bucket . "
        )


    # --------------------------------------------------
    # LOAD MODELS
    # --------------------------------------------------
    def _load_models(self):
        print("\nLoading GroundingDINO...")
        self.dino = load_model(
            "groundingdino/config/GroundingDINO_SwinT_OGC.py",
            "weights/groundingdino_swint_ogc.pth"
        ).to(self.device)

        print("Loading SAM...")
        sam = sam_model_registry["vit_h"](checkpoint="weights/sam_vit_h_4b8939.pth")
        sam.to('cpu')
        self.sam = SamPredictor(sam)

        print("✓ Models loaded (GroundingDINO + SAM)")

    # --------------------------------------------------
    # MAIN DETECTOR
    # --------------------------------------------------
    def detect_ensemble(self, image_path: str) -> List[DetectionResult]:
        image_source, image = load_image(image_path)
        h, w, _ = image_source.shape

        # ---------- 1. GroundingDINO ----------
        boxes, scores, labels = predict(
            model=self.dino,
            image=image,
            caption=self.text_prompt,
            box_threshold=0.4,
            text_threshold=0.4,
            device='cpu'
        )

        if len(boxes) == 0:
            return []

        # Convert boxes to pixel XYXY
        pixel_boxes = []
        for box in boxes:
            cx, cy, bw, bh = box
            x1 = int((cx - bw/2) * w)
            y1 = int((cy - bh/2) * h)
            x2 = int((cx + bw/2) * w)
            y2 = int((cy + bh/2) * h)
            pixel_boxes.append([x1, y1, x2, y2])

        # ---------- 2. SAM refinement ----------
        self.sam.set_image(image_source)
        transformed_boxes = self.sam.transform.apply_boxes_torch(
            torch.tensor(pixel_boxes, device='cpu'),
            image_source.shape[:2]
        )

        masks, _, _ = self.sam.predict_torch(
        point_coords=None,
        point_labels=None,
        boxes=transformed_boxes,
        multimask_output=False
    )


        masks = masks.squeeze(1).cpu().numpy()

        # ---------- 3. Geometry filtering ----------
        detections = []
        for i, (bbox, score, label, mask) in enumerate(zip(pixel_boxes, scores, labels, masks)):

            if self._is_flat_surface(mask):
                continue  # remove walls/floor/ceiling

            det = DetectionResult(
                bbox=tuple(bbox),
                confidence=float(score),
                class_id=-1,
                class_name=label,
                model="GroundingDINO+SAM",
                source_image=os.path.basename(image_path)
            )
            detections.append(det)

        print(f"✓ Detected {len(detections)} indoor objects")
        self._save_annotated_image(image_path, detections, masks)

        return detections

    # --------------------------------------------------
    # GEOMETRY FILTER (critical)
    # --------------------------------------------------
    def _is_flat_surface(self, mask: np.ndarray) -> bool:
        area = np.sum(mask)
        if area < 300:   # only remove tiny noise
            return True

        h, w = mask.shape
        fill_ratio = area / (h * w + 1e-6)

        contours, _ = cv2.findContours(mask.astype(np.uint8),
                                    cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return True

        cnt = max(contours, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect = max(bw, bh) / (min(bw, bh) + 1e-6)

        # only kill VERY obvious walls
        if fill_ratio > 0.55 and aspect > 5.5:
            return True

        return False

    # --------------------------------------------------
    # DEBUG SAVE
    # --------------------------------------------------
    def _save_annotated_image(self, image_path, detections, masks):
        img = cv2.imread(image_path)
        if img is None:
            return

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(img, det.class_name, (x1, y1-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

        out = image_path.replace(".png", "_dino_sam.png")
        cv2.imwrite(out, img)
