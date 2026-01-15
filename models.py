# models.py
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

@dataclass
class DetectionResult:
    """Single object detection result"""
    bbox: Tuple[int, int, int, int]  # [x1, y1, x2, y2]
    confidence: float
    class_id: int
    class_name: str
    model: str
    source_image: str = ""
    
@dataclass
class Measurement3D:
    """3D measurements for an object"""
    width_m: float
    height_m: float
    depth_m: float
    width_ft: float
    height_ft: float
    depth_ft: float
    position_m: Tuple[float, float, float]
    position_ft: Tuple[float, float, float]
    distance_from_camera_m: float
    distance_from_camera_ft: float
    bbox_pixels: Tuple[int, int]
    coverage: float
    real_length_m: float
    diagonal_m: float
    real_length_ft: float
    diagonal_ft: float

    
@dataclass
class CameraView:
    """Camera view configuration"""
    position: np.ndarray
    target: np.ndarray
    name: str
    description: str
    resolution: Tuple[int, int] = (2560, 1440)
    
@dataclass
class RenderedImage:
    """Rendered image with metadata"""
    path: str
    depth_path: str
    depth_map: Optional[np.ndarray]
    name: str
    description: str
    camera_pos: np.ndarray
    look_at: np.ndarray
    resolution: Tuple[int, int] = (2560, 1440)
    
@dataclass
class RoomMetrics:
    """Room measurements and metrics"""
    dimensions_m: Tuple[float, float, float]
    dimensions_ft: Tuple[float, float, float]
    floor_area_m2: float
    floor_area_ft2: float
    volume_m3: float
    volume_ft3: float
    bounds_m: Tuple[Tuple[float, float, float], Tuple[float, float, float]]
    centroid_m: Tuple[float, float, float]
    vertices_count: int
    faces_count: int
    
@dataclass
class AnalysisResult:
    """Complete analysis result"""
    room_metrics: RoomMetrics
    detections: List[Dict[str, Any]]
    detection_summary: Dict[str, Any]
    rendered_views: List[RenderedImage]
    camera_configs: List[CameraView]
    processing_time: float