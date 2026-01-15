# config.py
import os
from dataclasses import dataclass
from typing import Tuple, List
import numpy as np

@dataclass
class CameraConfig:
    """Camera configuration parameters"""
    fov: float = np.pi / 2.2  # Field of view in radians
    resolution: Tuple[int, int] = (2560, 1440)
    aspect_ratio: float = 2560 / 1440
    fov_degrees: float = 90
    
    assume_z_up: bool = True          # pipeline assumes Z is vertical
    auto_orient_mesh: bool = True     # auto-fix Polycam / ARKit models
    force_floor_zero: bool = True     # move floor to z = 0
    
    
    
# config.py - update DetectionConfig
@dataclass
class DetectionConfig:
    """Object detection configuration"""
    models: List[str] = None
    conf_threshold: float = 0.15  # Increased for better precision
    iou_threshold: float = 0.5    # Increased to reduce duplicates
    iou_merge_threshold: float = 0.6
    
    def __post_init__(self):
        if self.models is None:
            # Use YOLO models that work better for indoor scenes
            self.models = ['yolo_furniture', 'yolo_indoor']

@dataclass
class MeasurementConfig:
    """Measurement and conversion configuration"""
    meters_to_feet: float = 3.28084
    meters_to_inches: float = 39.3701
    m2_to_ft2: float = 10.7639
    m3_to_ft3: float = 35.3147
    depth_to_width_ratio: float = 0.6  # Typical object depth/width ratio

@dataclass
class RenderConfig:
    """Rendering configuration"""
    lighting_intensity: float = 6.0
    point_light_intensity: float = 25.0
    ambient_light: List[float] = None
    
    def __post_init__(self):
        if self.ambient_light is None:
            self.ambient_light = [0.6, 0.6, 0.6]

@dataclass
class PipelineConfig:
    """Main pipeline configuration"""
    camera: CameraConfig = CameraConfig()
    detection: DetectionConfig = DetectionConfig()
    measurement: MeasurementConfig = MeasurementConfig()
    render: RenderConfig = RenderConfig()
    output_dir: str = "room_analysis"
    debug_mode: bool = False