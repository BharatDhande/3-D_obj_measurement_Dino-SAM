# pipeline.py
import os
import sys
from datetime import datetime
from typing import Tuple, Optional
import numpy as np
import cv2

# Import all modules
from config import PipelineConfig
from glb_loader import GLBLoader
from camera_planner import CameraPlanner
from renderer import RoomRenderer
from detector import ObjectDetector
from measurement_calculator import MeasurementCalculator
from report_generator import ReportGenerator
from models import AnalysisResult
from multi_view_fusion import MultiViewFusion

class InteriorAnalysisPipeline:
    """Main pipeline orchestrating all analysis steps"""
    
    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.glb_loader = None
        self.camera_planner = None
        self.renderer = None
        self.detector = None
        self.measurement_calculator = None
        self.report_generator = None
        
        # Results
        self.analysis_result = None
    
    def run(self, glb_path: str, output_dir: str = None) -> AnalysisResult:
        """Run complete analysis pipeline"""
        start_time = datetime.now()
        
        # Setup output directory
        if output_dir is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_dir = f"room_analysis_{timestamp}"
        
        # Step 1: Load GLB file
        print("\n" + "="*70)
        print("STEP 1: LOADING 3D MODEL")
        print("="*70)
        self.glb_loader = GLBLoader(self.config)
        self.glb_loader.load(glb_path)
        
        # Step 2: Plan camera positions
        print("\n" + "="*70)
        print("STEP 2: PLANNING CAMERA POSITIONS")
        print("="*70)
        self.camera_planner = CameraPlanner(self.config, enable_outside_views=False)
        camera_views = self.camera_planner.plan_camera_positions(
            self.glb_loader.get_room_metrics()
        )
        
        # Step 3: Render views
        print("\n" + "="*70)
        print("STEP 3: RENDERING VIEWS")
        print("="*70)
        render_dir = os.path.join(output_dir, 'renders')
        os.makedirs(render_dir, exist_ok=True)
        
        self.renderer = RoomRenderer(
            self.config, 
            self.glb_loader.get_mesh(), 
            self.glb_loader.get_scene()
        )
        
        rendered_images = self._render_all_views(camera_views, render_dir)
        
        if not rendered_images:
            print("✗ No renders generated!")
            return None
        
        # Step 4: Detect objects
        print("\n" + "="*70)
        print("STEP 4: DETECTING OBJECTS")
        print("="*70)
        self.detector = ObjectDetector(self.config)
        self.measurement_calculator = MeasurementCalculator(self.config)
        
        all_detections = []
        detection_summary = {}
        
        for view_info in rendered_images:
            print(f"\n{view_info['description']}:")
            detections = self.detector.detect_ensemble(view_info['path'])
            
            # Find corresponding camera view
            camera_view = next(
                (cv for cv in camera_views if cv.name == view_info['name']), 
                None
            )
            
            for det in detections:
                measurement_3d = self.measurement_calculator.estimate_3d_measurements(
                    det, camera_view, view_info
                )
                
                # Convert Measurement3D to dictionary for easier handling
                measurement_dict = {
                    'source_image': os.path.basename(view_info['path']),
                    'view': view_info['name'],
                    'description': view_info['description'],
                    'class': det.class_name,
                    'confidence': det.confidence,
                    'model': det.model,
                    'bbox': det.bbox,
                    # Convert Measurement3D to dictionary
                    'measurements': {
                        'width_m': measurement_3d.width_m,
                        'height_m': measurement_3d.height_m,
                        'depth_m': measurement_3d.depth_m,

                        'real_length_m': measurement_3d.real_length_m,     # ✅ ADD
                        'diagonal_m': measurement_3d.diagonal_m,           # ✅ ADD

                        'width_ft': measurement_3d.width_ft,
                        'height_ft': measurement_3d.height_ft,
                        'depth_ft': measurement_3d.depth_ft,

                        'real_length_ft': measurement_3d.real_length_ft,   # ✅ ADD
                        'diagonal_ft': measurement_3d.diagonal_ft,         # ✅ ADD

                        'position_m': measurement_3d.position_m,
                        'position_ft': measurement_3d.position_ft,

                        'distance_from_camera_m': measurement_3d.distance_from_camera_m,
                        'distance_from_camera_ft': measurement_3d.distance_from_camera_ft,
                        'bbox_pixels': measurement_3d.bbox_pixels,
                        'coverage': measurement_3d.coverage
                    }

                }
                all_detections.append(measurement_dict)
                
                # Update summary
                cls = det.class_name
                if cls not in detection_summary:
                    detection_summary[cls] = {
                        'count': 0,
                        'avg_confidence': [],
                        'views': set(),
                        'avg_size_m': []
                    }
                detection_summary[cls]['count'] += 1
                detection_summary[cls]['avg_confidence'].append(det.confidence)
                detection_summary[cls]['views'].add(view_info['name'])
                detection_summary[cls]['avg_size_m'].append([
                    measurement_3d.width_m,
                    measurement_3d.height_m,
                    measurement_3d.depth_m
                ])
        
        # Calculate averages for summary
        for cls in detection_summary:
            confidences = detection_summary[cls]['avg_confidence']
            detection_summary[cls]['avg_confidence'] = np.mean(confidences)
            detection_summary[cls]['views_count'] = len(detection_summary[cls]['views'])
            
            sizes = np.array(detection_summary[cls]['avg_size_m'])
            detection_summary[cls]['avg_dimensions_m'] = np.mean(sizes, axis=0)
            detection_summary[cls]['avg_dimensions_ft'] = (
                detection_summary[cls]['avg_dimensions_m'] * 
                self.config.measurement.meters_to_feet
            )
        
        # --------------------------------------------------
        # MULTI-VIEW OBJECT FUSION (REMOVE DUPLICATES)
        # --------------------------------------------------
        print("\n" + "="*70)
        print("STEP 4.5: MULTI-VIEW OBJECT FUSION")
        print("="*70)

        fusion = MultiViewFusion(distance_threshold=0.45, min_views=2)
        fused_objects = fusion.fuse(all_detections)

        print(f"✓ Raw detections: {len(all_detections)}")
        print(f"✓ Unique objects after fusion: {len(fused_objects)}")

                
        
        # Step 5: Generate reports
        print("\n" + "="*70)
        print("STEP 5: GENERATING REPORTS")
        print("="*70)
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        # Convert rendered_images list to match expected format
        rendered_views = []
        for img_info in rendered_images:
            rendered_views.append(type('RenderedImage', (), {
                'path': img_info['path'],
                'depth_path': img_info.get('depth_path'),
                'depth_map': img_info.get('depth_map'),
                'name': img_info['name'],
                'description': img_info['description'],
                'camera_pos': img_info['camera_pos'],
                'look_at': img_info['look_at'],
                'resolution': img_info.get('resolution', (1920, 1080))
            })())
        
        # Create analysis result
        self.analysis_result = AnalysisResult(
            room_metrics=self.glb_loader.get_room_metrics(),
            detections=fused_objects,
            detection_summary=detection_summary,
            rendered_views=rendered_views,
            camera_configs=camera_views,
            processing_time=processing_time
        )
        
        # Generate reports
        self.report_generator = ReportGenerator(self.config)
        self.report_generator.generate_all_reports(self.analysis_result, output_dir)
        
        # Print summary
        self._print_summary()
        
        return self.analysis_result
    
    def _render_all_views(self, camera_views, render_dir):
        """Render all camera views including true top-down"""
        print(f"\nRendering {len(camera_views)} views...")
        
        rendered_images = []
        
        for i, camera_view in enumerate(camera_views, 1):
            print(f"\n{i}/{len(camera_views)}: {camera_view.description}...")
            
            # Use true top-down renderer for top-down views
            if "topdown" in camera_view.name.lower():
                color, depth = self.renderer.render_true_topdown(camera_view)
            else:
                color, depth = self.renderer.render_view(camera_view)
            
            if color is not None:
                # Save color image
                filename = f"{camera_view.name}.png"
                output_path = os.path.join(render_dir, filename)
                cv2.imwrite(output_path, cv2.cvtColor(color, cv2.COLOR_RGB2BGR))
                
                # Save depth map
                depth_path = None
                if depth is not None:
                    depth_normalized = ((depth - depth.min()) / 
                                      (depth.max() - depth.min()) * 255).astype(np.uint8)
                    depth_path = os.path.join(render_dir, f"{camera_view.name}_depth.png")
                    cv2.imwrite(depth_path, depth_normalized)
                
                rendered_images.append({
                    'path': output_path,
                    'depth_path': depth_path,
                    'depth_map': depth,
                    'name': camera_view.name,
                    'description': camera_view.description,
                    'camera_pos': camera_view.position,
                    'look_at': camera_view.target,
                    'resolution': camera_view.resolution
                })
                print(f"  ✓ Saved: {filename}")
            else:
                print(f"  ✗ Failed to render {camera_view.description}")
                
                # Try to create simple 2D top-down as fallback for top-down views
                if "topdown" in camera_view.name.lower():
                    print(f"  Trying simple 2D top-down as fallback...")
                    simple_2d = self.renderer.create_simple_2d_topdown()
                    if simple_2d is not None:
                        output_path = os.path.join(render_dir, f"{camera_view.name}_2d.png")
                        cv2.imwrite(output_path, simple_2d)
                        print(f"  ✓ Created 2D top-down: {camera_view.name}_2d.png")
                        
                        rendered_images.append({
                            'path': output_path,
                            'depth_path': None,
                            'depth_map': None,
                            'name': f"{camera_view.name}_2d",
                            'description': f"{camera_view.description} (2D Fallback)",
                            'camera_pos': camera_view.position,
                            'look_at': camera_view.target,
                            'resolution': camera_view.resolution
                        })
        
        # Also create a standalone 2D top-down for reference
        print(f"\nCreating standalone 2D top-down reference...")
        simple_topdown = self.renderer.create_simple_2d_topdown()
        if simple_topdown is not None:
            simple_path = os.path.join(render_dir, "room_topdown_2d_reference.png")
            cv2.imwrite(simple_path, simple_topdown)
            print(f"✓ 2D top-down reference saved: room_topdown_2d_reference.png")
        
        print(f"\n✓ Successfully rendered {len(rendered_images)}/{len(camera_views)} views")
        return rendered_images
    
    def _print_summary(self):
        """Print analysis summary"""
        if not self.analysis_result:
            return
        
        print(f"\n{'='*70}")
        print(f"✓ ANALYSIS COMPLETE!")
        print(f"{'='*70}")
        
        print(f"\n📊 RESULTS SUMMARY:")
        print(f"   • Processing time: {self.analysis_result.processing_time:.1f} seconds")
        print(f"   • Objects detected: {len(self.analysis_result.detections)}")
        print(f"   • Unique types: {len(self.analysis_result.detection_summary)}")
        print(f"   • Views analyzed: {len(self.analysis_result.camera_configs)}")
        
        # Check for top-down view
        topdown_views = [v for v in self.analysis_result.camera_configs 
                        if "topdown" in v.name.lower()]
        if topdown_views:
            print(f"   • Includes true top-down view: ✓")
        
        # Room dimensions
        room = self.analysis_result.room_metrics
        print(f"\n🏠 ROOM DIMENSIONS:")
        print(f"   • {room.dimensions_m[0]:.2f}m × {room.dimensions_m[1]:.2f}m × {room.dimensions_m[2]:.2f}m")
        print(f"   • Floor area: {room.floor_area_m2:.2f} m² ({room.floor_area_ft2:.1f} ft²)")
        
        # Top detected objects
        if self.analysis_result.detection_summary:
            sorted_objs = sorted(
                self.analysis_result.detection_summary.items(), 
                key=lambda x: x[1]['count'], 
                reverse=True
            )[:8]
            print(f"\n🔍 TOP DETECTED OBJECTS:")
            for i, (obj, info) in enumerate(sorted_objs, 1):
                avg_dims = info.get('avg_dimensions_m', [0, 0, 0])
                print(f"   {i}. {obj}: {info['count']} found (avg: {avg_dims[0]:.2f}×{avg_dims[1]:.2f}×{avg_dims[2]:.2f}m)")
        
        print(f"\n📁 Output files saved in '{self.config.output_dir}/'")