# report_generator.py
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
from typing import List, Dict, Any
from models import AnalysisResult, RenderedImage, RoomMetrics
from config import PipelineConfig
import cv2

class ReportGenerator:
    """Generates analysis reports and visualizations"""
    
    def __init__(self, config: PipelineConfig):
        self.config = config
    
    def generate_all_reports(self, analysis_result: AnalysisResult, output_dir: str):
        """Generate all reports and visualizations"""
        # Create directories
        render_dir = os.path.join(output_dir, 'renders')
        os.makedirs(render_dir, exist_ok=True)
        
        # Generate reports
        self.generate_detailed_report(analysis_result, output_dir)
        self.generate_visualizations(analysis_result, output_dir)
        self.generate_object_inventory(analysis_result, output_dir)
    
    def generate_detailed_report(self, analysis_result: AnalysisResult, output_dir: str):
        """Generate comprehensive analysis report"""
        report_path = os.path.join(output_dir, 'detailed_analysis_report.txt')
        
        with open(report_path, 'w') as f:
            self._write_report_header(f, analysis_result)
            self._write_room_dimensions(f, analysis_result.room_metrics)
            self._write_detection_summary(f, analysis_result)
            self._write_detailed_measurements(f, analysis_result)
            self._write_view_breakdown(f, analysis_result)
        
        print(f"\n✓ Detailed report saved: {report_path}")
    
    def _write_report_header(self, f, analysis_result: AnalysisResult):
        """Write report header"""
        f.write("="*90 + "\n")
        f.write("ADVANCED ROOM INTERIOR ANALYSIS REPORT\n")
        f.write("="*90 + "\n\n")
        f.write(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Processing Time: {analysis_result.processing_time:.1f} seconds\n\n")
    
    def _write_room_dimensions(self, f, room_metrics: RoomMetrics):
        """Write room dimensions section"""
        f.write(f"{'='*90}\n")
        f.write(f"ROOM DIMENSIONS\n")
        f.write(f"{'='*90}\n\n")
        
        f.write(f"Metric Measurements:\n")
        f.write(f"  Length: {room_metrics.dimensions_m[0]:.3f} m\n")
        f.write(f"  Width:  {room_metrics.dimensions_m[1]:.3f} m\n")
        f.write(f"  Height: {room_metrics.dimensions_m[2]:.3f} m\n")
        f.write(f"  Floor Area: {room_metrics.floor_area_m2:.2f} m²\n")
        f.write(f"  Volume: {room_metrics.volume_m3:.2f} m³\n\n")
        
        f.write(f"Imperial Measurements:\n")
        f.write(f"  Length: {room_metrics.dimensions_ft[0]:.1f} ft\n")
        f.write(f"  Width:  {room_metrics.dimensions_ft[1]:.1f} ft\n")
        f.write(f"  Height: {room_metrics.dimensions_ft[2]:.1f} ft\n")
        f.write(f"  Floor Area: {room_metrics.floor_area_ft2:.1f} ft²\n")
        f.write(f"  Volume: {room_metrics.volume_ft3:.1f} ft³\n\n")
    
    def _write_detection_summary(self, f, analysis_result: AnalysisResult):
        """Write detection summary section"""
        f.write(f"{'='*90}\n")
        f.write(f"DETECTION SUMMARY\n")
        f.write(f"{'='*90}\n\n")
        
        f.write(f"Total Detections: {len(analysis_result.detections)}\n")
        f.write(f"Unique Object Types: {len(analysis_result.detection_summary)}\n")
        f.write(f"Views Analyzed: {len(analysis_result.camera_configs)}\n\n")
        
        # Sort by count
        sorted_classes = sorted(
            analysis_result.detection_summary.items(), 
            key=lambda x: x[1]['count'], 
            reverse=True
        )
        
        f.write(f"{'Object Type':<30} {'Count':>8} {'Confidence':>12} {'Views':>8} {'Avg Size (m)':>20}\n")
        f.write("-" * 90 + "\n")
        
        for cls, info in sorted_classes:
            avg_dims = info.get('avg_dimensions_m', [0, 0, 0])
            f.write(f"{cls:<30} {info['count']:>8} {info['avg_confidence']:>12.3f} "
                   f"{info['views_count']:>8} {f'{avg_dims[0]:.2f}×{avg_dims[1]:.2f}×{avg_dims[2]:.2f}':>20}\n")
    
    def _write_detailed_measurements(self, f, analysis_result: AnalysisResult):
        """Write detailed measurements section"""
        f.write("\n" + "="*90 + "\n")
        f.write("DETAILED OBJECT MEASUREMENTS\n")
        f.write("="*90 + "\n\n")
        
        # Group by class
        by_class = {}
        for d in analysis_result.detections:
            cls = d['class']
            if cls not in by_class:
                by_class[cls] = []
            by_class[cls].append(d)
        
        for cls in sorted(by_class.keys()):
            instances = by_class[cls]
            f.write(f"\n{cls.upper()} ({len(instances)} detected)\n")
            f.write("-" * 90 + "\n")
            
            for i, inst in enumerate(sorted(instances, key=lambda x: x['confidence'], reverse=True), 1):
                meas = inst['measurements']
                
                f.write(f"\n  Instance #{i}:\n")
                f.write(f"    View: {inst['description']}\n")
                f.write(f"    Detection Model: {inst['model']}\n")
                f.write(f"    Confidence: {inst['confidence']:.3f}\n")
                
                f.write(f"\n    METRIC MEASUREMENTS:\n")
                f.write(f"      Width:  {meas['width_m']:.3f} m\n")
                f.write(f"      Height: {meas['height_m']:.3f} m\n")
                f.write(f"      Depth:  {meas['depth_m']:.3f} m\n")
                
                f.write(f"\n    IMPERIAL MEASUREMENTS:\n")
                f.write(f"      Width:  {meas['width_ft']:.3f} ft\n")
                f.write(f"      Height: {meas['height_ft']:.3f} ft\n")
                f.write(f"      Depth:  {meas['depth_ft']:.3f} ft\n")
                
                f.write(f"\n    3D POSITION (meters):\n")
                f.write(f"      X: {meas['position_m'][0]:.3f} m\n")
                f.write(f"      Y: {meas['position_m'][1]:.3f} m\n")
                f.write(f"      Z: {meas['position_m'][2]:.3f} m\n\n")
    
    def _write_view_breakdown(self, f, analysis_result: AnalysisResult):
        """Write view-by-view breakdown"""
        f.write("\n" + "="*90 + "\n")
        f.write("VIEW-BY-VIEW BREAKDOWN\n")
        f.write("="*90 + "\n\n")
        
        view_stats = {}
        for d in analysis_result.detections:
            view = d['description']
            if view not in view_stats:
                view_stats[view] = []
            view_stats[view].append(d['class'])
        
        for view, objects in sorted(view_stats.items()):
            f.write(f"\n{view}:\n")
            f.write(f"  Total objects detected: {len(objects)}\n")
            
            obj_counts = {}
            for obj in objects:
                obj_counts[obj] = obj_counts.get(obj, 0) + 1
            
            f.write(f"  Unique object types: {len(obj_counts)}\n")
            f.write(f"  Objects: ")
            sorted_objs = sorted(obj_counts.items(), key=lambda x: x[1], reverse=True)
            f.write(", ".join([f"{k} ({v})" for k, v in sorted_objs]))
            f.write("\n")
    
    def generate_visualizations(self, analysis_result: AnalysisResult, output_dir: str):
        """Generate visualization charts"""
        if not analysis_result.detections:
            return
        
        fig = plt.figure(figsize=(24, 16))
        gs = fig.add_gridspec(4, 5, hspace=0.35, wspace=0.35)
        
        # Show rendered views (first 5)
        for i, view_info in enumerate(analysis_result.rendered_views[:5]):
            row = i // 3
            col = i % 3
            ax = fig.add_subplot(gs[row, col])
            img = cv2.imread(view_info.path)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ax.imshow(img_rgb)
            ax.set_title(view_info.description, fontsize=11, fontweight='bold')
            ax.axis('off')
        
        # Room info box
        ax_info = fig.add_subplot(gs[0, 3:])
        ax_info.axis('off')
        
        room = analysis_result.room_metrics
        info_text = f"ROOM SPECIFICATIONS\n\n"
        info_text += f"Metric:\n"
        info_text += f"  L: {room.dimensions_m[0]:.2f}m  W: {room.dimensions_m[1]:.2f}m  H: {room.dimensions_m[2]:.2f}m\n"
        info_text += f"  Area: {room.floor_area_m2:.2f} m²\n"
        info_text += f"  Volume: {room.volume_m3:.2f} m³\n\n"
        info_text += f"Imperial:\n"
        info_text += f"  L: {room.dimensions_ft[0]:.1f}ft  W: {room.dimensions_ft[1]:.1f}ft  H: {room.dimensions_ft[2]:.1f}ft\n"
        info_text += f"  Area: {room.floor_area_ft2:.1f} ft²\n"
        info_text += f"  Volume: {room.volume_ft3:.1f} ft³\n\n"
        info_text += f"DETECTION STATS\n"
        info_text += f"  Total Objects: {len(analysis_result.detections)}\n"
        info_text += f"  Unique Types: {len(analysis_result.detection_summary)}"
        
        ax_info.text(0.1, 0.95, info_text, transform=ax_info.transAxes,
                    fontsize=10, verticalalignment='top', family='monospace',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        # Add more visualization subplots as needed...
        
        plt.suptitle('Advanced Room Analysis', fontsize=18, fontweight='bold', y=0.995)
        
        viz_path = os.path.join(output_dir, 'advanced_visualization.png')
        plt.savefig(viz_path, dpi=200, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Advanced visualization saved: {viz_path}")
    
    def generate_object_inventory(self, analysis_result: AnalysisResult, output_dir: str):
        """Generate object inventory list"""
        inventory_path = os.path.join(output_dir, 'object_inventory.txt')
        
        with open(inventory_path, 'w') as f:
            f.write("="*70 + "\n")
            f.write("OBJECT INVENTORY\n")
            f.write("="*70 + "\n\n")
            
            sorted_classes = sorted(
                analysis_result.detection_summary.items(), 
                key=lambda x: x[1]['count'], 
                reverse=True
            )
            
            f.write(f"Total Items: {len(analysis_result.detections)}\n")
            f.write(f"Unique Types: {len(analysis_result.detection_summary)}\n\n")
            
            f.write(f"{'#':<4} {'Object':<25} {'Qty':>6} {'Avg Size (W×H×D)':>25}\n")
            f.write("-" * 70 + "\n")
            
            for i, (cls, info) in enumerate(sorted_classes, 1):
                avg_dims_m = info.get('avg_dimensions_m', [0, 0, 0])
                size_str = f"{avg_dims_m[0]:.2f}×{avg_dims_m[1]:.2f}×{avg_dims_m[2]:.2f}m"
                
                f.write(f"{i:<4} {cls:<25} {info['count']:>6} {size_str:>25}\n")
        
        print(f"✓ Object inventory saved: {inventory_path}")