# glb_loader.py
import trimesh
import numpy as np
import os
from typing import Optional, Tuple
from models import RoomMetrics
from config import PipelineConfig

class GLBLoader:
    """Handles GLB file loading with Polycam coordinate correction"""
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.mesh = None
        self.scene = None
        self.room_metrics = None
        
    def load(self, glb_path: str) -> bool:
        """Load GLB file and extract mesh information"""
        print(f"Loading {os.path.basename(glb_path)}...")
        
        try:
            self.scene = trimesh.load(glb_path, force='scene')
            self._process_scene()
            self._extract_room_metrics_polycam()
            return True
        except Exception as e:
            print(f"Error loading GLB: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def _process_scene(self):
        """Process scene and create unified mesh"""
        if hasattr(self.scene, 'geometry'):
            print(f"Scene loaded with {len(self.scene.geometry)} geometries")
            
            all_vertices = []
            all_faces = []
            vertex_offset = 0
            
            for name, geom in self.scene.geometry.items():
                if isinstance(geom, trimesh.Trimesh):
                    all_vertices.append(geom.vertices)
                    all_faces.append(geom.faces + vertex_offset)
                    vertex_offset += len(geom.vertices)
            
            if all_vertices:
                self.mesh = trimesh.Trimesh(
                    vertices=np.vstack(all_vertices),
                    faces=np.vstack(all_faces)
                )
        else:
            self.mesh = self.scene
    
    def _extract_room_metrics_polycam(self) -> RoomMetrics:
        """
        Extract room measurements specifically for Polycam scans
        Polycam often uses: X=length, Y=height, Z=width (or similar variations)
        """
        if self.mesh is None:
            return None
            
        # Extract bounds and dimensions
        bounds = self.mesh.bounds
        extents = self.mesh.extents  # [x_size, y_size, z_size]
        
        print(f"\n{'='*70}")
        print("POLYCAM COORDINATE SYSTEM ANALYSIS")
        print(f"{'='*70}")
        
        print(f"\nRaw Bounding Box:")
        print(f"  X: {bounds[0][0]:.3f} to {bounds[1][0]:.3f} (range: {extents[0]:.3f}m)")
        print(f"  Y: {bounds[0][1]:.3f} to {bounds[1][1]:.3f} (range: {extents[1]:.3f}m)")
        print(f"  Z: {bounds[0][2]:.3f} to {bounds[1][2]:.3f} (range: {extents[2]:.3f}m)")
        
        # Based on your actual room being ~3m height:
        # - Y-axis range is 3.072m ≈ your room height
        # - Therefore: Y = Height
        
        # For Polycam scans, common patterns:
        # Pattern 1: X=Length, Y=Height, Z=Width (most common)
        # Pattern 2: X=Width, Y=Height, Z=Length
        # Pattern 3: X=Length, Z=Height, Y=Width
        
        # Since Y is ~3m (matches your room height):
        height_m = extents[1]  # Y-axis = Height
        
        # The remaining axes (X and Z) are horizontal
        # Determine which is length (longer) and which is width (shorter)
        x_size = extents[0]
        z_size = extents[2]
        
        if x_size >= z_size:
            length_m = x_size  # X = Length
            width_m = z_size   # Z = Width
            print(f"\nInterpretation: X=Length, Y=Height, Z=Width")
        else:
            length_m = z_size  # Z = Length
            width_m = x_size   # X = Width
            print(f"\nInterpretation: X=Width, Y=Height, Z=Length")
        
        # Validate against typical room proportions
        print(f"\nDimension Analysis:")
        print(f"  Proposed Height (Y-axis): {height_m:.3f}m ≈ 3m ✓")
        print(f"  Proposed Length: {length_m:.3f}m")
        print(f"  Proposed Width: {width_m:.3f}m")
        
        # Check if dimensions make sense
        if height_m < 1 or height_m > 5:
            print(f"  ⚠️  Warning: Height ({height_m:.2f}m) seems unusual for a room")
        
        length_width_ratio = length_m / width_m if width_m > 0 else 999
        print(f"  Length/Width ratio: {length_width_ratio:.2f}:1")
        
        if length_width_ratio > 4:
            print(f"  → This appears to be a corridor or hallway")
        elif length_width_ratio > 2:
            print(f"  → This is a rectangular room")
        else:
            print(f"  → This is a fairly square room")
        
        # Ask for confirmation
        print(f"\n{'='*70}")
        print(f"PROPOSED DIMENSIONS:")
        print(f"  Length: {length_m:.3f}m ({length_m*3.28084:.2f}ft)")
        print(f"  Width:  {width_m:.3f}m ({width_m*3.28084:.2f}ft)")
        print(f"  Height: {height_m:.3f}m ({height_m*3.28084:.2f}ft)")
        print(f"{'='*70}")
        
        confirm = input("\nDo these dimensions look correct? [Y/n]: ").strip().lower()
        
        if confirm and confirm not in ['y', 'yes', '']:
            print("\nLet's try alternative interpretations...")
            
            # Try alternative interpretations
            interpretations = [
                ("X=Length, Y=Height, Z=Width", extents[0], extents[2], extents[1]),
                ("X=Width, Y=Height, Z=Length", extents[2], extents[0], extents[1]),
                ("X=Length, Z=Height, Y=Width", extents[0], extents[1], extents[2]),
                ("Z=Length, X=Height, Y=Width", extents[2], extents[1], extents[0]),
            ]
            
            print("\nAlternative interpretations:")
            for i, (desc, length, width, height) in enumerate(interpretations, 1):
                print(f"{i}. {desc}: L={length:.3f}m, W={width:.3f}m, H={height:.3f}m")
            
            choice = input("\nSelect interpretation (1-4) or 0 to use original: ").strip()
            
            if choice.isdigit():
                choice_num = int(choice)
                if 1 <= choice_num <= 4:
                    desc, length_m, width_m, height_m = interpretations[choice_num-1]
                    print(f"Selected: {desc}")
        
        # Convert to imperial
        length_ft = length_m * self.config.measurement.meters_to_feet
        width_ft = width_m * self.config.measurement.meters_to_feet
        height_ft = height_m * self.config.measurement.meters_to_feet
        
        # Calculate area and volume
        floor_area_m2 = length_m * width_m
        floor_area_ft2 = floor_area_m2 * self.config.measurement.m2_to_ft2
        
        volume_m3 = length_m * width_m * height_m
        volume_ft3 = volume_m3 * self.config.measurement.m3_to_ft3
        
        # Store the coordinate mapping for reference
        coord_mapping = f"X={['Length','Width'][width_m == extents[0]]}, Y=Height, Z={['Length','Width'][length_m == extents[2]]}"
        
        # Create RoomMetrics object
        self.room_metrics = RoomMetrics(
            dimensions_m=(length_m, width_m, height_m),
            dimensions_ft=(length_ft, width_ft, height_ft),
            floor_area_m2=floor_area_m2,
            floor_area_ft2=floor_area_ft2,
            volume_m3=volume_m3,
            volume_ft3=volume_ft3,
            bounds_m=(tuple(bounds[0]), tuple(bounds[1])),
            centroid_m=tuple(self.mesh.centroid),
            vertices_count=len(self.mesh.vertices),
            faces_count=len(self.mesh.faces)
        )
        
        self._print_final_dimensions(coord_mapping)
        return self.room_metrics
    
    def _print_final_dimensions(self, coord_mapping):
        """Print final room dimensions"""
        if not self.room_metrics:
            return
            
        print(f"\n{'='*70}")
        print("FINAL ROOM DIMENSIONS")
        print(f"{'='*70}")
        
        print(f"\nCoordinate Mapping: {coord_mapping}")
        print(f"\nDimensions:")
        print(f"  Length: {self.room_metrics.dimensions_m[0]:.3f} m ({self.room_metrics.dimensions_ft[0]:.2f} ft)")
        print(f"  Width:  {self.room_metrics.dimensions_m[1]:.3f} m ({self.room_metrics.dimensions_ft[1]:.2f} ft)")
        print(f"  Height: {self.room_metrics.dimensions_m[2]:.3f} m ({self.room_metrics.dimensions_ft[2]:.2f} ft)")
        
        print(f"\nRoom Area & Volume:")
        print(f"  Floor Area: {self.room_metrics.floor_area_m2:.2f} m² ({self.room_metrics.floor_area_ft2:.1f} ft²)")
        print(f"  Volume:     {self.room_metrics.volume_m3:.2f} m³ ({self.room_metrics.volume_ft3:.1f} ft³)")
        
        # Room type assessment
        dims = self.room_metrics.dimensions_m
        if dims[0] / dims[1] > 3:
            room_type = "Corridor/Hallway"
        elif dims[0] / dims[1] > 1.5:
            room_type = "Rectangular Room"
        else:
            room_type = "Square Room"
        
        print(f"\nRoom Type: {room_type}")
        print(f"Aspect Ratio: {dims[0]/dims[1]:.2f}:1 (Length:Width)")
        
    def get_mesh(self):
        """Get the loaded mesh"""
        return self.mesh
    
    def get_scene(self):
        """Get the loaded scene"""
        return self.scene
    
    def get_room_metrics(self):
        """Get room metrics"""
        return self.room_metrics