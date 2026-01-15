# renderer.py
import pyrender
import numpy as np
import cv2
import os
from typing import Optional, Tuple, List
from models import CameraView, RenderedImage
from config import PipelineConfig
import trimesh

class RoomRenderer:
    """Handles 3D scene rendering from different viewpoints"""
    
    def __init__(self, config: PipelineConfig, mesh, scene):
        self.config = config
        self.mesh = mesh
        self.scene = scene
        
    def render_view(self, camera_view: CameraView) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Render a single view from the camera position"""
        try:
            render_scene = pyrender.Scene(ambient_light=self.config.render.ambient_light)
            
            # Add geometries to render scene
            self._add_geometries(render_scene)
            
            # Setup camera
            camera_pose = self._calculate_camera_pose(camera_view)
            camera = self._create_camera()
            render_scene.add(camera, pose=camera_pose)
            
            # Setup lighting
            self._setup_lighting(render_scene, camera_pose, camera_view.position)
            
            # Render
            color, depth = self._perform_render(render_scene, camera_view.resolution)
            return color, depth
            
        except Exception as e:
            print(f"Rendering error: {e}")
            return None, None
    
    def _add_geometries(self, render_scene):
        """Add geometries to render scene"""
        if hasattr(self.scene, 'geometry'):
            for name, geom in self.scene.geometry.items():
                if isinstance(geom, trimesh.Trimesh):
                    mesh = pyrender.Mesh.from_trimesh(geom)
                    render_scene.add(mesh)
        else:
            mesh = pyrender.Mesh.from_trimesh(self.mesh)
            render_scene.add(mesh)
    
    def _calculate_camera_pose(self, camera_view: CameraView) -> np.ndarray:
        """Calculate camera pose matrix"""
        camera_pos = camera_view.position
        look_at = camera_view.target
        
        forward = look_at - camera_pos
        forward_norm = np.linalg.norm(forward)
        if forward_norm < 0.001:
            return np.eye(4)
        forward = forward / forward_norm
        
        up = np.array([0, 0, 1])
        right = np.cross(forward, up)
        right_norm = np.linalg.norm(right)
        
        if right_norm < 0.01:
            up = np.array([0, 1, 0])
            right = np.cross(forward, up)
            right_norm = np.linalg.norm(right)
        
        if right_norm < 0.001:
            return np.eye(4)
            
        right = right / right_norm
        up = np.cross(right, forward)
        up = up / np.linalg.norm(up)
        
        camera_pose = np.eye(4)
        camera_pose[:3, 0] = right
        camera_pose[:3, 1] = up
        camera_pose[:3, 2] = -forward
        camera_pose[:3, 3] = camera_pos
        
        return camera_pose
    
    def _create_camera(self):
        """Create camera with configured FOV"""
        return pyrender.PerspectiveCamera(yfov=self.config.camera.fov)
    
    def _setup_lighting(self, render_scene, camera_pose, camera_pos):
        """Setup scene lighting"""
        # Main directional light
        light1 = pyrender.DirectionalLight(
            color=[1.0, 1.0, 1.0], 
            intensity=self.config.render.lighting_intensity
        )
        render_scene.add(light1, pose=camera_pose)
        
        # Point lights for even coverage
        light_positions = [
            camera_pos + np.array([3, 3, -1.5]),
            camera_pos + np.array([-3, 3, -1.5]),
            camera_pos + np.array([3, -3, -1.5]),
            camera_pos + np.array([-3, -3, -1.5]),
            camera_pos + np.array([0, 0, -2]),
        ]
        
        for light_pos in light_positions:
            light_pose = np.eye(4)
            light_pose[:3, 3] = light_pos
            light = pyrender.PointLight(
                color=[1.0, 0.98, 0.95], 
                intensity=self.config.render.point_light_intensity
            )
            render_scene.add(light, pose=light_pose)
    
    def _perform_render(self, render_scene, resolution: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
        """Perform the actual rendering"""
        renderer = pyrender.OffscreenRenderer(resolution[0], resolution[1])
        color, depth = renderer.render(render_scene)
        renderer.delete()
        return color, depth
    
    # In your existing renderer.py, add these methods to RoomRenderer class:

    def render_true_topdown(self, camera_view: CameraView) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Render true top-down view looking down Y-axis"""
        try:
            # Create scene with bright ambient light for plan view
            render_scene = pyrender.Scene(ambient_light=[1.0, 1.0, 1.0])
            
            # Add geometries
            self._add_geometries(render_scene)
            
            # For true top-down, we need to adjust the camera orientation
            camera_pose = self._calculate_topdown_pose(camera_view)
            
            # Use orthographic camera for true plan view (no perspective distortion)
            # Calculate room bounds in XZ plane
            if self.mesh:
                vertices = self.mesh.vertices
                x_min, x_max = vertices[:, 0].min(), vertices[:, 0].max()
                z_min, z_max = vertices[:, 2].min(), vertices[:, 2].max()
                
                # Add margin
                margin = max(x_max - x_min, z_max - z_min) * 0.1
                x_mag = (x_max - x_min) / 2 + margin
                z_mag = (z_max - z_min) / 2 + margin
                
                camera = pyrender.OrthographicCamera(
                    xmag=x_mag,
                    ymag=z_mag,
                    znear=0.1,
                    zfar=100.0
                )
            else:
                # Fallback to perspective
                camera = pyrender.PerspectiveCamera(yfov=np.pi / 3)
            
            render_scene.add(camera, pose=camera_pose)
            
            # Strong lighting from above for plan view
            light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=10.0)
            light_pose = np.eye(4)
            light_pose[:3, 3] = camera_view.position
            render_scene.add(light, pose=light_pose)
            
            # Add fill light
            fill_light = pyrender.PointLight(color=[1.0, 1.0, 1.0], intensity=15.0)
            fill_pose = np.eye(4)
            fill_pose[:3, 3] = camera_view.position - np.array([0, 2, 0])
            render_scene.add(fill_light, pose=fill_pose)
            
            # Render
            renderer = pyrender.OffscreenRenderer(
                camera_view.resolution[0],
                camera_view.resolution[1]
            )
            color, depth = renderer.render(render_scene)
            renderer.delete()
            
            # Enhance for plan view
            color_enhanced = self._enhance_for_plan_view(color)
            
            return color_enhanced, depth
            
        except Exception as e:
            print(f"True top-down render error: {e}")
            import traceback
            traceback.print_exc()
            return None, None
    
    def _calculate_topdown_pose(self, camera_view: CameraView) -> np.ndarray:
        """Calculate camera pose for true top-down (looking down Y-axis)"""
        camera_pos = camera_view.position
        look_at = camera_view.target
        
        # For top-down: forward is down (-Y), up is +Z, right is +X
        forward = look_at - camera_pos
        forward_norm = np.linalg.norm(forward)
        if forward_norm < 0.001:
            return np.eye(4)
        forward = forward / forward_norm
        
        # Special orientation for top-down: up vector is +Z
        up = np.array([0, 0, 1])
        right = np.cross(forward, up)
        right_norm = np.linalg.norm(right)
        
        if right_norm < 0.01:
            # Try alternative up vector
            up = np.array([1, 0, 0])
            right = np.cross(forward, up)
            right_norm = np.linalg.norm(right)
        
        if right_norm < 0.001:
            return np.eye(4)
            
        right = right / right_norm
        up = np.cross(right, forward)
        up = up / np.linalg.norm(up)
        
        camera_pose = np.eye(4)
        camera_pose[:3, 0] = right
        camera_pose[:3, 1] = up
        camera_pose[:3, 2] = -forward
        camera_pose[:3, 3] = camera_pos
        
        return camera_pose
    
    def _enhance_for_plan_view(self, image: np.ndarray) -> np.ndarray:
        """Enhance image for plan view visibility"""
        import cv2
        
        # Convert to BGR for OpenCV
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # Increase contrast using CLAHE
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_channel, a, b = cv2.split(lab)
        
        # Apply CLAHE to L-channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l_channel)
        
        # Merge the CLAHE enhanced L-channel back with a and b channels
        limg = cv2.merge((cl, a, b))
        
        # Convert back to BGR
        enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
        
        # Increase saturation slightly
        hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV)
        hsv[:, :, 1] = cv2.multiply(hsv[:, :, 1], 1.2)
        enhanced = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        
        # Convert back to RGB
        rgb_enhanced = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
        
        return rgb_enhanced
    
    def create_simple_2d_topdown(self) -> Optional[np.ndarray]:
        """Create simple 2D top-down projection (fallback if 3D render fails)"""
        try:
            if self.mesh is None:
                return None
            
            vertices = self.mesh.vertices
            
            # Project to XZ plane (ignore Y for top-down)
            points_2d = vertices[:, [0, 2]]  # X and Z
            
            # Get bounds
            x_min, x_max = points_2d[:, 0].min(), points_2d[:, 0].max()
            z_min, z_max = points_2d[:, 1].min(), points_2d[:, 1].max()
            
            # Create image
            width, height = 1024, 1024
            scale = min(width / (x_max - x_min), height / (z_max - z_min)) * 0.9
            
            import cv2
            image = np.ones((height, width, 3), dtype=np.uint8) * 255
            
            # Draw points
            for point in points_2d:
                x = int((point[0] - x_min) * scale + (width - (x_max - x_min) * scale) / 2)
                z = int((point[1] - z_min) * scale + (height - (z_max - z_min) * scale) / 2)
                
                if 0 <= x < width and 0 <= z < height:
                    cv2.circle(image, (x, z), 1, (100, 100, 100), -1)
            
            # Draw room outline
            corners = [
                (int((x_min - x_min) * scale + (width - (x_max - x_min) * scale) / 2),
                 int((z_min - z_min) * scale + (height - (z_max - z_min) * scale) / 2)),
                (int((x_max - x_min) * scale + (width - (x_max - x_min) * scale) / 2),
                 int((z_min - z_min) * scale + (height - (z_max - z_min) * scale) / 2)),
                (int((x_max - x_min) * scale + (width - (x_max - x_min) * scale) / 2),
                 int((z_max - z_min) * scale + (height - (z_max - z_min) * scale) / 2)),
                (int((x_min - x_min) * scale + (width - (x_max - x_min) * scale) / 2),
                 int((z_max - z_min) * scale + (height - (z_max - z_min) * scale) / 2)),
            ]
            
            for i in range(4):
                cv2.line(image, corners[i], corners[(i+1)%4], (0, 0, 255), 2)
            
            # Add labels
            cv2.putText(image, "2D Top-Down Projection (XZ-plane)", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
            cv2.putText(image, "Looking down Y-axis", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            
            return image
            
        except Exception as e:
            print(f"Simple 2D top-down error: {e}")
            return None
    
    def save_renders(self, camera_views: List[CameraView], output_dir: str) -> List[RenderedImage]:
        """Render and save all camera views"""
        os.makedirs(output_dir, exist_ok=True)
        
        print("\n" + "="*70)
        print("GENERATING HIGH-RESOLUTION RENDERS")
        print("="*70)
        
        rendered_images = []
        
        for i, camera_view in enumerate(camera_views, 1):
            print(f"\nRendering {i}/{len(camera_views)}: {camera_view.description}...")
            
            color, depth = self.render_view(camera_view)
            
            if color is not None:
                rendered_image = self._save_single_render(
                    color, depth, camera_view, output_dir, i
                )
                rendered_images.append(rendered_image)
            else:
                print(f"  ✗ Failed to render {camera_view.description}")
        
        print(f"\n✓ Successfully rendered {len(rendered_images)}/{len(camera_views)} views")
        return rendered_images
    
    def _save_single_render(self, color: np.ndarray, depth: np.ndarray,
                          camera_view: CameraView, output_dir: str, index: int) -> RenderedImage:
        """Save a single rendered view"""
        # Save color image
        filename = f"{camera_view.name}.png"
        output_path = os.path.join(output_dir, filename)
        cv2.imwrite(output_path, cv2.cvtColor(color, cv2.COLOR_RGB2BGR))
        
        # Save depth map
        if depth is not None:
            depth_normalized = ((depth - depth.min()) / 
                              (depth.max() - depth.min()) * 255).astype(np.uint8)
            depth_path = os.path.join(output_dir, f"{camera_view.name}_depth.png")
            cv2.imwrite(depth_path, depth_normalized)
        else:
            depth_path = None
        
        print(f"  ✓ Saved: {filename}")
        
        return RenderedImage(
            path=output_path,
            depth_path=depth_path,
            depth_map=depth,
            name=camera_view.name,
            description=camera_view.description,
            camera_pos=camera_view.position,
            look_at=camera_view.target,
            resolution=camera_view.resolution
        )