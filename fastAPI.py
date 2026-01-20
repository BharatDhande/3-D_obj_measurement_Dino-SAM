# api_server.py - Production Ready Multi-User Version
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import os
import shutil
from pathlib import Path
from datetime import datetime, timedelta
import zipfile
import io
import json
import asyncio
import hashlib
import logging
from contextlib import asynccontextmanager
from typing import Optional
import traceback

# Import your analysis pipeline
from pipeline import InteriorAnalysisPipeline
from config import PipelineConfig

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global directories
UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("outputs")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Cleanup settings
MAX_FILE_AGE_HOURS = 24
CLEANUP_INTERVAL_MINUTES = 30
MAX_UPLOAD_SIZE_MB = 500


async def cleanup_old_files():
    """Background task to clean up old files"""
    while True:
        try:
            await asyncio.sleep(CLEANUP_INTERVAL_MINUTES * 60)
            logger.info("Starting scheduled cleanup...")
            
            cutoff_time = datetime.now() - timedelta(hours=MAX_FILE_AGE_HOURS)
            
            # Clean uploads
            for file_path in UPLOAD_DIR.glob("*.glb"):
                if datetime.fromtimestamp(file_path.stat().st_mtime) < cutoff_time:
                    file_path.unlink()
                    logger.info(f"Deleted old upload: {file_path.name}")
            
            # Clean outputs
            for dir_path in OUTPUT_DIR.glob("analysis_*"):
                if dir_path.is_dir() and datetime.fromtimestamp(dir_path.stat().st_mtime) < cutoff_time:
                    shutil.rmtree(dir_path)
                    logger.info(f"Deleted old output: {dir_path.name}")
                    
        except Exception as e:
            logger.error(f"Cleanup error: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle"""
    # Startup
    logger.info("Starting 3D Room Analysis API Server...")
    cleanup_task = asyncio.create_task(cleanup_old_files())
    yield
    # Shutdown
    cleanup_task.cancel()
    logger.info("Server shutdown complete")


app = FastAPI(
    title="3D Room Analysis API",
    description="Advanced room interior analysis with AI object detection - Multi-User Production",
    version="2.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def generate_run_id() -> str:
    """Generate unique run ID with timestamp and random component"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    random_suffix = hashlib.md5(os.urandom(16)).hexdigest()[:8]
    return f"{timestamp}_{random_suffix}"


def validate_run_id(run_id: str) -> bool:
    """Validate run_id format"""
    if not run_id or len(run_id) < 15:
        return False
    # Basic format check: YYYYMMDD_HHMMSS_XXXXXXXX
    parts = run_id.split('_')
    return len(parts) >= 3 and parts[0].isdigit() and len(parts[0]) == 8


def get_output_dir(run_id: str) -> Optional[Path]:
    """Safely get output directory for a run_id"""
    if not validate_run_id(run_id):
        return None
    output_dir = OUTPUT_DIR / f"analysis_{run_id}"
    return output_dir if output_dir.exists() else None


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "version": "2.0.0",
        "uploads_count": len(list(UPLOAD_DIR.glob("*.glb"))),
        "outputs_count": len(list(OUTPUT_DIR.glob("analysis_*")))
    }


@app.post("/analyze")
async def analyze_room(
    file: UploadFile = File(...),
    enable_outside_views: bool = Form(False),
    conf_threshold: float = Form(0.25),
    fusion_distance: float = Form(0.45)
):
    """
    Analyze a 3D room model
    Returns a unique run_id that must be stored by the client for retrieving results
    """
    upload_path = None
    output_dir = None
    
    try:
        # Validate file
        if not file.filename.endswith(".glb"):
            raise HTTPException(status_code=400, detail="Only GLB files are supported")
        
        # Read file with size limit
        file_content = await file.read()
        file_size_mb = len(file_content) / (1024 * 1024)
        
        if file_size_mb > MAX_UPLOAD_SIZE_MB:
            raise HTTPException(
                status_code=413, 
                detail=f"File too large. Maximum size: {MAX_UPLOAD_SIZE_MB}MB"
            )
        
        logger.info(f"Processing upload: {file.filename} ({file_size_mb:.2f}MB)")
        
        # Generate unique run ID
        run_id = generate_run_id()
        upload_path = UPLOAD_DIR / f"room_{run_id}.glb"
        output_dir = OUTPUT_DIR / f"analysis_{run_id}"
        
        # Ensure output directory exists
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save uploaded file
        with open(upload_path, "wb") as f:
            f.write(file_content)
        
        logger.info(f"File saved: {upload_path}")
        
        # Configure pipeline
        config = PipelineConfig(
            debug_mode=False,
            output_dir=str(output_dir)
        )
        config.detection.conf_threshold = conf_threshold
        
        # Initialize pipeline
        pipeline = InteriorAnalysisPipeline(config)
        
        # Configure camera planner
        from camera_planner import CameraPlanner
        pipeline.camera_planner = CameraPlanner(
            config, 
            enable_outside_views=enable_outside_views
        )
        
        # Configure fusion
        from multi_view_fusion import MultiViewFusion
        pipeline.fusion = MultiViewFusion(distance_threshold=fusion_distance)
        
        logger.info(f"Starting analysis for run_id: {run_id}")
        
        # Run analysis
        result = pipeline.run(str(upload_path), output_dir=str(output_dir))
        
        if not result:
            raise HTTPException(status_code=500, detail="Analysis pipeline failed")
        
        # Prepare response
        response = {
            "status": "success",
            "run_id": run_id,  # CRITICAL: Client must store this
            "processing_time": result.processing_time,
            "output_dir": str(output_dir),
            "total_objects": len(result.detections),
            "unique_objects": len(result.detections),
            "room_metrics": {
                "length_m": result.room_metrics.dimensions_m[0],
                "width_m": result.room_metrics.dimensions_m[1],
                "height_m": result.room_metrics.dimensions_m[2],
                "length_ft": result.room_metrics.dimensions_ft[0],
                "width_ft": result.room_metrics.dimensions_ft[1],
                "height_ft": result.room_metrics.dimensions_ft[2],
                "floor_area_m2": result.room_metrics.floor_area_m2,
                "floor_area_ft2": result.room_metrics.floor_area_ft2,
                "volume_m3": result.room_metrics.volume_m3,
                "volume_ft3": result.room_metrics.volume_ft3,
                "aspect_ratio": result.room_metrics.dimensions_m[0] / max(result.room_metrics.dimensions_m[1], 1e-6),
                "room_type": _get_room_type(result.room_metrics)
            },
            "objects": result.detections,
            "camera_views": len(result.camera_configs)
        }
        
        # Save response for later retrieval
        with open(output_dir / "api_response.json", "w") as f:
            json.dump(response, f, indent=2, default=str)
        
        logger.info(f"Analysis complete for run_id: {run_id}")
        
        return response
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Analysis error: {e}")
        logger.error(traceback.format_exc())
        
        # Cleanup on failure
        if upload_path and upload_path.exists():
            upload_path.unlink()
        if output_dir and output_dir.exists():
            shutil.rmtree(output_dir)
        
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


def _get_room_type(room_metrics):
    """Determine room type from dimensions"""
    l, w, h = room_metrics.dimensions_m
    aspect_ratio = l / w if w > 0 else 1
    
    if aspect_ratio > 3:
        return "Corridor/Hallway"
    elif aspect_ratio > 1.5:
        return "Rectangular Room"
    else:
        return "Square Room"


@app.get("/download/report/{run_id}")
async def download_report(run_id: str):
    """Download analysis report for specific run_id"""
    output_dir = get_output_dir(run_id)
    if not output_dir:
        raise HTTPException(status_code=404, detail="Run ID not found or expired")
    
    report_path = output_dir / "detailed_analysis_report.txt"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Report file not found")
    
    return FileResponse(
        report_path,
        media_type="text/plain",
        filename=f"analysis_report_{run_id}.txt"
    )


@app.get("/download/inventory/{run_id}")
async def download_inventory(run_id: str):
    """Download object inventory for specific run_id"""
    output_dir = get_output_dir(run_id)
    if not output_dir:
        raise HTTPException(status_code=404, detail="Run ID not found or expired")
    
    inventory_path = output_dir / "object_inventory.txt"
    if not inventory_path.exists():
        raise HTTPException(status_code=404, detail="Inventory file not found")
    
    return FileResponse(
        inventory_path,
        media_type="text/plain",
        filename=f"object_inventory_{run_id}.txt"
    )


@app.get("/download/all/{run_id}")
async def download_all(run_id: str):
    """Download all results as ZIP for specific run_id"""
    output_dir = get_output_dir(run_id)
    if not output_dir:
        raise HTTPException(status_code=404, detail="Run ID not found or expired")
    
    # Create ZIP in memory
    zip_buffer = io.BytesIO()
    
    try:
        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
            for file_path in output_dir.rglob('*'):
                if file_path.is_file():
                    arcname = file_path.relative_to(output_dir)
                    zip_file.write(file_path, arcname)
        
        zip_buffer.seek(0)
        
        return StreamingResponse(
            zip_buffer,
            media_type="application/zip",
            headers={"Content-Disposition": f"attachment; filename=analysis_{run_id}.zip"}
        )
    except Exception as e:
        logger.error(f"ZIP creation error: {e}")
        raise HTTPException(status_code=500, detail="Failed to create ZIP file")


@app.get("/renders/{run_id}")
async def list_renders(run_id: str):
    """List all rendered images for specific run_id"""
    output_dir = get_output_dir(run_id)
    if not output_dir:
        raise HTTPException(status_code=404, detail="Run ID not found or expired")
    
    renders_dir = output_dir / "renders"
    if not renders_dir.exists():
        return []
    
    renders = []
    for img_path in sorted(renders_dir.glob("*.png")):
        if "_depth" not in img_path.name and "_detected" not in img_path.name:
            renders.append({
                "filename": img_path.name,
                "description": img_path.stem.replace('_', ' ').title()
            })
    
    return renders


@app.get("/renders/{run_id}/{filename}")
async def get_render(run_id: str, filename: str):
    """Get specific rendered image for run_id"""
    output_dir = get_output_dir(run_id)
    if not output_dir:
        raise HTTPException(status_code=404, detail="Run ID not found or expired")
    
    # Prevent directory traversal attacks
    if ".." in filename or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    
    render_path = output_dir / "renders" / filename
    if not render_path.exists() or not render_path.is_file():
        raise HTTPException(status_code=404, detail="Render file not found")
    
    return FileResponse(render_path, media_type="image/png")


@app.get("/results/{run_id}")
async def get_results(run_id: str):
    """Get analysis results for specific run_id"""
    output_dir = get_output_dir(run_id)
    if not output_dir:
        raise HTTPException(status_code=404, detail="Run ID not found or expired")
    
    response_path = output_dir / "api_response.json"
    if not response_path.exists():
        raise HTTPException(status_code=404, detail="Results not found")
    
    try:
        with open(response_path, 'r') as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Error loading results: {e}")
        raise HTTPException(status_code=500, detail="Failed to load results")


@app.delete("/cleanup/{run_id}")
async def cleanup_run(run_id: str):
    """Manually cleanup specific run"""
    output_dir = get_output_dir(run_id)
    if not output_dir:
        raise HTTPException(status_code=404, detail="Run ID not found")
    
    try:
        # Remove upload file
        upload_path = UPLOAD_DIR / f"room_{run_id}.glb"
        if upload_path.exists():
            upload_path.unlink()
        
        # Remove output directory
        if output_dir.exists():
            shutil.rmtree(output_dir)
        
        logger.info(f"Cleaned up run_id: {run_id}")
        return {"status": "success", "message": f"Cleaned up {run_id}"}
    
    except Exception as e:
        logger.error(f"Cleanup error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
async def root():
    """API root endpoint"""
    return {
        "name": "3D Room Analysis API",
        "version": "2.0.0",
        "status": "running",
        "multi_user": True,
        "max_file_size_mb": MAX_UPLOAD_SIZE_MB,
        "file_retention_hours": MAX_FILE_AGE_HOURS,
        "endpoints": {
            "health": "/health",
            "analyze": "/analyze (POST) - Returns run_id",
            "download_report": "/download/report/{run_id}",
            "download_inventory": "/download/inventory/{run_id}",
            "download_all": "/download/all/{run_id}",
            "list_renders": "/renders/{run_id}",
            "get_render": "/renders/{run_id}/{filename}",
            "results": "/results/{run_id}",
            "cleanup": "/cleanup/{run_id} (DELETE)"
        },
        "notes": "All endpoints require run_id from /analyze response"
    }


if __name__ == "__main__":
    print("\n" + "="*70)
    print("🚀 Starting 3D Room Analysis API Server (Production Multi-User)")
    print("="*70)
    print(f"\nServer: http://localhost:8000")
    print(f"API Docs: http://localhost:8000/docs")
    print(f"Max Upload: {MAX_UPLOAD_SIZE_MB}MB")
    print(f"File Retention: {MAX_FILE_AGE_HOURS} hours")
    print(f"Auto-cleanup: Every {CLEANUP_INTERVAL_MINUTES} minutes")
    print("\nPress Ctrl+C to stop\n")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )##