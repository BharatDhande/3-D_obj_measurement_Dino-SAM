# main.py
#!/usr/bin/env python3
"""
Advanced Room Interior Analyzer
Modular pipeline for analyzing 3D room models
"""

import os
import sys
from datetime import datetime

# Import the pipeline
from pipeline import InteriorAnalysisPipeline
from config import PipelineConfig

def main():
    """Main entry point"""
    print("\n" + "="*80)
    print(" " * 20 + "ADVANCED ROOM INTERIOR ANALYZER")
    print(" " * 15 + "Modular Pipeline Version")
    print("="*80 + "\n")
    
    # Configuration
    config = PipelineConfig(
        debug_mode=False,
        output_dir="room_analysis"
    )
    
    # Get GLB file path
    glb_file = r"D:\test\GLB\refugee.glb"
    if not glb_file:
        return
    
    # Create pipeline
    pipeline = InteriorAnalysisPipeline(config)
    
    try:
        # Run analysis
        result = pipeline.run(glb_file)
        
        if result:
            print("\n" + "="*80)
            print("✅ ANALYSIS SUCCESSFUL!")
            print("="*80)
            print(f"\n📁 Check the output directory for results:")
            print(f"   • detailed_analysis_report.txt")
            print(f"   • advanced_visualization.png")
            print(f"   • object_inventory.txt")
            print(f"   • renders/ (all camera views)")
        else:
            print("\n❌ Analysis failed.")
            
    except KeyboardInterrupt:
        print("\n\n❌ Analysis interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ ERROR during analysis:")
        print(f"   {type(e).__name__}: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

def get_glb_file_path():
    """Get GLB file path from user"""
    # Try default path
    default_path = r"GLB\refugee.glb"
    
    if os.path.exists(default_path):
        glb_file = default_path
    else:
        print("📁 Please enter the path to your GLB file:")
        print("   (Example: C:\\Users\\Name\\Documents\\room.glb)")
        print("   (Example: /home/user/room.glb)")
        print()
        
        glb_file = input("GLB file path: ").strip().strip('"').strip("'")
        
        if not glb_file:
            print("\n❌ No file path provided.")
            return None
        
        if not os.path.exists(glb_file):
            print(f"\n❌ File not found: {glb_file}")
            return None
    
    # Verify file
    file_size = os.path.getsize(glb_file) / (1024 * 1024)
    print(f"\n📄 File: {os.path.basename(glb_file)}")
    print(f"📦 Size: {file_size:.2f} MB")
    print(f"📍 Path: {os.path.abspath(glb_file)}")
    
    # Confirm
    print("\n" + "="*80)
    proceed = input("Proceed with analysis? [Y/n]: ").strip().lower()
    
    if proceed and proceed not in ['y', 'yes', '']:
        print("\n❌ Analysis cancelled.")
        return None
    
    return glb_file

if __name__ == "__main__":
    # Suppress warnings
    import warnings
    warnings.filterwarnings('ignore')
    
    main()