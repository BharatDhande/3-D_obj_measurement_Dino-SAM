# streamlit_app.py - Production Ready Multi-User Version
import streamlit as st
import requests
import time
from pathlib import Path
import io
from datetime import datetime

# FastAPI backend URL
API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="3D Room Analysis System",
    page_icon="🏠",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        padding: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #555;
        text-align: center;
        padding-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .error-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        color: #721c24;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        color: #856404;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .run-id-box {
        background-color: #e7f3ff;
        border: 2px solid #1f77b4;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
        font-family: monospace;
        font-size: 1.1rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'run_id' not in st.session_state:
    st.session_state.run_id = None
if 'analysis_result' not in st.session_state:
    st.session_state.analysis_result = None
if 'has_results' not in st.session_state:
    st.session_state.has_results = False

# Title
st.markdown('<div class="main-header">🏠 Advanced 3D Room Analysis System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">AI-Powered Interior Measurement & Object Detection</div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/25/25694.png", width=100)
    st.title("Navigation")
    page = st.radio("Go to", ["Upload & Analyze", "Results Viewer", "About"])
    
    st.divider()
    st.markdown("### System Status")
    
    # Check API health
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        if response.status_code == 200:
            health_data = response.json()
            st.success("✅ API Connected")
            st.caption(f"Version: {health_data.get('version', 'Unknown')}")
            st.caption(f"Active analyses: {health_data.get('outputs_count', 0)}")
        else:
            st.error("❌ API Error")
    except Exception as e:
        st.error("❌ API Offline")
        st.caption(str(e))
    
    st.divider()
    
    # Current Run ID display
    if st.session_state.run_id:
        st.markdown("### Current Session")
        st.info(f"Run ID: `{st.session_state.run_id[:16]}...`")
        if st.button("🗑️ Clear Session", use_container_width=True):
            st.session_state.run_id = None
            st.session_state.analysis_result = None
            st.session_state.has_results = False
            st.rerun()
    
    st.divider()
    st.markdown("### Features")
    st.markdown("""
    - 📏 Room Measurements
    - 🔍 Object Detection
    - 📊 Multi-View Fusion
    - 📈 Spatial Analysis
    - 📄 Detailed Reports
    """)

# ============================================================================
# PAGE 1: UPLOAD & ANALYZE
# ============================================================================
if page == "Upload & Analyze":
    st.header("📤 Upload GLB File for Analysis")
    
    # Show warning if previous session exists
    if st.session_state.run_id and st.session_state.has_results:
        st.markdown(f"""
        <div class="warning-box">
            <strong>⚠️ Active Session Detected</strong><br>
            You have results from a previous analysis (Run ID: <code>{st.session_state.run_id[:20]}...</code>)<br>
            Uploading a new file will start a new session.
        </div>
        """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.info("Upload a 3D room model in GLB format (Polycam, RoomScan, etc.)")
        uploaded_file = st.file_uploader(
            "Choose a GLB file",
            type=['glb'],
            help="Upload your 3D room scan in GLB format (Max 500MB)"
        )
        
        if uploaded_file:
            file_size = len(uploaded_file.getvalue()) / (1024 * 1024)
            if file_size > 500:
                st.error(f"❌ File too large: {file_size:.2f} MB. Maximum size is 500 MB.")
            else:
                st.success(f"✅ File uploaded: {uploaded_file.name} ({file_size:.2f} MB)")
    
    with col2:
        st.markdown("### Settings")
        
        enable_outside_views = st.checkbox(
            "Enable Outside Views",
            value=False,
            help="Include camera views from outside room boundaries"
        )
        
        conf_threshold = st.slider(
            "Detection Confidence",
            min_value=0.1,
            max_value=0.9,
            value=0.25,
            step=0.05,
            help="Minimum confidence for object detection"
        )
        
        fusion_distance = st.slider(
            "Fusion Distance (m)",
            min_value=0.1,
            max_value=1.0,
            value=0.45,
            step=0.05,
            help="Distance threshold for multi-view fusion"
        )
    
    st.divider()
    
    # Analysis button
    if uploaded_file and len(uploaded_file.getvalue()) / (1024 * 1024) <= 500:
        if st.button("🚀 Start Analysis", type="primary", use_container_width=True):
            
            # Create progress indicators
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            try:
                status_text.text("📤 Uploading file to server...")
                progress_bar.progress(10)
                
                files = {'file': (uploaded_file.name, uploaded_file.getvalue(), 'model/gltf-binary')}
                data = {
                    'enable_outside_views': enable_outside_views,
                    'conf_threshold': conf_threshold,
                    'fusion_distance': fusion_distance
                }
                
                status_text.text("🔄 Starting analysis pipeline...")
                progress_bar.progress(20)
                
                # Make API request with timeout
                response = requests.post(
                    f"{API_URL}/analyze",
                    files=files,
                    data=data,
                    timeout=600
                )
                
                if response.status_code == 200:
                    result = response.json()
                    
                    progress_bar.progress(100)
                    status_text.text("✅ Analysis Complete!")
                    
                    # CRITICAL: Store run_id in session state
                    st.session_state.run_id = result.get('run_id')
                    st.session_state.analysis_result = result
                    st.session_state.has_results = True
                    
                    time.sleep(1)
                    
                    # Display Run ID prominently
                    st.markdown(f"""
                    <div class="run-id-box">
                        <strong>📋 Your Session ID (save this!):</strong><br>
                        <span style="font-size: 1.3rem; color: #1f77b4;">{st.session_state.run_id}</span>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Success message
                    st.markdown(f"""
                    <div class="success-box">
                        <h3>✅ Analysis Successful!</h3>
                        <p><strong>Processing Time:</strong> {result.get('processing_time', 0):.1f} seconds</p>
                        <p><strong>Objects Detected:</strong> {result.get('total_objects', 0)}</p>
                        <p><strong>Unique Objects:</strong> {result.get('unique_objects', 0)}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Show quick stats
                    st.subheader("Quick Results")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    
                    room_info = result.get('room_metrics', {})
                    
                    with col1:
                        st.metric(
                            "Room Length",
                            f"{room_info.get('length_m', 0):.2f} m",
                            f"{room_info.get('length_ft', 0):.1f} ft"
                        )
                    
                    with col2:
                        st.metric(
                            "Room Width",
                            f"{room_info.get('width_m', 0):.2f} m",
                            f"{room_info.get('width_ft', 0):.1f} ft"
                        )
                    
                    with col3:
                        st.metric(
                            "Floor Area",
                            f"{room_info.get('floor_area_m2', 0):.2f} m²",
                            f"{room_info.get('floor_area_ft2', 0):.1f} ft²"
                        )
                    
                    with col4:
                        st.metric(
                            "Unique Objects",
                            result.get('unique_objects', 0)
                        )
                    
                    # Download buttons
                    st.subheader("📥 Download Results")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        try:
                            report_response = requests.get(
                                f"{API_URL}/download/report/{st.session_state.run_id}",
                                timeout=10
                            )
                            if report_response.status_code == 200:
                                st.download_button(
                                    "📄 Download Report",
                                    report_response.content,
                                    f"analysis_report_{st.session_state.run_id}.txt",
                                    "text/plain",
                                    use_container_width=True
                                )
                        except:
                            st.button("📄 Report (unavailable)", disabled=True, use_container_width=True)
                    
                    with col2:
                        try:
                            inv_response = requests.get(
                                f"{API_URL}/download/inventory/{st.session_state.run_id}",
                                timeout=10
                            )
                            if inv_response.status_code == 200:
                                st.download_button(
                                    "📋 Download Inventory",
                                    inv_response.content,
                                    f"object_inventory_{st.session_state.run_id}.txt",
                                    "text/plain",
                                    use_container_width=True
                                )
                        except:
                            st.button("📋 Inventory (unavailable)", disabled=True, use_container_width=True)
                    
                    with col3:
                        try:
                            zip_response = requests.get(
                                f"{API_URL}/download/all/{st.session_state.run_id}",
                                timeout=30
                            )
                            if zip_response.status_code == 200:
                                st.download_button(
                                    "📦 Download All Files",
                                    zip_response.content,
                                    f"analysis_{st.session_state.run_id}.zip",
                                    "application/zip",
                                    use_container_width=True
                                )
                        except:
                            st.button("📦 All Files (unavailable)", disabled=True, use_container_width=True)
                    
                    st.info("👉 Go to 'Results Viewer' to see detailed analysis")
                    
                else:
                    error_detail = "Unknown error"
                    try:
                        error_detail = response.json().get('detail', response.text)
                    except:
                        error_detail = response.text
                    
                    st.markdown(f"""
                    <div class="error-box">
                        <h3>❌ Analysis Failed</h3>
                        <p>{error_detail}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
            except requests.exceptions.Timeout:
                st.error("⏱️ Request timeout. The analysis is taking too long. Please try with a smaller file.")
            except requests.exceptions.ConnectionError:
                st.error("🔌 Cannot connect to API server. Please ensure the server is running.")
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                with st.expander("Show error details"):
                    import traceback
                    st.code(traceback.format_exc())

# ============================================================================
# PAGE 2: RESULTS VIEWER
# ============================================================================
elif page == "Results Viewer":
    st.header("📊 Analysis Results Viewer")
    
    if not st.session_state.has_results or not st.session_state.run_id:
        st.warning("⚠️ No analysis results available. Please upload and analyze a GLB file first.")
        
        # Option to load results by run_id
        st.divider()
        st.subheader("Load Previous Results")
        
        col1, col2 = st.columns([3, 1])
        with col1:
            manual_run_id = st.text_input(
                "Enter Run ID",
                placeholder="YYYYMMDD_HHMMSS_XXXXXXXX",
                help="Enter your session's run ID to load previous results"
            )
        with col2:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Load Results", type="primary", use_container_width=True):
                if manual_run_id:
                    try:
                        # Try to fetch results
                        response = requests.get(f"{API_URL}/results/{manual_run_id}", timeout=10)
                        if response.status_code == 200:
                            st.session_state.run_id = manual_run_id
                            st.session_state.analysis_result = response.json()
                            st.session_state.has_results = True
                            st.success("✅ Results loaded successfully!")
                            st.rerun()
                        else:
                            st.error("❌ Run ID not found or expired")
                    except Exception as e:
                        st.error(f"❌ Error loading results: {str(e)}")
                else:
                    st.warning("Please enter a run ID")
    
    else:
        result = st.session_state.analysis_result
        run_id = st.session_state.run_id
        
        # Display current run ID
        st.markdown(f"""
        <div class="run-id-box">
            <strong>Current Session ID:</strong> <code>{run_id}</code>
        </div>
        """, unsafe_allow_html=True)
        
        # Tabs for different views
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📏 Room Overview",
            "🔍 Object List",
            "🖼️ Rendered Views",
            "📊 Statistics",
            "📄 Reports"
        ])
        
        with tab1:
            st.subheader("Room Dimensions & Specifications")
            
            room = result.get('room_metrics', {})
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### Metric Measurements")
                st.markdown(f"""
                - **Length:** {room.get('length_m', 0):.3f} m
                - **Width:** {room.get('width_m', 0):.3f} m
                - **Height:** {room.get('height_m', 0):.3f} m
                - **Floor Area:** {room.get('floor_area_m2', 0):.2f} m²
                - **Volume:** {room.get('volume_m3', 0):.2f} m³
                """)
            
            with col2:
                st.markdown("### Imperial Measurements")
                st.markdown(f"""
                - **Length:** {room.get('length_ft', 0):.2f} ft ({room.get('length_ft', 0)*12:.1f} in)
                - **Width:** {room.get('width_ft', 0):.2f} ft ({room.get('width_ft', 0)*12:.1f} in)
                - **Height:** {room.get('height_ft', 0):.2f} ft ({room.get('height_ft', 0)*12:.1f} in)
                - **Floor Area:** {room.get('floor_area_ft2', 0):.1f} ft²
                - **Volume:** {room.get('volume_ft3', 0):.1f} ft³
                """)
            
            st.divider()
            
            st.markdown(f"""
            ### Room Characteristics
            - **Aspect Ratio:** {room.get('aspect_ratio', 1):.2f}:1
            - **Room Type:** {room.get('room_type', 'Unknown')}
            """)
        
        with tab2:
            st.subheader("Detected Objects")
            
            objects = result.get('objects', [])
            
            if objects:
                # Filter options
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    search = st.text_input("🔍 Search objects", "")
                
                with col2:
                    sort_by = st.selectbox("Sort by", ["Confidence", "Size", "Name"])
                
                # Display objects
                for i, obj in enumerate(objects):
                    if search.lower() in obj['class'].lower() or search == "":
                        with st.expander(f"{i+1}. {obj['class'].upper()} - Confidence: {obj['confidence']:.3f}"):
                            
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                st.markdown("**Metric Measurements:**")
                                meas = obj['measurements']
                                st.write(f"- Width: {meas['width_m']:.3f} m")
                                st.write(f"- Height: {meas['height_m']:.3f} m")
                                st.write(f"- Depth: {meas['depth_m']:.3f} m")
                                st.write(f"- Real Length: {meas['real_length_m']:.3f} m")
                            
                            with col2:
                                st.markdown("**Imperial Measurements:**")
                                st.write(f"- Width: {meas['width_ft']:.2f} ft ({meas['width_ft']*12:.1f} in)")
                                st.write(f"- Height: {meas['height_ft']:.2f} ft ({meas['height_ft']*12:.1f} in)")
                                st.write(f"- Depth: {meas['depth_ft']:.2f} ft ({meas['depth_ft']*12:.1f} in)")
                                st.write(f"- Real Length: {meas['real_length_ft']:.2f} ft ({meas['real_length_ft']*12:.1f} in)")
                            
                            st.markdown("**3D Position:**")
                            st.write(f"X: {meas['position_m'][0]:.3f} m, Y: {meas['position_m'][1]:.3f} m, Z: {meas['position_m'][2]:.3f} m")
                            
                            if 'count_views' in obj:
                                st.info(f"🔗 Fused from {obj['count_views']} views: {', '.join(obj.get('all_views', []))}")
            else:
                st.warning("No objects detected")
        
        with tab3:
            st.subheader("Rendered Camera Views")
            
            try:
                images_response = requests.get(f"{API_URL}/renders/{run_id}", timeout=10)
                
                if images_response.status_code == 200:
                    images = images_response.json()
                    
                    if images:
                        cols = st.columns(2)
                        
                        for idx, img_info in enumerate(images):
                            with cols[idx % 2]:
                                try:
                                    st.image(
                                        f"{API_URL}/renders/{run_id}/{img_info['filename']}?t={time.time()}",
                                        caption=img_info["description"],
                                        use_container_width=True
                                    )
                                except Exception as e:
                                    st.error(f"Failed to load {img_info['filename']}")
                    else:
                        st.info("No rendered views available for this analysis")
                else:
                    st.warning("Could not load rendered views")
            
            except Exception as e:
                st.error(f"Error loading renders: {str(e)}")
        
        with tab4:
            st.subheader("Statistical Analysis")
            
            # Object count by type
            object_counts = {}
            for obj in result.get('objects', []):
                cls = obj['class']
                object_counts[cls] = object_counts.get(cls, 0) + 1
            
            if object_counts:
                st.bar_chart(object_counts)
            else:
                st.info("No objects to display")
            
            st.divider()
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total Objects", result.get('total_objects', 0))
            
            with col2:
                st.metric("Unique Objects", result.get('unique_objects', 0))
            
            with col3:
                st.metric("Object Types", len(object_counts))
        
        with tab5:
            st.subheader("Download Reports")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                try:
                    report_response = requests.get(f"{API_URL}/download/report/{run_id}", timeout=10)
                    if report_response.status_code == 200:
                        st.download_button(
                            "📄 Download Report",
                            report_response.content,
                            f"report_{run_id}.txt",
                            "text/plain",
                            use_container_width=True
                        )
                        if st.button("👁️ Preview Report", use_container_width=True):
                            st.text_area("Full Analysis Report", report_response.text, height=400)
                except:
                    st.button("📄 Report (unavailable)", disabled=True, use_container_width=True)
            
            with col2:
                try:
                    inv_response = requests.get(f"{API_URL}/download/inventory/{run_id}", timeout=10)
                    if inv_response.status_code == 200:
                        st.download_button(
                            "📋 Download Inventory",
                            inv_response.content,
                            f"inventory_{run_id}.txt",
                            "text/plain",
                            use_container_width=True
                        )
                        if st.button("👁️ Preview Inventory", use_container_width=True):
                            st.text_area("Object Inventory", inv_response.text, height=400)
                except:
                    st.button("📋 Inventory (unavailable)", disabled=True, use_container_width=True)
            
            with col3:
                try:
                    zip_response = requests.get(f"{API_URL}/download/all/{run_id}", timeout=30)
                    if zip_response.status_code == 200:
                        st.download_button(
                            "📦 Download All Results",
                            zip_response.content,
                            f"analysis_{run_id}.zip",
                            "application/zip",
                            use_container_width=True
                        )
                except:
                    st.button("📦 All Files (unavailable)", disabled=True, use_container_width=True)

# ============================================================================
# PAGE 3: ABOUT
# ============================================================================
elif page == "About":
    st.header("ℹ️ About This System")
    
    st.markdown("""
    ## Advanced 3D Room Analysis System
    
    This application uses state-of-the-art AI and computer vision to analyze 3D room models.
    
    ### Features:
    
    #### 🏠 Room Analysis
    - Accurate dimensional measurements
    - Floor area and volume calculations
    - Room type classification
    - Both metric and imperial units
    
    #### 🔍 Object Detection
    - GroundingDINO + SAM for high accuracy
    - Furniture and fixture detection
    - Real 3D measurements from depth maps
    - Multi-view fusion to remove duplicates
    
    #### 📊 Reports
    - Detailed text reports
    - Object inventory with measurements
    - Visualizations and rendered views
    - Spatial distribution analysis
    
    ### Technology Stack:
    
    - **Backend:** FastAPI
    - **Frontend:** Streamlit
    - **3D Processing:** Trimesh, PyRender
    - **AI Detection:** GroundingDINO, SAM
    - **Depth Estimation:** Advanced computer vision
    
    ### Supported Formats:
    
    - GLB files from Polycam
    - GLB files from RoomScan
    - Any GLB 3D room model
    
    ### Multi-User Production Features:
    
    - ✅ Unique session IDs for each analysis
    - ✅ Isolated user data
    - ✅ Automatic file cleanup (24 hours)
    - ✅ Concurrent request handling
    - ✅ Error recovery and resource cleanup
    - ✅ 500MB maximum file size
    
    ### Usage Tips:
    
    1. Upload a high-quality 3D scan (max 500MB)
    2. **Save your Run ID** - you'll need it to access results
    3. Adjust detection settings if needed
    4. Wait for analysis to complete
    5. View results in the Results Viewer
    6. Download reports before they expire (24 hours)
    
    ---
    
    **Version:** 2.0.0 (Production Multi-User)  
    **Last Updated:** January 2025
    """)
    
    st.divider()
    
    st.markdown("""
    ### 📞 Support
    
    For issues or questions, please contact the development team.
    
    ### ⚠️ Important Notes
    
    - Files are automatically deleted after 24 hours
    - Save your Run ID to access results later
    - Maximum upload size: 500MB
    - Analysis time varies by model complexity
    """)

# Footer
st.divider()
st.markdown(f"""
<div style='text-align: center; color: #888; padding: 2rem;'>
    <p>Advanced 3D Room Analysis System v2.0.0 (Production)</p>
    <p>Powered by AI & Computer Vision | Multi-User Ready</p>
    {f"<p style='font-size: 0.8rem; color: #aaa;'>Current Session: {st.session_state.run_id}</p>" if st.session_state.run_id else ""}
</div>
""", unsafe_allow_html=True)  ###