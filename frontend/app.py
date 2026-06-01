import streamlit as st
import requests
import io
from PIL import Image

# Configuration targeting your running FastAPI backend
BACKEND_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Custom Teachable Machine", layout="wide")
st.title("🤖 Build Your Own Teachable Machine")
st.write("Train a custom image classification model instantly using your webcam or uploaded files!")

# Initialize state checkpoints to hide testing controls until model is trained
if "model_trained" not in st.session_state:
    st.session_state.model_trained = False

# Setup Layout Columns: Left side for Data Gathering, Right side for Training/Testing
col1, col2 = st.columns([1, 1])

with col1:
    st.header("1. Collect Dataset Samples")
    
    # Text field input for custom label definition
    class_name = st.text_input("Enter Class Label Name (e.g., Apple, Banana, Neutral):", "").strip()
    
    # Input options selection
    input_method = st.radio("Choose Input Type:", ["Webcam Capture", "Batch File Upload"])
    
    captured_images = []
    
    if input_method == "Webcam Capture":
        # Interactive webcam frame grabber
        img_file = st.camera_input("Take photos for the current class label")
        if img_file:
            captured_images.append(img_file)
    else:
        # File drag-and-drop utility
        uploaded_files = st.file_uploader("Upload images:", accept_multiple_files=True, type=["png", "jpg", "jpeg"])
        if uploaded_files:
            captured_images = uploaded_files

    # Upload mechanism executing network HTTP requests to FastAPI
    if st.button("📤 Upload Samples to Backend"):
        if not class_name:
            st.error("Please provide a valid class label name before uploading.")
        elif not captured_images:
            st.error("Please capture or upload at least one image sample first.")
        else:
            with st.spinner(f"Uploading samples to class '{class_name}'..."):
                try:
                    # Format multipart/form-data for image batch transfer
                    files_payload = [("files", (f.name, f.read(), f.type)) for f in captured_images]
                    data_payload = {"class_name": class_name}
                    
                    response = requests.post(f"{BACKEND_URL}/upload-sample", data=data_payload, files=files_payload)
                    
                    if response.status_code == 200:
                        st.success(response.json().get("message", "Samples successfully uploaded!"))
                    else:
                        st.error(f"Upload Failed: {response.json().get('detail', 'Unknown error occurred')}")
                except Exception as e:
                    st.error(f"Could not connect to FastAPI server: {str(e)}")

with col2:
    st.header("2. Train & Test Model")
    
    # Trigger the model compilation endpoint 
    if st.button("🏋️‍♂️ Run Training Execution Cycle", use_container_width=True):
        with st.spinner("Backend training model via Transfer Learning... Please wait..."):
            try:
                response = requests.post(f"{BACKEND_URL}/train")
                if response.status_code == 200:
                    st.success(response.json().get("message", "Model trained!"))
                    st.session_state.model_trained = True  # Toggle state checkpoint validation variable
                else:
                    st.warning(f"Training Halt: {response.json().get('detail')}")
                    st.session_state.model_trained = False
            except Exception as e:
                st.error(f"Connection to backend failed: {str(e)}")
                
    st.markdown("---")
    
    # State Checkpoint - Keep prediction features locked away until training completes
    if not st.session_state.model_trained:
        st.info("💡 Once you upload at least 2 distinct classes and hit 'Run Training', live prediction testing components will unlock here.")
    else:
        st.subheader("🔮 Live Real-Time Testing")
        
        # Radio button setup allowing switching between file loading or live snapshots
        test_input_method = st.radio(
            "Select Testing Input Method:",
            ["📁 Upload Image File", "📷 Use Live Webcam Snapshot"],
            key="test_input_selector"
        )
        
        test_image_bytes = None
        test_filename = "test_image.jpg"
        test_mime_type = "image/jpeg"
        
        # Option A: Local File System Upload
        if test_input_method == "📁 Upload Image File":
            test_file = st.file_uploader(
                "Upload a brand new image to test classification predictions:", 
                type=["png", "jpg", "jpeg"], 
                key="test_uploader"
            )
            if test_file:
                test_image_bytes = test_file.read()
                test_filename = test_file.name
                test_mime_type = test_file.type
                
                # Render a preview widget for confirmation
                st.image(test_image_bytes, caption="Uploaded Testing Sample", width=250)
                
        # Option B: Real-Time Live Testing Webcam View
        else:
            test_cam_file = st.camera_input("Capture live view snapshot to classify:", key="testing_camera")
            if test_cam_file:
                test_image_bytes = test_cam_file.read()
                test_filename = "live_snapshot.jpg"
                test_mime_type = "image/jpeg"
        
        # If an image has been successfully retrieved from either selection interface, execute validation
        if test_image_bytes:
            with st.spinner("Analyzing image features..."):
                try:
                    # Construct a pristine files payload matching Option A formatting perfectly
                    files = {"file": (test_filename, test_image_bytes, test_mime_type)}
                    response = requests.post(f"{BACKEND_URL}/predict", files=files)
                    
                    if response.status_code == 200:
                        res_data = response.json()
                        top_prediction = res_data.get("prediction")
                        confidence_scores = res_data.get("confidence_scores", {})
                        
                        st.markdown(f"### Predicted Class: **{top_prediction}**")
                        st.write("#### Confidence Distribution Profile:")
                        
                        # Generate clean chart visualization output 
                        st.bar_chart(confidence_scores)
                        
                    else:
                        st.error(f"Prediction Error: {response.json().get('detail')}")
                except Exception as e:
                    st.error(f"Error communicating with prediction api: {str(e)}")