import os
# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import logging
# Suppress absl logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)

import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import os

# Import our modules
from plant_module.predict_plant import predict_plant_disease, load_plant_model, PLANT_CLASSES
from animal_module.predict_animal import predict_animal_disease, load_animal_model, ANIMAL_CLASSES

# Page Config
st.set_page_config(
    page_title="AgroVet AI - Unified Disease Prediction",
    page_icon="🌱",
    layout="wide"
)

# Custom CSS for Premium Look
st.markdown("""
<style>
    /* Main container styling */
    .main {
        background-color: #f8fafc;
    }
    
    /* Global text color for better readability */
    h1, h2, h3, h5, h6, p, label {
        color: #1a202c !important;
    }
    
    /* Specific Title and Subtitle styling */
    .stHeadingContainer h1 {
        color: #2e7d32 !important;
        font-weight: 800 !important;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.05);
    }
    
    .stHeadingContainer h2, .stHeadingContainer h3 {
        color: #4a5568 !important;
    }

    /* Button styling */
    .stButton>button {
        width: 100%;
        border-radius: 12px;
        height: 3.5em;
        background: linear-gradient(135deg, #2e7d32 0%, #1b5e20 100%);
        color: white !important;
        font-weight: 600;
        border: none;
        box-shadow: 0 4px 6px rgba(46, 125, 50, 0.2);
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(46, 125, 50, 0.3);
        background: linear-gradient(135deg, #388e3c 0%, #2e7d32 100%);
        color: white !important;
    }
    
    /* Card/Box styling */
    .prediction-card {
        background-color: white;
        padding: 2.5rem;
        border-radius: 20px;
        box-shadow: 0 10px 25px rgba(0,0,0,0.05);
        margin-top: 1.5rem;
        border: 1px solid #e2e8f0;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background-color: #1a202c;
    }
    
    /* Expander styling */
    .st-ae {
        border-radius: 12px !important;
    }
</style>
""", unsafe_allow_html=True)

def main():
    st.sidebar.title("🛠️ System Status")
    plant_model_path = 'models/plant_model_v2.keras' if os.path.exists('models/plant_model_v2.keras') else ('models/plant_model.keras' if os.path.exists('models/plant_model.keras') else 'models/plant_model.h5')
    animal_model_path = 'models/animal_model.keras' if os.path.exists('models/animal_model.keras') else 'models/animal_model.h5'
    
    plant_model_exists = os.path.exists(plant_model_path)
    animal_model_exists = os.path.exists(animal_model_path)
    
    st.sidebar.markdown(f"**Plant Model:** {'🟢 Ready' if plant_model_exists else '🔴 Skeleton'}")
    st.sidebar.markdown(f"**Animal Model:** {'🟢 Ready' if animal_model_exists else '🔴 Skeleton'}")
    
    if not plant_model_exists or not animal_model_exists:
        st.sidebar.warning("Note: You are using skeleton models. Run 'python download_models.py' for real accuracy.")
        if st.sidebar.button("How to fix accuracy?"):
            st.sidebar.info("The current models are empty templates. You can either train them using the 'train_plant.py' script or download pre-trained weights.")

    st.title("🚜 AgroVet AI")
    st.subheader("Unified Animal & Plant Disease Prediction System")
    st.markdown("---")

    col1, col2 = st.columns([1, 1.2])

    with col1:
        st.markdown("### ⚙️ Settings")
        mode = st.selectbox("Select Prediction Category", ["Plant Disease", "Animal Disease"])
        
        uploaded_file = st.file_uploader(f"Upload {mode} Image...", type=["jpg", "jpeg", "png"])
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image Preview", use_column_width=True)
            
            predict_btn = st.button("🚀 Analyze & Predict", type="primary")

    with col2:
        st.markdown("### 📊 Prediction Result")
        
        if uploaded_file is not None and predict_btn:
            with st.spinner('🤖 AI Brain analyzing image patterns...'):
                try:
                    import time
                    time.sleep(1) # Visual effect
                    
                    if mode == "Plant Disease":
                        model = load_plant_model(plant_model_path)
                        if model:
                            disease, confidence, treatment = predict_plant_disease(model, image)
                        else:
                            st.error("Plant Model loading failed!")
                            return
                    else:
                        model = load_animal_model(animal_model_path)
                        if model:
                            disease, confidence, treatment = predict_animal_disease(model, image)
                        else:
                            st.error("Animal Model loading failed!")
                            return

                    # Display Results
                    st.success("Analysis Complete!")
                    st.markdown(f"""
                    <div class="prediction-card">
                        <h2 style='text-align: center; color: #2e7d32;'>{disease}</h2>
                        <div style='text-align: center;'>
                            <p style='font-size: 1.2em;'>Confidence Level: <b>{confidence*100:.2f}%</b></p>
                        </div>
                        <div style='background-color: #e8f5e9; padding: 15px; border-radius: 10px; border-left: 5px solid #2e7d32;'>
                            <h4 style='margin-top: 0;'>📝 Treatment Recommendation:</h4>
                            <p style='font-size: 1.1em;'>{treatment}</p>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    if confidence < 0.3:
                        st.warning("⚠️ Low confidence detected. This might be due to a placeholder model or low-quality image.")
                        
                except Exception as e:
                    st.error(f"Error during prediction: {e}")
        else:
            st.info("👈 Please upload an image and click 'Analyze' to begin.")

    # About Section
    st.markdown("---")
    with st.expander("ℹ️ About the Technology"):
        st.write("""
        AgroVet AI uses a state-of-the-art Convolutional Neural Network (CNN) architecture.
        - **Preprocessing:** Images are normalized and resized to 224x224.
        - **Inference:** The model extracts features like leaf color, texture, and lesion patterns.
        - **Database:** Treatments are mapped from agricultural best practices.
        """)

if __name__ == "__main__":
    main()
