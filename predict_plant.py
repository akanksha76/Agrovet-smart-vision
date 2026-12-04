import tensorflow as tf
import numpy as np
from PIL import Image

# Full 38 PlantVillage Classes
PLANT_CLASSES = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Blueberry___healthy", "Cherry_(including_sour)___Powdery_mildew", "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn_(maize)___Common_rust_", "Corn_(maize)___Northern_Leaf_Blight", "Corn_(maize)___healthy",
    "Grape___Black_rot", "Grape___Esca_(Black_Measles)", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)", "Peach___Bacterial_spot", "Peach___healthy",
    "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy",
    "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
    "Raspberry___healthy", "Soybean___healthy", "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch", "Strawberry___healthy",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight", "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot", "Tomato___Spider_mites Two-spotted_spider_mite", "Tomato___Target_Spot", "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus", "Tomato___healthy"
]

# Mapping for cleaner display and treatments
PLANT_TREATMENTS = {
    'Apple___Apple_scab': "Apply fungicides (sulfur or copper). Remove and destroy fallen leaves.",
    'Apple___Black_rot': "Prune out dead or diseased branches. Apply fungicide during bloom.",
    'Apple___Cedar_apple_rust': "Remove nearby red cedar trees. Apply fungicides in spring.",
    'Apple___healthy': "Plant is healthy! Maintain regular watering and nutrients.",
    'Blueberry___healthy': "Plant is healthy! Keep soil acidic and well-drained.",
    'Cherry_(including_sour)___Powdery_mildew': "Apply fungicides like sulfur or potassium bicarbonate. Improve air circulation.",
    'Cherry_(including_sour)___healthy': "Plant is healthy! Ensure good drainage and sunlight.",
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot': "Rotate crops and use resistant hybrids. Apply fungicides if severe.",
    'Corn_(maize)___Common_rust_': "Plant resistant corn varieties. Fungicides can be used in early stages.",
    'Corn_(maize)___Northern_Leaf_Blight': "Use resistant hybrids and rotate crops. Manage residue from previous crops.",
    'Corn_(maize)___healthy': "Corn is looking great! Monitor for pests.",
    'Grape___Black_rot': "Remove mummified grapes. Apply fungicides (myclobutanil) during early growth.",
    'Grape___Esca_(Black_Measles)': "Manage vine vigor. Prune during dry weather to avoid infection.",
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)': "Use fungicides and ensure proper spacing for airflow.",
    'Grape___healthy': "Vineyard is healthy! Continue pruning and monitoring.",
    'Orange___Haunglongbing_(Citrus_greening)': "Requires professional attention. Control psyllid populations and remove infected trees.",
    'Peach___Bacterial_spot': "Use resistant varieties. Apply copper-based sprays during dormancy.",
    'Peach___healthy': "Peach tree is healthy! Prune for sunlight penetration.",
    'Pepper,_bell___Bacterial_spot': "Use pathogen-free seeds. Avoid overhead irrigation. Copper sprays may help.",
    'Pepper,_bell___healthy': "Peppers are healthy! Keep soil moist but not soggy.",
    'Potato___Early_blight': "Maintain plant vigor. Apply fungicides containing chlorothalonil or mancozeb.",
    'Potato___Late_blight': "Destroy infected plants. Apply copper-based fungicides. Keep foliage dry.",
    'Potato___healthy': "Potatoes are healthy! Ensure proper hilling and drainage.",
    'Raspberry___healthy': "Raspberries are healthy! Prune old canes.",
    'Soybean___healthy': "Soybeans are healthy! Monitor for aphids.",
    'Squash___Powdery_mildew': "Use fungicides like neem oil or sulfur. Improve air circulation.",
    'Strawberry___Leaf_scorch': "Remove old leaves. Apply fungicides in early spring.",
    'Strawberry___healthy': "Strawberries are healthy! Mulch with straw.",
    'Tomato___Bacterial_spot': "Use copper sprays. Avoid handling plants when wet.",
    'Tomato___Early_blight': "Prune lower leaves. Apply chlorothalonil. Avoid overhead watering.",
    'Tomato___Late_blight': "Apply copper fungicides. Remove infected plants immediately.",
    'Tomato___Leaf_Mold': "Improve greenhouse ventilation. Avoid wetting foliage.",
    'Tomato___Septoria_leaf_spot': "Use fungicides and remove infected lower leaves. Crop rotation.",
    'Tomato___Spider_mites Two-spotted_spider_mite': "Use insecticidal soap or neem oil. Increase humidity.",
    'Tomato___Target_Spot': "Apply fungicides. Improve airflow and avoid overhead irrigation.",
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus': "Control whitefly populations. Use resistant varieties.",
    'Tomato___Tomato_mosaic_virus': "Remove and destroy infected plants. Wash hands after handling plants.",
    'Tomato___healthy': "Tomato plant is healthy! Provide support and prune for airflow."
}

def load_plant_model(model_path='models/plant_model_v2.keras'):
    try:
        model = tf.keras.models.load_model(model_path)
        return model
    except Exception as e:
        print(f"Error loading plant model: {e}")
        return None

def predict_plant_disease(model, image):
    # Preprocessing - Correct size for this model is 256x256
    img = image.resize((256, 256))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0  # Normalize

    try:
        predictions = model.predict(img_array)
        class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][class_idx])
        
        # Mapping index to disease
        if class_idx < len(PLANT_CLASSES):
            disease_raw = PLANT_CLASSES[class_idx]
            # Make it look nicer (remove underscores and triple underscores)
            disease = disease_raw.replace('___', ' - ').replace('_', ' ')
        else:
            disease = "Unknown Class"
            
    except Exception as e:
        print(f"Prediction error: {e}")
        disease = "Unknown"
        confidence = 0.0
    
    # Get treatment using the raw name
    treatment = PLANT_TREATMENTS.get(PLANT_CLASSES[class_idx] if class_idx < len(PLANT_CLASSES) else "", "Consult an agricultural expert.")
    
    return disease, confidence, treatment
