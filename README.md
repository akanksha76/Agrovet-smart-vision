# 🌱 AgroVet AI – Smart Vision for Farm Disease Detection

### A Unified Animal and Plant Disease Prediction System Using Deep Learning

## 🌟 Project Overview

AgroVet AI is a unified AI-powered platform designed to detect diseases in plants and animals using Deep Learning and image classification techniques. The system helps identify potential diseases at an early stage and provides relevant treatment recommendations through an integrated application.

The project aims to support farmers and livestock owners by making disease identification more accessible, efficient, and technology-driven.

## ❗ Problem Statement

Agriculture and livestock farming face significant challenges due to plant and animal diseases. Delayed diagnosis, limited access to veterinary experts, and traditional identification methods can result in crop losses and livestock health risks.

AgroVet AI addresses these challenges through an intelligent disease prediction system that enables image-based identification and provides relevant recommendations.

## 🎯 Project Objectives

- Develop a unified platform for plant and animal disease prediction.
- Implement Deep Learning techniques for image classification.
- Identify diseases using uploaded plant and animal images.
- Provide relevant treatment recommendations based on prediction results.
- Build a modular and scalable architecture for agricultural applications.

## 📊 Dataset Description

The system uses the following datasets:

**1. PlantVillage Dataset**
- Contains images of healthy and diseased plant leaves.
- Covers multiple crop categories, including Apple, Corn, Potato, and Tomato.
- Supports plant disease classification.

**2. Animal Disease Dataset**
- Contains animal disease images for livestock disease identification.
- Includes disease categories such as Anthrax, Cowpox, Foot and Mouth Disease, and Lumpy Skin Disease.
- Supports animal disease prediction.

## 🏗️ System Architecture

AgroVet AI follows a modular architecture consisting of:

- **User Interface Layer:** Provides an interface for image uploads and prediction results.
- **Plant Module:** Handles plant image processing and disease prediction.
- **Animal Module:** Handles animal disease identification.
- **Model Layer:** Uses trained Deep Learning models for image classification.
- **Recommendation Layer:** Provides relevant treatment suggestions based on detected diseases.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Image Processing | Pillow (PIL), OpenCV |
| Data Processing | NumPy |
| Plant Disease Model | MobileNetV2 |
| Animal Disease Model | ResNet50 |
| Symptom Classification | Random Forest |
| Frontend | Streamlit |
| Version Control | Git, GitHub |

## 📁 Project Structure

```text
agrovet-ai/
│
├── animal_module/
├── plant_module/
├── models/
│
├── app.py
├── convert_model.py
├── download_models.py
├── debug_prediction.py
├── final_test.py
├── generate_skeleton_models.py
├── inspect_model.py
├── requirements.txt
└── README.md
```

## 🚀 Installation and Setup

**Step 1: Clone the Repository**

```bash
git clone <your-github-repository-url>
cd agrovet-ai
```

**Step 2: Create a Virtual Environment**

```bash
python -m venv venv
```

**Step 3: Activate the Environment**

Windows:

```bash
venv\Scripts\activate
```

**Step 4: Install Dependencies**

```bash
pip install -r requirements.txt
```

**Step 5: Prepare the Models**

If you are using the skeleton models for testing, execute:

```bash
python generate_skeleton_models.py
```

For actual disease predictions, ensure the required trained models are available.

**Step 6: Run the Application**

```bash
streamlit run app.py
```

## 📈 Key Features

- Unified plant and animal disease detection.
- Image-based disease classification.
- Deep Learning-based prediction.
- Confidence score visualization.
- Treatment recommendation support.
- Modular application architecture.

## 📊 Results

The system applies Deep Learning and Transfer Learning techniques to support plant and animal disease classification.

MobileNetV2 is used for plant disease prediction, while ResNet50 is used for animal image classification. Random Forest is used for symptom-based animal disease prediction.

The application presents prediction results and confidence scores through its user interface.

## 🔮 Future Enhancements

- Real-time disease detection using mobile cameras.
- Multilingual support for regional farmers.
- Integration with IoT-based agricultural monitoring.
- Cloud deployment for improved accessibility.
- Expanded disease datasets and prediction categories.

## 👩‍💻 Author

**Akanksha Nayak**

MCA Graduate | Aspiring Data Analyst | AI & Machine Learning Enthusiast

---

⭐ If you find this project interesting, feel free to explore the repository!
