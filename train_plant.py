import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
import os

def train_plant_model(dataset_path):
    print("Initializing Plant Disease Model Training...")
    
    # Image parameters
    IMG_SIZE = (224, 224)
    BATCH_SIZE = 32
    
    # Data Augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        validation_split=0.2
    )
    
    train_generator = train_datagen.flow_from_directory(
        dataset_path,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training'
    )
    
    validation_generator = train_datagen.flow_from_directory(
        dataset_path,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation'
    )
    
    # Base model: MobileNetV2
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    predictions = Dense(train_generator.num_classes, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    
    # Freeze base layers
    for layer in base_model.layers:
        layer.trainable = False
        
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    # Train
    print("Starting Training...")
    model.fit(
        train_generator,
        validation_data=validation_generator,
        epochs=5 # Minimal epochs for demonstration
    )
    
    # Save model
    if not os.path.exists('models'):
        os.makedirs('models')
    model.save('models/plant_model.keras')
    print("Plant model saved to models/plant_model.keras")

if __name__ == "__main__":
    # Example usage: Replace with actual path to PlantVillage dataset
    # train_plant_model('path/to/plant_dataset')
    pass
