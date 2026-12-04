import tensorflow as tf
from tensorflow.keras import layers, models
import h5py
import numpy as np

def build_model_v1():
    model = models.Sequential([
        layers.Input(shape=(256, 256, 3)),
        layers.Conv2D(64, (3, 3), activation='relu', name='conv2d'),
        layers.MaxPooling2D((3, 3), strides=(3, 3), name='max_pooling2d'),
        layers.Conv2D(32, (3, 3), activation='relu', name='conv2d_1'),
        layers.MaxPooling2D((3, 3), strides=(3, 3), name='max_pooling2d_1'),
        layers.Flatten(name='flatten'),
        layers.Dense(38, activation='softmax', name='dense')
    ])
    return model

def load_weights_manually(model, h5_path):
    with h5py.File(h5_path, 'r') as f:
        weights = f['model_weights']
        for layer in model.layers:
            if layer.name in weights:
                print(f"Loading weights for {layer.name}")
                group = weights[layer.name]
                # In this specific file, there's another subgroup with the same name
                # or it might have the weights directly
                if layer.name in group:
                    subgroup = group[layer.name]
                    kernel = np.array(subgroup['kernel:0'])
                    bias = np.array(subgroup['bias:0'])
                    layer.set_weights([kernel, bias])
                else:
                    # Try direct access
                    try:
                        kernel = np.array(group['kernel:0'])
                        bias = np.array(group['bias:0'])
                        layer.set_weights([kernel, bias])
                    except:
                        print(f"Could not find weights for {layer.name}")
            else:
                print(f"Skipping {layer.name} (no weights)")

if __name__ == "__main__":
    model = build_model_v1()
    load_weights_manually(model, 'models/plant_model.h5')
    model.save('models/plant_model_v2.keras')
    print("Successfully converted model to Keras 3 format!")
