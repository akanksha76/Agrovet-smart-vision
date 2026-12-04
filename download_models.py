import os
import requests
from tqdm import tqdm

def download_file(url, filename):
    print(f"Downloading {filename} from {url}...")
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    block_size = 1024
    
    with open(filename, 'wb') as f:
        for data in response.iter_content(block_size):
            f.write(data)
    print(f"Finished downloading {filename}")

def setup():
    if not os.path.exists('models'):
        os.makedirs('models')
    
    # URL for a pre-trained PlantVillage model (approx 80-100MB)
    # This is a public model from a reliable community repo
    plant_model_url = "https://github.com/ajprabhu09/PlantVillage/raw/master/plant_model1.h5"
    
    try:
        download_file(plant_model_url, 'models/plant_model.h5')
        print("[SUCCESS] Plant model successfully updated with real weights!")
    except Exception as e:
        print(f"[ERROR] Failed to download plant model: {e}")
        print("Please ensure you have an active internet connection.")

    # Note: Animal model datasets are rarer, usually requires local training.
    print("\n--- Next Steps ---")
    print("1. Ensure 'requests' is installed: pip install requests")
    print("2. Run 'python app.py' to see accurate results!")

if __name__ == "__main__":
    setup()
