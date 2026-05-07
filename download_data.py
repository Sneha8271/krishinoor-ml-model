import os
import zipfile
from kaggle.api.kaggle_api_extended import KaggleApi

def download_and_extract_dataset(dataset_name="vipoooool/new-plant-diseases-dataset", download_path="./data"):
    """
    Downloads and extracts the dataset from Kaggle.
    Requires Kaggle API credentials (kaggle.json).
    """
    if not os.path.exists(download_path):
        os.makedirs(download_path)

    api = KaggleApi()
    api.authenticate() # Ensure kaggle.json is present in ~/.kaggle/

    print(f"Downloading dataset {dataset_name}...")
    api.dataset_download_files(dataset_name, path=download_path, unzip=False)
    
    zip_path = os.path.join(download_path, dataset_name.split('/')[-1] + '.zip')
    
    if os.path.exists(zip_path):
        print("Extracting dataset...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(download_path)
        print("Extraction complete.")
        os.remove(zip_path) # Clean up zip file
    else:
        print("Dataset zip file not found after download.")

if __name__ == "__main__":
    download_and_extract_dataset()
