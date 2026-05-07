import os
from PIL import Image

def clean_dataset(data_dir):
    """
    Scans the entire dataset for corrupted or unreadable images.
    If an image throws UnidentifiedImageError or similar, it deletes it.
    """
    corrupted_count = 0
    print(f"Scanning directory for corrupted data: {data_dir}")
    
    for root, _, files in os.walk(data_dir):
        for file in files:
            file_path = os.path.join(root, file)
            try:
                # verify() checks if it's a valid image without loading it entirely into RAM
                with Image.open(file_path) as img:
                    img.verify()
            except Exception as e:
                print(f"Deleting broken file: {file_path}")
                os.remove(file_path)
                corrupted_count += 1
                
    print(f"Cleanup complete. Total corrupted files removed: {corrupted_count}")

if __name__ == "__main__":
    target = r"C:\Projects\krishinoor\ml_model\data\New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented)\train"
    clean_dataset(target)
