from pathlib import Path
import kagglehub
import os

DATASET_DIR = Path(__file__).parent / "data"

os.makedirs(DATASET_DIR, exist_ok=True)
path = kagglehub.dataset_download("ambityga/imagenet100", output_dir=str(DATASET_DIR))

print("Path to dataset files:", path)