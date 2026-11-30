from pathlib import Path
import os
import kagglehub
from kagglehub import KaggleDatasetAdapter

DATASET_DIR = Path(__file__).parent / "data"
# Set the path to the file you'd like to load
os.makedirs(DATASET_DIR, exist_ok=True)

# Load the latest version
df = kagglehub.dataset_load(
  KaggleDatasetAdapter.PANDAS,
  "ambityga/imagenet100",
  "Labels.json",
  pandas_kwargs={"orient": "index"},
)

print("Primeras 5 clases:")
print(df.head())