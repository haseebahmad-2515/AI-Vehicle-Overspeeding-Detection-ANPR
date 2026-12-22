"""
Optional Google Colab GPU Training Script (Scale-Up Template)
=============================================================
If you want to fine-tune YOLO11n further on a larger public dataset
(e.g., Roboflow Universe Vehicle Detection, UA-DETRAC, or BDD100K)
using a free NVIDIA T4 GPU in Google Colab:

1. Open https://colab.research.google.com/ -> Runtime -> Change runtime type -> T4 GPU
2. Upload your datasets/vehicles.zip (or download via Roboflow API)
3. Run the cells below, then download runs/detect/train/weights/best.pt
4. Place it at: models/vehicle_detector/best.pt
"""

# %% Cell 1: Install Ultralytics
# !pip install -q ultralytics

# %% Cell 2: Unzip your dataset (if uploaded to Colab)
# !unzip -q vehicles.zip -d /content/vehicles

# %% Cell 3: Fine-tune YOLO11n on GPU
from ultralytics import YOLO

def run_colab_training(data_yaml: str = "/content/vehicles/data.yaml") -> None:
    model = YOLO("yolo11n.pt")
    model.train(
        data=data_yaml,
        epochs=50,
        imgsz=640,
        batch=16,
        device=0,          # NVIDIA T4 GPU
        optimizer="AdamW",
        lr0=0.001,
        patience=12,
        plots=True,
    )
    # Download the best weights afterwards:
    # from google.colab import files
    # files.download("runs/detect/train/weights/best.pt")

if __name__ == "__main__":
    print("Copy these cells into Google Colab with a T4 GPU runtime to scale training.")
