"""Train YOLO26 on the dataset. Example: python train.py --model yolo26s.pt --epochs 100"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="yolo26n.pt")
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--device", default=None)
ap.add_argument("--name", default="chint")
a = ap.parse_args()
YOLO(a.model).train(data=str(Path(__file__).resolve().parent / "dataset" / "data.yaml"),
                    epochs=a.epochs, batch=a.batch, imgsz=a.imgsz, device=a.device,
                    fliplr=0.0, project=str(Path(__file__).resolve().parent / "runs"), name=a.name, exist_ok=True)
