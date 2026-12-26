"""Count products in a photo, a video or a live camera.

  python count.py weights/chint_yolo26n.pt photo.jpg              # PC
  python count.py weights/chint_yolo26n_rknn_model photo.jpg      # Orange Pi 5 NPU
  python count.py weights/chint_yolo26n_rknn_model 0              # camera 0, Ctrl+C to stop

Photos and videos are also saved with boxes drawn, under runs/.
"""
import sys
from collections import Counter

from ultralytics import YOLO

if len(sys.argv) not in (3, 4):
    sys.exit(__doc__ + "\nOptional third argument: confidence threshold (default 0.5)")
model, source = sys.argv[1], sys.argv[2]
conf = float(sys.argv[3]) if len(sys.argv) == 4 else 0.5
camera = source.isdigit()
for r in YOLO(model, task="detect").predict(int(source) if camera else source, conf=conf, imgsz=640,
                                            stream=True, save=not camera, verbose=False):
    n = Counter(r.names[int(c)] for c in r.boxes.cls)
    print(f"total: {sum(n.values())}", dict(sorted(n.items())), flush=True)
