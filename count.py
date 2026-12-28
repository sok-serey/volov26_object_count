"""Count products in a photo, a video or a live camera.

  python count.py weights/chint_yolo26n.pt photo.jpg              # PC
  python count.py weights/chint_yolo26n_rknn_model photo.jpg      # Orange Pi 5 NPU
  python count.py weights/chint_yolo26n_rknn_model 0              # camera 0, q or Ctrl+C to stop

Photos and videos are also saved with the boxes and count drawn, under runs/.
A camera opens a live window with the same view, if there is a display.
"""
import sys
from collections import Counter

import cv2
from ultralytics import YOLO
from ultralytics.utils.checks import check_imshow

if len(sys.argv) not in (3, 4):
    sys.exit(__doc__ + "\nOptional third argument: confidence threshold (default 0.5)")
model, source = sys.argv[1], sys.argv[2]
conf = float(sys.argv[3]) if len(sys.argv) == 4 else 0.5
camera = source.isdigit()


def count(r):
    return Counter(r.names[int(c)] for c in r.boxes.cls)


def draw_count(predictor):
    """Write the count on each frame after detection, before the boxes are drawn."""
    for r in predictor.results:
        n = count(r)
        img = r.orig_img = r.orig_img.copy()
        scale = max(img.shape[1] / 1000, 0.5)
        thick = max(round(2 * scale), 1)
        lines = [f"TOTAL: {sum(n.values())}"] + [f"{k}: {v}" for k, v in sorted(n.items())]
        for i, text in enumerate(lines, 1):
            at = (int(10 * scale), int(34 * scale * i))
            cv2.putText(img, text, at, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick * 3, cv2.LINE_AA)
            cv2.putText(img, text, at, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 0), thick, cv2.LINE_AA)


yolo = YOLO(model, task="detect")
yolo.add_callback("on_predict_postprocess_end", draw_count)
for r in yolo.predict(int(source) if camera else source, conf=conf, imgsz=640, stream=True,
                      save=not camera, show=camera and check_imshow(), verbose=False):
    n = count(r)
    print(f"total: {sum(n.values())}", dict(sorted(n.items())), flush=True)
