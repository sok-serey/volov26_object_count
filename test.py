"""Quick test with the trained weights already chosen.

  python test.py                      # live camera, q or Ctrl+C to stop
  python test.py samples/test.jpg     # a photo or video instead
  python test.py 1                    # another camera
"""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "weights" / "chint_yolo26n.pt"
CAMERA = "0"
CONFIDENCE = "0.5"  # higher = fewer false detections, lower = finds more

source = sys.argv[1] if len(sys.argv) > 1 else CAMERA
sys.argv = ["count.py", str(WEIGHTS), source, CONFIDENCE]
try:
    runpy.run_path(str(ROOT / "count.py"), run_name="__main__")
except KeyboardInterrupt:
    print("Stopped.")
