# Model notes

## Training

| | First run | Released model |
|---|---|---|
| Starting weights | `yolo26n.pt` | First run |
| Training images | 1,000 | 5,000 |
| Epochs | 22 | 8 |
| Image size | 640 | 640 |
| Settings | [heldout_args.yaml](../training_logs/heldout_args.yaml) | [final_args.yaml](../training_logs/final_args.yaml) |
| Validation scores | [heldout_results.csv](../training_logs/heldout_results.csv) | [final_results.csv](../training_logs/final_results.csv) |

Every image is generated. Cutouts from 29 catalogue photos are pasted onto generated backgrounds and
COCO128 photos, with random size, angle, colour and lighting. This gives exact boxes, but it does not
replace real photos.

The first run kept one colour out of training for each class that had more than one photo. The released
model used every photo.

## Known limitations

- Not tested on real photos, a live camera or an Orange Pi. Speed on the board is unknown.
- Telephone and data sockets can be confused with each other.
- Bright screens can be mistaken for a fan speed switch.
- 13A switched sockets and the NEW2 series are not included.

## Design choices

- **YOLO26n at 640 px:** the smallest YOLO26 model, chosen for the board.
- **FP16 on the NPU:** simpler than INT8 and closer to the original model. INT8 may be faster but has
  not been tried.
- **RKNN check:** in a simulator, the RKNN and ONNX files gave the same number of detections on 4 images.

## Convert for the Orange Pi again

On an x86 Linux PC with Python 3.12:

```bash
pip install ultralytics "rknn-toolkit2>=2.3.2,<2.5" "onnx>=1.16.1,<1.19.0" "setuptools<82"
yolo export model=weights/chint_yolo26n.pt format=rknn name=rk3588 imgsz=640
```

## Next steps

1. Compare counts with the true numbers on 10 to 20 real photos from the camera that will be used.
2. Label 200 to 500 real photos, keep about 20% only for testing, and retrain.
3. Measure speed on the board, and try INT8 only if it is too slow.
