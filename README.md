# CHINT Switch and Socket Counter

Detects and counts 11 CHINT NEW7 wall switches and sockets in photos, videos or a live camera.
It uses a YOLO26n model and includes a build for the Orange Pi 5 NPU.

> **Status: prototype.** The model was trained and tested only on computer-generated scenes.
> It has not been measured on real photos or on an Orange Pi. See [Results](#results).

## Quick start (PC)

```bash
git clone https://github.com/sok-serey/volov26_object_count.git
cd volov26_object_count
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python count.py weights/chint_yolo26n.pt photo.jpg
```

It prints the total and the count for each product:

```text
total: 3 {'socket_telephone': 1, 'socket_telephone_data': 1, 'switch_3gang': 1}
```

| Source | Command |
|---|---|
| Photo or video | `python count.py weights/chint_yolo26n.pt photo.jpg` |
| Camera 0 (Ctrl+C to stop) | `python count.py weights/chint_yolo26n.pt 0` |
| Different confidence threshold (default 0.5) | `python count.py weights/chint_yolo26n.pt photo.jpg 0.7` |

Photos and videos are also saved under `runs/` with boxes drawn. For video and camera, the count is
per frame: the same product is counted again in every frame.

## Orange Pi 5 (RK3588 / RK3588S)

Needs 64-bit Ubuntu or Debian and Python 3.8 to 3.12.

```bash
python3 -m venv ~/chint && . ~/chint/bin/activate
pip install ultralytics rknn-toolkit-lite2==2.3.2 onnxruntime
python count.py weights/chint_yolo26n_rknn_model photo.jpg
```

If `librknnrt.so` is reported as missing or too old, install the matching version:

```bash
sudo wget -O /usr/lib/librknnrt.so https://raw.githubusercontent.com/airockchip/rknn-toolkit2/v2.3.2/rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so
```

## Model files

| File | Use |
|---|---|
| `weights/chint_yolo26n.pt` | PC, and further training |
| `weights/chint_yolo26n.onnx` | Other runtimes, or the Orange Pi CPU |
| `weights/chint_yolo26n_rknn_model/` | Orange Pi 5 NPU, FP16. Keep the whole folder together |

## Supported products

| Switches | Sockets |
|---|---|
| `switch_1gang` | `socket_universal_usb` |
| `switch_2gang` | `socket_data` |
| `switch_3gang` | `socket_telephone` |
| `switch_4gang` | `socket_telephone_data` |
| `switch_fan_speed` | `socket_tv` |
| | `socket_tv_data` |

1-way and 2-way switches share a class because they look the same from the front.
13A switched sockets and the NEW2 series are not supported.

## Results

"Exact count" means every product type in the image was counted correctly.

| Model | Generated test scenes | mAP50 | Exact count |
|---|---|---|---|
| First run | One colour held out of training for 9 of 11 classes | 0.89 | 27 of 60 |
| Released model | Same product photos as training | 1.00 | 98 of 100 |

The first row is the better guide to products that look different from the training photos. The second
is optimistic, because the test scenes reuse the training photos. See the
[model notes](docs/MODEL.md) for training details and known weak spots.

## Train your own

The product photos and dataset are not included, because they belong to their owners. Add your own as
`raw/<class_name>/*.png`, one product per photo on a plain light background, with at least one photo
for every class in `classes.yaml`. Then run:

```bash
python tools/build_dataset.py --backgrounds PATH_TO_PHOTOS --train 5000 --val 300 --test 100
python tools/check_dataset.py
python train.py --epochs 100
```

`--backgrounds` is a folder of photos without these products. Add `--holdout` for a fairer test.
To train on a free GPU, use the [Colab notebook](notebooks/train_colab.ipynb).

## Project structure

```text
count.py             Count products in a photo, video or camera
train.py             Train the model
classes.yaml         Class names, in class id order (only append)
tools/               Build and check a dataset
notebooks/           Google Colab training
weights/             Trained model files
training_logs/       Settings and scores for both training runs
docs/MODEL.md        Model notes and limitations
```

## Licence and trademarks

This project uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is licensed
under AGPL-3.0. Check its terms before commercial use. CHINT is a trademark of its owner. This is an
independent project.
