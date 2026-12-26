"""Build a YOLO detection dataset from product photos.

Input : raw/<class_name>/*.jpg|png   one product per photo, plain light background
Output: dataset/{images,labels}/{train,val,test} and dataset/data.yaml

Products are cut out and pasted at random positions, sizes and angles on
backgrounds, so every box is known exactly. With --backgrounds, about half the
scenes use a random crop of a real photo from that folder.
"""
import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def cutout(path):
    """Return a cropped BGRA product image."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"cannot read {path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4 and img[..., 3].min() < 250:
        alpha = img[..., 3]
    else:
        # Flood-fill the background inward from the border, so white areas
        # inside the product are kept.
        img = cv2.copyMakeBorder(img[..., :3], 2, 2, 2, 2, cv2.BORDER_REPLICATE)
        h, w = img.shape[:2]
        mask = np.zeros((h + 2, w + 2), np.uint8)
        flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
        for seed in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]:
            if not mask[seed[1] + 1, seed[0] + 1]:
                cv2.floodFill(img.copy(), mask, seed, 0, (6,) * 3, (6,) * 3, flags)
        fg = (mask[1:-1, 1:-1] == 0).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(fg)
        if n < 2:
            raise ValueError(f"no product found in {path}")
        best = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
        solid = (lab == best).astype(np.uint8)
        contours, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        alpha = np.zeros((h, w), np.uint8)
        cv2.drawContours(alpha, contours, -1, 255, -1)
    ys, xs = np.where(alpha > 127)
    if len(xs) < 0.05 * alpha.size:
        raise ValueError(f"cutout failed for {path}: product covers under 5% of the photo")
    out = np.dstack([img[..., :3], alpha])
    return out[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def background(size, rng, photos):
    """Real photo crop, or a wall-like gradient with soft texture and optional lines."""
    if photos and rng.random() < 0.55:
        img = cv2.imread(str(rng.choice(photos)))
        side = int(min(img.shape[:2]) * rng.uniform(0.6, 1))
        y, x = rng.randint(0, img.shape[0] - side), rng.randint(0, img.shape[1] - side)
        img = cv2.resize(img[y:y + side, x:x + side], (size, size))
        return img[:, ::-1].copy() if rng.random() < 0.5 else img
    base = np.array([rng.randint(50, 240)] * 3) + [rng.randint(-25, 25) for _ in range(3)]
    ramp = np.linspace(-1, 1, size)
    shade = rng.uniform(-30, 30) * ramp[None, :] + rng.uniform(-30, 30) * ramp[:, None]
    npr = np.random.default_rng(rng.randrange(2**32))
    cells = rng.choice([8, 40, 160])
    tex = cv2.resize(npr.normal(0, rng.uniform(2, 16), (cells, cells)).astype(np.float32), (size, size))
    img = base[None, None, :] + (shade + tex)[..., None]
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.35:
        step, col = rng.randint(80, 260), [int(max(0, c - 30)) for c in base]
        for p in range(rng.randrange(step), size, step):
            cv2.line(img, (p, 0), (p, size), col, 2)
            if rng.random() < 0.9:
                cv2.line(img, (0, p), (size, p), col, 2)
    return img


def transform(rgba, target, rng):
    """Scale, rotate and mildly tilt a cutout, then crop it to its visible area."""
    h, w = rgba.shape[:2]
    s = target / max(h, w)
    rgba = cv2.resize(rgba, (max(8, round(w * s)), max(8, round(h * s))),
                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    h, w = rgba.shape[:2]
    angle = rng.uniform(-12, 12) if rng.random() < 0.7 else rng.uniform(-180, 180)
    d = int(np.hypot(h, w) * 1.2) + 4
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    j = 0.05 * min(h, w)
    pts = src + np.float32([[rng.uniform(-j, j), rng.uniform(-j, j)] for _ in range(4)])
    pts = cv2.transform(pts[None], cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1))[0]
    pts += np.float32([(d - w) / 2, (d - h) / 2])
    # Premultiply so the photo's background does not bleed in at the edges.
    f = rgba.astype(np.float32)
    f[..., :3] *= f[..., 3:] / 255
    f = cv2.warpPerspective(f, cv2.getPerspectiveTransform(src, pts), (d, d))
    ys, xs = np.where(f[..., 3] > 127)
    return f[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def recolour(obj, rng):
    """Vary finish and lighting so colour alone never identifies a product."""
    bgr, a = obj[..., :3], obj[..., 3:] / 255
    if rng.random() < 0.6:
        grey = bgr.mean(axis=2, keepdims=True)
        bgr = grey + (bgr - grey) * rng.uniform(0, 1.2)
        bgr = bgr * np.float32([rng.uniform(0.85, 1.1) for _ in range(3)])
        bgr = 255 * a * np.clip(bgr / np.maximum(255 * a, 1), 0, 1) ** rng.uniform(0.5, 1.6)
    return np.dstack([bgr, obj[..., 3:]])


def compose(items, pick, size, max_objects, rng, photos):
    img = background(size, rng, photos).astype(np.float32)
    labels, boxes = [], []
    n = 0 if rng.random() < 0.05 else rng.randint(1, max_objects)
    scale = rng.uniform(0.12, 0.42) if n > 4 else rng.uniform(0.2, 0.6)
    for _ in range(n):
        cls = pick()
        obj = transform(rng.choice(items[cls]), size * scale * rng.uniform(0.85, 1.15), rng)
        obj = recolour(obj, rng)
        h, w = obj.shape[:2]
        if h >= size or w >= size:
            continue
        for _ in range(40):
            x, y = rng.randint(0, size - w), rng.randint(0, size - h)
            # Boxes may touch but not overlap by more than 5% of the smaller one.
            if all(max(0, min(x + w, b[2]) - max(x, b[0])) * max(0, min(y + h, b[3]) - max(y, b[1]))
                   <= 0.05 * min(w * h, (b[2] - b[0]) * (b[3] - b[1])) for b in boxes):
                break
        else:
            continue
        a = obj[..., 3:] / 255
        if rng.random() < 0.8:  # soft drop shadow
            off, k = rng.randint(2, 8), 2 * rng.randint(3, 9) + 1
            sh = np.zeros((size, size), np.float32)
            y2, x2 = min(size, y + off + h), min(size, x + off + w)
            sh[y + off:y2, x + off:x2] = a[:y2 - y - off, :x2 - x - off, 0]
            img *= 1 - rng.uniform(0.2, 0.5) * cv2.GaussianBlur(sh, (k, k), 0)[..., None]
        roi = img[y:y + h, x:x + w]
        roi[:] = roi * (1 - a) + obj[..., :3] * rng.uniform(0.8, 1.1)
        boxes.append((x, y, x + w, y + h))
        labels.append((cls, (x + w / 2) / size, (y + h / 2) / size, w / size, h / size))
    img = img * rng.uniform(0.65, 1.15) * np.float32([rng.uniform(0.93, 1.07) for _ in range(3)])
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    noise = np.random.default_rng(rng.randrange(2**32)).normal(0, rng.uniform(0, 6), img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8), labels


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=ROOT / "raw")
    ap.add_argument("--out", type=Path, default=ROOT / "dataset")
    ap.add_argument("--backgrounds", type=Path, help="folder of real photos without these products")
    ap.add_argument("--holdout", action="store_true",
                    help="keep the last photo (by name) of each class out of train, and use only it in val/test")
    ap.add_argument("--train", type=int, default=800)
    ap.add_argument("--val", type=int, default=160)
    ap.add_argument("--test", type=int, default=40)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--max-objects", type=int, default=12)
    ap.add_argument("--seed", type=int, default=26)
    a = ap.parse_args()

    names = yaml.safe_load((ROOT / "classes.yaml").read_text())
    photos = {i: sorted(p for p in (a.raw / n).glob("*") if p.suffix.lower() in EXTS) for i, n in enumerate(names)}
    missing = [names[i] for i, p in photos.items() if not p]
    if missing:
        raise SystemExit(f"No photos for: {', '.join(missing)}. Add them under {a.raw}/<class>/ "
                         "or remove the class from classes.yaml.")

    rng = random.Random(a.seed)
    bgs = sorted(p for p in a.backgrounds.rglob("*") if p.suffix.lower() in EXTS) if a.backgrounds else []
    if a.backgrounds and not bgs:
        raise SystemExit(f"No photos in {a.backgrounds}")
    pools = {"train": {}, "val": {}, "test": {}}
    shared = []
    for i, paths in photos.items():
        cuts = [cutout(p) for p in paths]
        held = a.holdout and len(cuts) > 1
        if not held:
            shared.append(names[i])
        pools["train"][i] = cuts[:-1] if held else cuts
        pools["val"][i] = pools["test"][i] = cuts[-1:] if held else cuts

    # Remove only what this script generates.
    for sub in ("images", "labels"):
        shutil.rmtree(a.out / sub, ignore_errors=True)
    for split, count in (("train", a.train), ("val", a.val), ("test", a.test)):
        for sub in ("images", "labels"):
            (a.out / sub / split).mkdir(parents=True)
        bag = []

        def pick():  # shuffled bag keeps classes balanced
            if not bag:
                bag.extend(range(len(names)))
                rng.shuffle(bag)
            return bag.pop()

        for k in range(count):
            img, labels = compose(pools[split], pick, a.size, a.max_objects, rng, bgs)
            stem = f"{split}_{k:05d}"
            cv2.imwrite(str(a.out / "images" / split / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            (a.out / "labels" / split / f"{stem}.txt").write_text(
                "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in labels))

    # No "path" key: Ultralytics then resolves splits relative to this file.
    (a.out / "data.yaml").write_text(yaml.safe_dump(
        {"train": "images/train", "val": "images/val", "test": "images/test",
         "names": dict(enumerate(names))}, sort_keys=False))
    print(f"Wrote {a.train + a.val + a.test} images to {a.out}")
    if shared:
        print("NOTE: the same product photos appear in every split "
              f"(val/test scores will be optimistic): {', '.join(shared)}")


if __name__ == "__main__":
    main()
