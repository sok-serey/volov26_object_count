"""Check image/label pairing and label values, and print objects per class."""
import sys
from collections import Counter
from pathlib import Path

import yaml

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "dataset"
names = yaml.safe_load((root / "data.yaml").read_text())["names"]
errors = []
for split in ("train", "val", "test"):
    imgs = {p.stem for p in (root / "images" / split).glob("*.jpg")}
    labs = {p.stem for p in (root / "labels" / split).glob("*.txt")}
    if not imgs:
        errors.append(f"{split}: no images")
    errors += [f"{split}/{s}: image or label missing" for s in imgs ^ labs]
    count = Counter()
    for f in (root / "labels" / split).glob("*.txt"):
        for ln, line in enumerate(f.read_text().splitlines(), 1):
            v = line.split()
            try:
                c, (x, y, w, h) = int(v[0]), map(float, v[1:])
                ok = c in names and w > 0 and h > 0 and min(x - w / 2, y - h / 2) > -1e-4 and max(x + w / 2, y + h / 2) < 1.0001
            except (ValueError, IndexError):
                ok = False
            if ok:
                count[c] += 1
            else:
                errors.append(f"{f}:{ln}: bad label '{line}'")
    print(f"{split}: {len(imgs)} images, {sum(count.values())} objects")
    for c, n in names.items():
        print(f"   {c} {n}: {count[c]}")
        if not count[c]:
            errors.append(f"{split}: no objects of class {n}")
print("\n".join(errors) if errors else "OK")
sys.exit(bool(errors))
