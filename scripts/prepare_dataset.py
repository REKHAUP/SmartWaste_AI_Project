"""
Prepare four-class dataset into train/val/test folders.
Expected raw folders:
  data/raw/plastic, paper, cardboard (optional), metal, organic
Cardboard is merged into paper because the requested project has four output classes.
Glass and mixed trash are intentionally excluded.
"""
from pathlib import Path
import random, shutil
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "splits"
SEED = 42
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
CLASS_MAP = {
    "plastic": "plastic",
    "paper": "paper",
    "cardboard": "paper",
    "metal": "metal",
    "organic": "organic",
}

def main():
    random.seed(SEED)
    collected = {c: [] for c in ["plastic", "paper", "metal", "organic"]}
    for source_name, target_name in CLASS_MAP.items():
        folder = RAW / source_name
        if not folder.exists():
            print(f"NOTE: missing folder: {folder}")
            continue
        collected[target_name].extend(
            p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EXTS
        )

    total = sum(map(len, collected.values()))
    if total == 0:
        raise SystemExit(
            "No images found. Add images to data/raw/plastic, paper, metal, organic. "
            "You may also add cardboard; it is merged into paper."
        )

    if any(len(v) < 10 for v in collected.values()):
        counts = {k: len(v) for k, v in collected.items()}
        raise SystemExit(f"Need at least 10 images per class to make train/val/test splits. Found: {counts}")

    if OUT.exists():
        shutil.rmtree(OUT)
    for split in SPLITS:
        for cls in collected:
            (OUT / split / cls).mkdir(parents=True, exist_ok=True)

    print("Images found:", {k: len(v) for k, v in collected.items()})
    for cls, paths in collected.items():
        random.shuffle(paths)
        n = len(paths)
        n_train = int(n * 0.70)
        n_val = int(n * 0.15)
        assignments = {
            "train": paths[:n_train],
            "val": paths[n_train:n_train+n_val],
            "test": paths[n_train+n_val:],
        }
        for split, split_paths in assignments.items():
            for i, src in enumerate(split_paths):
                # Prefix avoids collisions when paper + cardboard are merged.
                dst = OUT / split / cls / f"{src.parent.name}_{i:05d}_{src.name}"
                shutil.copy2(src, dst)

    print("\nPrepared dataset:")
    for split in SPLITS:
        print(split, {c: len(list((OUT/split/c).glob("*"))) for c in collected})
    print("\nIMPORTANT: Check that near-identical photos do not appear across splits.")
    print("Dataset split complete.")

if __name__ == "__main__":
    main()
