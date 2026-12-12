"""Prepare the published test data or restore raw images for the full notebook.

I used OpenAI Codex to write and test this script. See the AI Usage Statement in README.md.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil
import zipfile

def restore_images(source):
    with Path("data/dataset_split.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    targets = {}
    root = Path("PlantDoc-Dataset/train").resolve()
    for row in rows:
        path = Path(row["image_path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError(path)
        targets.setdefault(row["sha256"], []).append(path)
    with zipfile.ZipFile(source) as archive:
        for entry in archive.infolist():
            if entry.is_dir() or not {"train","test"}.intersection(Path(entry.filename).parts):
                continue
            data = archive.read(entry)
            digest = hashlib.sha256(data).hexdigest()
            for path in targets.pop(digest, []):
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists():
                    if path.read_bytes() != data:
                        raise FileExistsError(path)
                else:
                    path.write_bytes(data)
    if targets:
        raise ValueError(f"Missing {len(targets)} distinct image hashes. Check the dataset version.")
    print(f"Verified {len(rows)} images.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, help="Original PlantDoc classification ZIP")
    args = parser.parse_args()
    if args.images:
        restore_images(args.images)
    build = Path("build")
    (build / "cnn_depth_tuning").mkdir(parents=True, exist_ok=True)
    for path in [*Path("data").glob("*"), *Path("models").glob("*.pt")]:
        target = build / "cnn_depth_tuning" if path.name.startswith("b2_") else build
        if not (target / path.name).exists():
            shutil.copyfile(path, target / path.name)
