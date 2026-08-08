import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

DATA_DIR = "/Users/meghasc/Desktop/UTKFace Dataset"
SUBFOLDERS = ["part1", "part2", "part3"]
IMG_SIZE = 128
OUTPUT_CSV = "../outputs/utkface_data.csv"
OUTPUT_ARRAYS = "../outputs/image_arrays.npy"

def parse_filename(filename):
    parts = filename.split("_")
    if len(parts) < 3:
        return None
    try:
        age = int(parts[0])
        gender = int(parts[1])
        if gender not in [0, 1]:
            return None
        return age, gender
    except ValueError:
        return None

def build_dataset():
    records = []
    images = []

    for sub in SUBFOLDERS:
        folder_path = os.path.join(DATA_DIR, sub)
        if not os.path.isdir(folder_path):
            print(f"Skipping missing folder: {folder_path}")
            continue

        files = [f for f in os.listdir(folder_path) if f.endswith(".jpg")]
        print(f"{sub}: {len(files)} images found")

        for fname in tqdm(files, desc=sub):
            parsed = parse_filename(fname)
            if parsed is None:
                continue
            age, gender = parsed

            img_path = os.path.join(folder_path, fname)
            img = cv2.imread(img_path)
            if img is None:
                continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = img / 255.0

            images.append(img)
            records.append({
                "filename": fname,
                "source_folder": sub,
                "age": age,
                "gender": gender
            })

    df = pd.DataFrame(records)
    os.makedirs("../outputs", exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)
    np.save(OUTPUT_ARRAYS, np.array(images))

    print(f"\nSaved {len(df)} records to {OUTPUT_CSV}")
    print(f"Saved image arrays to {OUTPUT_ARRAYS}")
    return df

if __name__ == "__main__":
    build_dataset()