from pathlib import Path
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from lexonet.config.settings import IMAGENET_MEAN, IMAGENET_STD

class HistologyManifestDataset(Dataset):
    def __init__(self, frame, transform=None):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        path = Path(str(row["image_path"]))
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(int(row["label"]), dtype=torch.long)

def make_transforms(image_size=224):
    train_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomVerticalFlip(0.5),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf

def split_manifest(csv_path, output_dir, seed=2026, validation_fraction=0.15):
    frame = pd.read_csv(csv_path)
    required = {"image_path", "label"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")
    frame["label"] = frame["label"].astype(int)
    if not set(frame["label"].unique()).issubset({0, 1}):
        raise ValueError("Binary labels must be encoded as 0 and 1.")
    if frame["label"].nunique() != 2:
        raise ValueError("Both binary classes must be present for stratified splitting.")

    train_frame, test_frame = train_test_split(
        frame, test_size=0.30, random_state=seed, shuffle=True,
        stratify=frame["label"]
    )
    fit_frame, val_frame = train_test_split(
        train_frame, test_size=validation_fraction, random_state=seed + 1,
        shuffle=True, stratify=train_frame["label"]
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fit_frame.to_csv(out / "training_manifest.csv", index=False)
    val_frame.to_csv(out / "validation_manifest.csv", index=False)
    test_frame.to_csv(out / "testing_manifest.csv", index=False)
    import json
    record = {
        "procedure": "new reconstructed random stratified 70:30 split",
        "split_unit": "manifest row/image; not patient, slide, or centre grouped",
        "new_run_seed": seed,
        "total_rows": len(frame),
        "fit_rows": len(fit_frame),
        "validation_rows": len(val_frame),
        "held_out_test_rows": len(test_frame),
        "historical_split": False
    }
    (out / "split_record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return fit_frame, val_frame, test_frame

def make_loader(frame, transform, batch_size=16, shuffle=False, num_workers=2):
    return DataLoader(
        HistologyManifestDataset(frame, transform), batch_size=batch_size,
        shuffle=shuffle, num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
