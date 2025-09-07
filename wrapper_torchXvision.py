import os, glob
import numpy as np
from skimage.io import imread
from torch.utils.data import Dataset
import torchxrayvision as xrv
import pandas as pd

class PneumoniaFolderDataset(Dataset):
    def __init__(self, root, include_dirs, positive_dirs, transform=None, data_aug=None):
        self.root = root
        self.pathologies = ["Pneumonia"]
        self.transform = transform
        self.data_aug = data_aug
        self.samples = []   # list of (filepath, y)
        pos_names = {p.lower() for p in positive_dirs}

        fps = []
        for sub in include_dirs:
            subdir = os.path.join(root, sub)
            if os.path.isdir(subdir):
                fps.extend(glob.glob(os.path.join(subdir, "**", "*.*"), recursive=True))
        fps = sorted(fps)

        for fp in fps:
            ext = fp.lower().rsplit(".", 1)[-1]
            if ext not in {"png", "jpg", "jpeg", "bmp"}:
                continue
            parent = os.path.basename(os.path.dirname(fp)).lower()   # exact parent folder match
            is_pos = parent in pos_names
            y = np.array([1.0 if is_pos else 0.0], dtype=np.float32)
            self.samples.append((fp, y))

        if len(self.samples) == 0:
            raise RuntimeError(f"No images found under {root} with include_dirs={include_dirs}")

        # optional convenience dataframe like xrv datasets
        self.csv = pd.DataFrame({
            "filepath": [fp for fp, _ in self.samples],
            "filename": [os.path.basename(fp) for fp, _ in self.samples],
            "parent":   [os.path.basename(os.path.dirname(fp)) for fp, _ in self.samples],
            "Pneumonia": [float(y[0]) for _, y in self.samples],
        })

    def __len__(self):
        return len(self.samples)

    @property
    def labels(self):
        return np.stack([y for _, y in self.samples])  # shape (N, 1)

    def totals(self):
        vals, cnts = np.unique(self.labels[:, 0], return_counts=True)
        return {"Pneumonia": {float(v): int(c) for v, c in zip(vals, cnts)}}

    def __repr__(self):
        pos = int((self.labels[:, 0] == 1).sum())
        neg = int((self.labels[:, 0] == 0).sum())
        return f"PneumoniaFolderDataset num_samples={len(self)} pathologies={self.pathologies} pos={pos} neg={neg}"

    def __getitem__(self, idx):
        fp, y = self.samples[idx]
        img = imread(fp)
        if img.ndim == 3:
            img = img[..., 0]
        img = xrv.datasets.normalize(img, maxval=255, reshape=True).astype(np.float32)
        if self.data_aug is not None:
            img = self.data_aug(img)
        if self.transform is not None:
            img = self.transform(img)
        return {"img": img, "lab": y, "patientid": os.path.basename(fp), "view": "PA"}
