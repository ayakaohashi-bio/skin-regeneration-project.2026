from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from torchvision.models import ResNet50_Weights

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.linalg import pinv

import matplotlib.pyplot as plt


# ============================
# Paths
# ============================
HOME = Path.home()
IMAGE_DIR = HOME / "images"
OUT_DIR = HOME / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================
# Parameters
# ============================
BATCH_SIZE = 16
NUM_WORKERS = 0

# weak brightness normalize
P_LOW, P_HIGH = 0.5, 99.5

# PCA dimension (2 or 3 recommended)
PCA_DIM = 3

# lattice reference (必ず lattice とみなす)
LATTICE_REFERENCE_NAMES = [
    "intact-1.jpg",
    "intact-2.jpg",
    "intact-3.jpg",
    "intact-4.jpg",
    "intact-5.jpg",
    "intact-6.jpg",
    "intact-7.jpg",
    "intact-8.jpg",
    "intact-9.jpg",
    "intact-10.jpg",
    "intact-11.jpg",
    "intact-12.jpg",
    "intact-13.jpg",
    "intact-14.jpg",
    "intact-15.jpg",
    "intact-100.jpg",
    "intact-101.jpg",
    "intact-102.jpg",
    "intact-103.jpg"
]

# distance threshold rule
DIST_Q = 0.8       # intact の距離分布の上位80%
ALPHA = 0.5         # + α×std

# preview
PREVIEW_MAX_IMAGES = 36
PREVIEW_COLS = 6


# ============================
# Utilities
# ============================
def list_images(d):
    exts = ["*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff"]
    paths = []
    for e in exts:
        paths += list(d.rglob(e))
    if not paths:
        raise FileNotFoundError(f"No images in {d}")
    return sorted(paths)

def load_gray01(p: Path):
    """
    画像のサイズ（解像度）は変更しない。
    グレースケール化して 0..1 に正規化し、弱い輝度正規化のみ行う。
    """
    img = Image.open(p).convert("L")  # resizeしない
    arr = np.asarray(img, np.float32) / 255.0
    lo, hi = np.percentile(arr, [P_LOW, P_HIGH])
    return np.clip((arr - lo) / (hi - lo + 1e-6), 0, 1)

def save_input_image_preview(paths, out_path, max_images=36, cols=6):
    """
    入力画像（前処理前）を一覧表示してPNG保存
    """
    sel = paths[:min(len(paths), max_images)]
    n = len(sel)
    cols = min(cols, n)
    rows = (n + cols - 1) // cols

    plt.figure(figsize=(3.2 * cols, 3.2 * rows))
    for i, p in enumerate(sel):
        img = Image.open(p).convert("L")
        ax = plt.subplot(rows, cols, i + 1)
        ax.imshow(img, cmap="gray")
        ax.set_title(Path(p).name, fontsize=8)
        ax.axis("off")

    plt.suptitle(f"Input images preview (showing {n}/{len(paths)})", fontsize=14)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# ============================
# Dataset
# ============================
class ImageDataset(Dataset):
    def __init__(self, paths):
        self.paths = paths
        self.tf = ResNet50_Weights.IMAGENET1K_V2.transforms()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img01 = load_gray01(self.paths[idx])
        img8 = (img01 * 255).astype(np.uint8)
        pil = Image.fromarray(img8, mode="L").convert("RGB")

        # 注意：ここで self.tf が ResNet 用に Resize/Crop を内部的に行います（モデル仕様）
        return self.tf(pil), str(self.paths[idx])


# ============================
# Main
# ============================
@torch.no_grad()
def main():
    paths = list_images(IMAGE_DIR)

    print(f"Found {len(paths)} images")

    # ---- 入力画像プレビュー保存 ----
    save_input_image_preview(
        paths,
        OUT_DIR / "input_images_preview.png",
        max_images=PREVIEW_MAX_IMAGES,
        cols=PREVIEW_COLS
    )
    print("Saved input image preview")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("Device:", device)

    # dataset / loader
    ds = ImageDataset(paths)
    dl = DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    # ResNet50
    model = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = torch.nn.Identity()
    model.eval().to(device)

    feats, out_paths = [], []
    for x, p in dl:
        x = x.to(device)
        f = model(x)
        feats.append(f.cpu().numpy())
        out_paths.extend(p)

    X = np.vstack(feats)

    # ============================
    # PCA
    # ============================
    Xs = StandardScaler().fit_transform(X)
    Xp = PCA(n_components=PCA_DIM, random_state=0).fit_transform(Xs)

    df = pd.DataFrame(Xp, columns=[f"pc{i+1}" for i in range(PCA_DIM)])
    df["path"] = out_paths
    df["name"] = [Path(p).name for p in out_paths]

    # ============================
    # Reference selection
    # ============================
    is_ref = df["name"].isin(LATTICE_REFERENCE_NAMES)
    if is_ref.sum() < PCA_DIM + 1:
        raise ValueError("Too few lattice reference images")

    X_ref = df.loc[is_ref, [f"pc{i+1}" for i in range(PCA_DIM)]].to_numpy()

    # ============================
    # Mahalanobis distance
    # ============================
    mu = X_ref.mean(axis=0)
    cov = np.cov(X_ref, rowvar=False)
    cov_inv = pinv(cov)

    def mahalanobis(x):
        d = x - mu
        return np.sqrt(d @ cov_inv @ d.T)

    df["mahal_dist"] = df[[f"pc{i+1}" for i in range(PCA_DIM)]].apply(
        lambda r: mahalanobis(r.to_numpy()), axis=1
    )

    # threshold
    ref_dist = df.loc[is_ref, "mahal_dist"].to_numpy()
    thr = np.quantile(ref_dist, DIST_Q) + ALPHA * ref_dist.std()

    df["lattice_pred"] = (df["mahal_dist"] <= thr).astype(int)
    df.loc[is_ref, "lattice_pred"] = 1

    # ============================
    # Save results
    # ============================
    out_csv = OUT_DIR / "resnet50_pca_mahalanobis.csv"
    df.to_csv(out_csv, index=False)

    # ============================
    # Visualization (PC1 vs PC2)
    # ============================
    plt.figure(figsize=(7, 6))
    for k in [0, 1]:
        sub = df[df["lattice_pred"] == k]
        plt.scatter(sub["pc1"], sub["pc2"], label=f"class {k}")

    ref_df = df[is_ref]
    plt.scatter(
        ref_df["pc1"], ref_df["pc2"],
        s=120, facecolors="none", edgecolors="k",
        label="intact reference"
    )

    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "pc1_pc2_mahalanobis.png", dpi=200)
    plt.close()

    print("Saved results:")
    print(" -", out_csv)
    print(" -", OUT_DIR / "pc1_pc2_mahalanobis.png")
    print(" -", OUT_DIR / "input_images_preview.png")
    print("Mahalanobis threshold:", thr)


if __name__ == "__main__":
    main()
