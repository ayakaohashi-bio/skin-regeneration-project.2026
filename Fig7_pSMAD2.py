
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# ============================================================
# 設定
# ============================================================
base_dir = Path.home() / "Desktop" / "pSMAD"

group_dirs = {
    "DMSO": base_dir / "DMSO",
    "SB": base_dir / "SB"
}

radius = 3  # 円形ROIの半径（pixel）

image_extensions = (
    ".jpg", ".jpeg", ".png",
    ".tif", ".tiff", ".bmp"
)

output_csv = (
    base_dir / "pSMAD_epidermis_dermis_intensity_results.csv"
)
summary_csv = (
    base_dir / "pSMAD_epidermis_dermis_summary.csv"
)
ratio_csv = (
    base_dir / "pSMAD_dermis_epidermis_ratio.csv"
)

output_image_dir = base_dir / "measured_epidermis_dermis"
output_image_dir.mkdir(parents=True, exist_ok=True)


# ============================================================
# 円形ROIの輝度測定
# ============================================================
def measure_circle(image, x, y, radius=3):
    x, y = int(round(x)), int(round(y))
    height, width = image.shape

    if not (0 <= x < width and 0 <= y < height):
        return None

    yy, xx = np.ogrid[:height, :width]

    mask = (
        (xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2
    )

    values = image[mask]

    return {
        "x": x,
        "y": y,
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values)),
        "integrated": float(np.sum(values)),
        "n_pixels": int(values.size),
    }


# ============================================================
# 画像ファイル一覧
# フォルダ内のすべての対応画像を取得
# ============================================================
def get_image_files(folder):
    return sorted(
        p for p in folder.iterdir()
        if p.is_file()
        and p.suffix.lower() in image_extensions
    )


# ============================================================
# クリックによる測定点の選択
# ============================================================
def select_points(img_rgb, title, existing_points=None):
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(img_rgb)

    for point in existing_points or []:
        ax.scatter(
            point["x"],
            point["y"],
            s=70,
            facecolors="none",
            edgecolors=point["color"],
            linewidths=2
        )

        ax.text(
            point["x"] + 5,
            point["y"],
            point["label"],
            color=point["color"],
            fontsize=10
        )

    ax.set_title(title)
    ax.axis("off")
    plt.show(block=False)

    points = plt.ginput(n=-1, timeout=0)

    plt.close(fig)
    return points


# ============================================================
# 画像の読み込み
# ============================================================
def read_image(image_path):
    img_bgr = cv2.imread(
        str(image_path),
        cv2.IMREAD_UNCHANGED
    )

    if img_bgr is None:
        raise ValueError(
            f"画像を読み込めません: {image_path}"
        )

    if img_bgr.ndim == 2:
        green = img_bgr.astype(np.float64)
        img_rgb = cv2.cvtColor(
            img_bgr,
            cv2.COLOR_GRAY2RGB
        )

    elif img_bgr.shape[2] == 4:
        img_rgb = cv2.cvtColor(
            img_bgr,
            cv2.COLOR_BGRA2RGB
        )
        green = img_rgb[:, :, 1].astype(np.float64)

    else:
        img_rgb = cv2.cvtColor(
            img_bgr,
            cv2.COLOR_BGR2RGB
        )
        green = img_rgb[:, :, 1].astype(np.float64)

    return img_rgb, green


# ============================================================
# 1画像の解析
# ============================================================
def analyze_image(image_path, group_name):
    print(
        f"\n{'=' * 65}\n"
        f"Group: {group_name} / Image: {image_path.name}"
    )

    try:
        img_rgb, green = read_image(image_path)
    except (ValueError, cv2.error) as exc:
        print(exc)
        return []

    # Backgroundの測定
    print(
        "STEP 1: Backgroundを複数点クリック → Enterで終了"
    )

    background_points = select_points(
        img_rgb,
        f"{group_name} / {image_path.name}\n"
        "Background → Enter"
    )

    background_results = [
        measure_circle(green, x, y, radius)
        for x, y in background_points
    ]

    background_results = [
        r for r in background_results
        if r is not None
    ]

    if not background_results:
        print(
            "Backgroundが未選択のため、"
            "この画像をスキップします。"
        )
        return []

    background_values = [
        r["mean"] for r in background_results
    ]

    background_mean = float(
        np.mean(background_values)
    )

    background_sd = (
        float(np.std(background_values, ddof=1))
        if len(background_values) > 1
        else 0.0
    )

    print(
        f"Background mean = {background_mean:.3f}, "
        f"SD = {background_sd:.3f}"
    )

    plotted_points = [
        {
            "x": r["x"],
            "y": r["y"],
            "label": f"B{i}",
            "color": "cyan"
        }
        for i, r in enumerate(background_results, 1)
    ]

    all_image_results = []

    # Epidermis・Dermisの測定
    for tissue, color in (
        ("Epidermis", "yellow"),
        ("Dermis", "magenta")
    ):

        print(
            f"STEP: {tissue}の測定点をクリック → Enterで終了"
        )

        points = select_points(
            img_rgb,
            f"{group_name} / {image_path.name}\n"
            f"{tissue} → Enter",
            existing_points=plotted_points
        )

        tissue_results = []

        for i, (x, y) in enumerate(points, 1):
            measured = measure_circle(
                green, x, y, radius
            )

            if measured is None:
                continue

            n = measured["n_pixels"]

            # 背景補正後の平均Green輝度
            # マイナスの場合は0
            corrected_mean = max(
                measured["mean"] - background_mean,
                0.0
            )

            # 背景補正後の積算Green輝度
            # マイナスの場合は0
            corrected_integrated = max(
                measured["integrated"]
                - background_mean * n,
                0.0
            )

            result = {
                "Group": group_name,
                "Image": image_path.name,
                "Tissue": tissue,
                "Point": i,
                "X": measured["x"],
                "Y": measured["y"],
                "Radius_pixel": radius,
                "N_pixels": n,
                "Raw_Green": measured["mean"],
                "Background_Mean": background_mean,
                "Background_SD": background_sd,
                "Corrected_Green": corrected_mean,
                "Integrated_Green": measured["integrated"],
                "Corrected_Integrated_Green": corrected_integrated,
                "Median_Green": measured["median"],
                "SD_Green": measured["std"],
            }

            tissue_results.append(result)

            plotted_points.append({
                "x": measured["x"],
                "y": measured["y"],
                "label": (
                    f"{'E' if tissue == 'Epidermis' else 'D'}{i}"
                ),
                "color": color
            })

            print(
                f"  {tissue} {i}: "
                f"mean={corrected_mean:.3f}, "
                f"integrated={corrected_integrated:.3f}"
            )

        all_image_results.extend(tissue_results)

    # ========================================================
    # 測定位置を記録した画像の保存
    # ========================================================
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(img_rgb)

    for point in plotted_points:
        ax.scatter(
            point["x"],
            point["y"],
            s=80,
            facecolors="none",
            edgecolors=point["color"],
            linewidths=2
        )

        ax.text(
            point["x"] + 5,
            point["y"],
            point["label"],
            color=point["color"],
            fontsize=10
        )

    ax.set_title(
        f"{group_name} / {image_path.name}\n"
        f"Background mean = {background_mean:.2f}"
    )

    ax.axis("off")

    group_output_dir = output_image_dir / group_name

    group_output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    save_path = (
        group_output_dir
        / f"{image_path.stem}_measured.png"
    )

    fig.savefig(
        save_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        f"測定位置画像保存: {save_path}"
    )

    return all_image_results


# ============================================================
# 全画像の処理
# DMSO・SBのフォルダ内の全画像を解析
# ============================================================
def main():
    all_results = []

    for group_name, folder in group_dirs.items():
        print(f"\nProcessing group: {group_name}")

        if not folder.is_dir():
            print(f"フォルダがありません: {folder}")
            continue

        image_files = get_image_files(folder)

        print(
            f"{group_name}群: {len(image_files)}枚の画像を解析します。"
        )

        # 枚数制限なし：すべての画像を解析
        for image_path in image_files:
            all_results.extend(
                analyze_image(image_path, group_name)
            )

    if not all_results:
        print("測定データがありません。")
        return

    # ========================================================
    # 各測定点のCSV
    # ========================================================
    df = pd.DataFrame(all_results)

    df.to_csv(
        output_csv,
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 画像×組織ごとの集計
    # ========================================================
    summary_df = df.groupby(
        ["Group", "Image", "Tissue"],
        as_index=False
    ).agg(
        N_points=("Corrected_Green", "count"),
        Mean_Raw_Green=("Raw_Green", "mean"),
        Mean_Corrected_Green=("Corrected_Green", "mean"),
        SD_Corrected_Green=("Corrected_Green", "std"),
        Median_Corrected_Green=("Corrected_Green", "median"),
        Mean_Integrated_Green=("Integrated_Green", "mean"),
        Mean_Corrected_Integrated_Green=(
            "Corrected_Integrated_Green", "mean"
        ),
        Sum_Integrated_Green=("Integrated_Green", "sum"),
        Sum_Corrected_Integrated_Green=(
            "Corrected_Integrated_Green", "sum"
        ),
        Background_Mean=("Background_Mean", "mean")
    )

    summary_df.to_csv(
        summary_csv,
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # Dermis / Epidermis 比
    # ========================================================
    ratios = []

    for (group, image), subset in summary_df.groupby(
        ["Group", "Image"]
    ):
        record = {
            "Group": group,
            "Image": image
        }

        for column, prefix in (
            ("Mean_Corrected_Green", "Mean"),
            (
                "Mean_Corrected_Integrated_Green",
                "Integrated"
            )
        ):

            values = dict(
                zip(
                    subset["Tissue"],
                    subset[column]
                )
            )

            epi = values.get("Epidermis", np.nan)
            derm = values.get("Dermis", np.nan)

            record[f"Epidermis_{prefix}"] = epi
            record[f"Dermis_{prefix}"] = derm

            record[
                f"Dermis_Epidermis_{prefix}_Ratio"
            ] = (
                derm / epi
                if pd.notna(epi) and epi != 0
                else np.nan
            )

        ratios.append(record)

    pd.DataFrame(ratios).to_csv(
        ratio_csv,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n解析終了。保存先:")

    for path in (
        output_csv,
        summary_csv,
        ratio_csv,
        output_image_dir
    ):
        print(path)


if __name__ == "__main__":
    main()
