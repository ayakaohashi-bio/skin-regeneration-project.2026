from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


# ============================================================
# 設定
# ============================================================

# Desktop/procollagen
base_dir = Path.home() / "Desktop" / "procollagen"

# 解析対象フォルダ
group_dirs = {
    "12cm": base_dir / "12cm",
    "8cm": base_dir / "8cm"
}

# クリック点周囲の円形ROI半径 [pixel]
radius = 3

# 対応する画像形式
image_extensions = [
    ".jpg",
    ".jpeg",
    ".png",
    ".tif",
    ".tiff",
    ".bmp"
]

# ============================================================
# 出力ファイル
# ============================================================

# 各測定点
output_csv = (
    base_dir
    / "procollagen_epidermis_dermis_intensity_results.csv"
)

# 画像ごとのsummary
summary_csv = (
    base_dir
    / "procollagen_epidermis_dermis_summary.csv"
)

# Dermis / Epidermis ratio
ratio_csv = (
    base_dir
    / "procollagen_dermis_epidermis_ratio.csv"
)

# 測定位置を記録した画像
output_image_dir = (
    base_dir
    / "measured_epidermis_dermis"
)

output_image_dir.mkdir(
    exist_ok=True
)


# ============================================================
# 円形ROI測定関数
# ============================================================

def measure_circle(image, x, y, radius=3):

    x = int(round(x))
    y = int(round(y))

    height, width = image.shape

    # 画像外チェック
    if (
        x < 0
        or x >= width
        or y < 0
        or y >= height
    ):
        return None

    yy, xx = np.ogrid[
        :height,
        :width
    ]

    mask = (
        (xx - x) ** 2
        + (yy - y) ** 2
        <= radius ** 2
    )

    values = image[mask]

    return {
        "x": x,
        "y": y,
        "mean": float(
            np.mean(values)
        ),
        "median": float(
            np.median(values)
        ),
        "std": float(
            np.std(values)
        ),
        "n_pixels": int(
            len(values)
        )
    }


# ============================================================
# フォルダ内の画像を取得
# ============================================================

def get_image_files(folder):

    files = []

    for extension in image_extensions:

        files.extend(
            folder.glob(
                f"*{extension}"
            )
        )

        files.extend(
            folder.glob(
                f"*{extension.upper()}"
            )
        )

    return sorted(
        set(files)
    )


# ============================================================
# 点選択関数
# ============================================================

def select_points(
    img_rgb,
    title,
    existing_points=None
):

    fig, ax = plt.subplots(
        figsize=(12, 8)
    )

    ax.imshow(
        img_rgb
    )

    # 既に選択した点を表示
    if existing_points is not None:

        for item in existing_points:

            ax.scatter(
                item["x"],
                item["y"],
                s=70,
                facecolors="none",
                edgecolors=item["color"],
                linewidths=2
            )

            ax.text(
                item["x"] + 5,
                item["y"],
                item["label"],
                color=item["color"],
                fontsize=10
            )

    ax.set_title(
        title
    )

    ax.axis(
        "off"
    )

    # クリック
    points = plt.ginput(
        n=-1,
        timeout=0
    )

    plt.close(
        fig
    )

    return points


# ============================================================
# 1画像解析
# ============================================================

def analyze_image(
    image_path,
    group_name
):

    print("\n")
    print(
        "=" * 80
    )
    print(
        f"Group : {group_name}"
    )
    print(
        f"Image : {image_path.name}"
    )
    print(
        "=" * 80
    )

    # --------------------------------------------------------
    # 画像読み込み
    # --------------------------------------------------------

    img_bgr = cv2.imread(
        str(image_path),
        cv2.IMREAD_UNCHANGED
    )

    if img_bgr is None:

        print(
            f"画像を読み込めません:\n"
            f"{image_path}"
        )

        return []


    # --------------------------------------------------------
    # Green channel取得
    # --------------------------------------------------------

    if len(
        img_bgr.shape
    ) == 2:

        # grayscale画像
        green = (
            img_bgr.astype(
                float
            )
        )

        img_rgb = cv2.cvtColor(
            img_bgr,
            cv2.COLOR_GRAY2RGB
        )

    else:

        # BGR → RGB
        img_rgb = cv2.cvtColor(
            img_bgr,
            cv2.COLOR_BGR2RGB
        )

        # Green channel
        green = (
            img_rgb[:, :, 1]
            .astype(float)
        )


    # ========================================================
    # STEP 1
    # Background
    # ========================================================

    print("\n")
    print(
        "STEP 1: Background"
    )
    print(
        "Backgroundを複数点クリックしてください。"
    )
    print(
        "終了したら Enter を押してください。"
    )

    background_points = select_points(

        img_rgb,

        (
            f"{group_name} / "
            f"{image_path.name}\n"
            "STEP 1: Backgroundを選択\n"
            "複数点クリック → Enter"
        )

    )


    # --------------------------------------------------------
    # Background測定
    # --------------------------------------------------------

    background_results = []

    for x, y in background_points:

        result = measure_circle(
            green,
            x,
            y,
            radius
        )

        if result is not None:

            background_results.append(
                result
            )


    if len(
        background_results
    ) == 0:

        print(
            "Backgroundが選択されなかったため、"
            "この画像をスキップします。"
        )

        return []


    background_values = [
        r["mean"]
        for r in background_results
    ]


    background_mean = float(
        np.mean(
            background_values
        )
    )


    background_sd = float(

        np.std(
            background_values,
            ddof=1
        )

        if len(
            background_values
        ) > 1

        else 0

    )


    print(
        "\nBackground values"
    )

    for i, r in enumerate(
        background_results,
        1
    ):

        print(
            f"B{i}: "
            f"{r['mean']:.2f}"
        )


    print(
        f"\nBackground mean = "
        f"{background_mean:.2f}"
    )

    print(
        f"Background SD   = "
        f"{background_sd:.2f}"
    )


    # ========================================================
    # 選択済み点の表示情報
    # ========================================================

    plotted_points = []

    for i, r in enumerate(
        background_results,
        1
    ):

        plotted_points.append(
            {
                "x": r["x"],
                "y": r["y"],
                "label": f"B{i}",
                "color": "cyan"
            }
        )


    # ========================================================
    # STEP 2
    # Epidermis
    # ========================================================

    print("\n")
    print(
        "STEP 2: Epidermis"
    )
    print(
        "表皮の測定点をクリックしてください。"
    )
    print(
        "終了したら Enter を押してください。"
    )

    epidermis_points = select_points(

        img_rgb,

        (
            f"{group_name} / "
            f"{image_path.name}\n"
            "STEP 2: Epidermisを選択\n"
            "複数点クリック → Enter"
        ),

        existing_points=plotted_points

    )


    # --------------------------------------------------------
    # Epidermis測定
    # --------------------------------------------------------

    epidermis_results = []

    for i, (x, y) in enumerate(
        epidermis_points,
        1
    ):

        result = measure_circle(
            green,
            x,
            y,
            radius
        )

        if result is None:
            continue


        corrected = (
            result["mean"]
            - background_mean
        )


        epidermis_results.append(
            {
                "Group":
                    group_name,

                "Image":
                    image_path.name,

                "Tissue":
                    "Epidermis",

                "Point":
                    i,

                "X":
                    result["x"],

                "Y":
                    result["y"],

                "Radius_pixel":
                    radius,

                "Raw_Green":
                    result["mean"],

                "Background_Mean":
                    background_mean,

                "Background_SD":
                    background_sd,

                "Corrected_Green":
                    corrected,

                "Median_Green":
                    result["median"],

                "SD_Green":
                    result["std"],

                "N_pixels":
                    result["n_pixels"]
            }
        )


    # Epidermis位置を次画面で表示
    for r in epidermis_results:

        plotted_points.append(
            {
                "x": r["X"],
                "y": r["Y"],
                "label":
                    f"E{r['Point']}",
                "color":
                    "yellow"
            }
        )


    # ========================================================
    # STEP 3
    # Dermis
    # ========================================================

    print("\n")
    print(
        "STEP 3: Dermis"
    )
    print(
        "真皮の測定点をクリックしてください。"
    )
    print(
        "終了したら Enter を押してください。"
    )

    dermis_points = select_points(

        img_rgb,

        (
            f"{group_name} / "
            f"{image_path.name}\n"
            "STEP 3: Dermisを選択\n"
            "複数点クリック → Enter"
        ),

        existing_points=plotted_points

    )


    # --------------------------------------------------------
    # Dermis測定
    # --------------------------------------------------------

    dermis_results = []

    for i, (x, y) in enumerate(
        dermis_points,
        1
    ):

        result = measure_circle(
            green,
            x,
            y,
            radius
        )

        if result is None:
            continue


        corrected = (
            result["mean"]
            - background_mean
        )


        dermis_results.append(
            {
                "Group":
                    group_name,

                "Image":
                    image_path.name,

                "Tissue":
                    "Dermis",

                "Point":
                    i,

                "X":
                    result["x"],

                "Y":
                    result["y"],

                "Radius_pixel":
                    radius,

                "Raw_Green":
                    result["mean"],

                "Background_Mean":
                    background_mean,

                "Background_SD":
                    background_sd,

                "Corrected_Green":
                    corrected,

                "Median_Green":
                    result["median"],

                "SD_Green":
                    result["std"],

                "N_pixels":
                    result["n_pixels"]
            }
        )


    # ========================================================
    # 結果表示
    # ========================================================

    print("\n")
    print(
        "-" * 60
    )
    print(
        "Epidermis"
    )
    print(
        "-" * 60
    )

    for r in epidermis_results:

        print(
            f"E{r['Point']}  "
            f"Raw={r['Raw_Green']:.2f}  "
            f"Corrected="
            f"{r['Corrected_Green']:.2f}"
        )


    print("\n")
    print(
        "-" * 60
    )
    print(
        "Dermis"
    )
    print(
        "-" * 60
    )

    for r in dermis_results:

        print(
            f"D{r['Point']}  "
            f"Raw={r['Raw_Green']:.2f}  "
            f"Corrected="
            f"{r['Corrected_Green']:.2f}"
        )


    # ========================================================
    # この画像の平均とratioも表示
    # ========================================================

    if (
        len(epidermis_results) > 0
        and
        len(dermis_results) > 0
    ):

        epidermis_mean = np.mean(
            [
                r["Corrected_Green"]
                for r in epidermis_results
            ]
        )

        dermis_mean = np.mean(
            [
                r["Corrected_Green"]
                for r in dermis_results
            ]
        )


        if epidermis_mean != 0:

            ratio = (
                dermis_mean
                /
                epidermis_mean
            )

        else:

            ratio = np.nan


        print("\n")
        print(
            "=" * 60
        )
        print(
            "IMAGE SUMMARY"
        )
        print(
            "=" * 60
        )

        print(
            "Mean corrected Epidermis = "
            f"{epidermis_mean:.2f}"
        )

        print(
            "Mean corrected Dermis    = "
            f"{dermis_mean:.2f}"
        )

        print(
            "Dermis / Epidermis       = "
            f"{ratio:.3f}"
        )


    # ========================================================
    # 測定位置確認画像
    # ========================================================

    fig, ax = plt.subplots(
        figsize=(12, 8)
    )

    ax.imshow(
        img_rgb
    )


    # --------------------------------------------------------
    # Background
    # --------------------------------------------------------

    for i, r in enumerate(
        background_results,
        1
    ):

        ax.scatter(
            r["x"],
            r["y"],
            s=80,
            facecolors="none",
            edgecolors="cyan",
            linewidths=2
        )

        ax.text(
            r["x"] + 5,
            r["y"],
            f"B{i}",
            color="cyan",
            fontsize=10
        )


    # --------------------------------------------------------
    # Epidermis
    # --------------------------------------------------------

    for r in epidermis_results:

        ax.scatter(
            r["X"],
            r["Y"],
            s=80,
            facecolors="none",
            edgecolors="yellow",
            linewidths=2
        )

        ax.text(
            r["X"] + 5,
            r["Y"],
            f"E{r['Point']}",
            color="yellow",
            fontsize=10
        )


    # --------------------------------------------------------
    # Dermis
    # --------------------------------------------------------

    for r in dermis_results:

        ax.scatter(
            r["X"],
            r["Y"],
            s=80,
            facecolors="none",
            edgecolors="magenta",
            linewidths=2
        )

        ax.text(
            r["X"] + 5,
            r["Y"],
            f"D{r['Point']}",
            color="magenta",
            fontsize=10
        )


    ax.set_title(
        (
            f"{group_name} / "
            f"{image_path.name}\n"
            f"Background mean = "
            f"{background_mean:.2f}"
        )
    )

    ax.axis(
        "off"
    )


    # ========================================================
    # 確認画像保存
    # ========================================================

    group_output_dir = (
        output_image_dir
        / group_name
    )

    group_output_dir.mkdir(
        exist_ok=True
    )


    save_path = (
        group_output_dir
        / f"{image_path.stem}_measured.png"
    )


    plt.savefig(
        save_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(
        fig
    )


    print(
        f"\n測定位置画像保存:\n"
        f"{save_path}"
    )


    # ========================================================
    # Epidermis + Dermisを返す
    # ========================================================

    return (
        epidermis_results
        +
        dermis_results
    )


# ============================================================
# 全画像を処理
# ============================================================

all_results = []


for group_name, folder in group_dirs.items():

    print("\n")
    print(
        "#" * 80
    )

    print(
        f"Processing group: "
        f"{group_name}"
    )

    print(
        "#" * 80
    )


    # フォルダ存在確認
    if not folder.exists():

        print(
            f"フォルダがありません:\n"
            f"{folder}"
        )

        continue


    # 画像取得
    image_files = get_image_files(
        folder
    )


    print(
        f"{len(image_files)} images found."
    )


    if len(image_files) == 0:

        print(
            f"画像がありません:\n"
            f"{folder}"
        )

        continue


    # 順番に解析
    for image_path in image_files:

        results = analyze_image(
            image_path,
            group_name
        )

        all_results.extend(
            results
        )


# ============================================================
# 全測定点をCSV保存
# ============================================================

if len(
    all_results
) > 0:

    df = pd.DataFrame(
        all_results
    )


    df.to_csv(
        output_csv,
        index=False
    )


    print("\n")
    print(
        "=" * 80
    )
    print(
        "全測定終了"
    )
    print(
        "=" * 80
    )

    print(
        f"\n全測定点CSV:\n"
        f"{output_csv}"
    )


    # ========================================================
    # 画像 × Tissue summary
    # ========================================================

    summary_df = (

        df
        .groupby(
            [
                "Group",
                "Image",
                "Tissue"
            ],
            as_index=False
        )
        .agg(

            N_points=(
                "Corrected_Green",
                "count"
            ),

            Mean_Raw_Green=(
                "Raw_Green",
                "mean"
            ),

            Mean_Corrected_Green=(
                "Corrected_Green",
                "mean"
            ),

            SD_Corrected_Green=(
                "Corrected_Green",
                "std"
            ),

            Median_Corrected_Green=(
                "Corrected_Green",
                "median"
            ),

            Background_Mean=(
                "Background_Mean",
                "mean"
            )
        )
    )


    summary_df.to_csv(
        summary_csv,
        index=False
    )


    print(
        f"\n画像ごとのsummary:\n"
        f"{summary_csv}"
    )


    # ========================================================
    # Dermis / Epidermis ratio
    # ========================================================

    ratio_df = (

        summary_df
        .pivot(
            index=[
                "Group",
                "Image"
            ],

            columns="Tissue",

            values="Mean_Corrected_Green"
        )
        .reset_index()
    )


    # EpidermisとDermis両方が存在する場合
    if (
        "Epidermis"
        in ratio_df.columns
        and
        "Dermis"
        in ratio_df.columns
    ):

        ratio_df[
            "Dermis_Epidermis_Ratio"
        ] = (

            ratio_df["Dermis"]
            /
            ratio_df["Epidermis"]

        )


        # 表皮を1とした場合のDermis fold
        ratio_df[
            "Epidermis_Normalized"
        ] = 1.0

        ratio_df[
            "Dermis_Normalized"
        ] = ratio_df[
            "Dermis_Epidermis_Ratio"
        ]


        ratio_df.to_csv(
            ratio_csv,
            index=False
        )


        print(
            f"\nDermis / Epidermis ratio:\n"
            f"{ratio_csv}"
        )


        print(
            "\nRatio results:"
        )

        print(
            ratio_df
        )


else:

    print(
        "\n測定データがありません。"
    )


print("\n解析終了")