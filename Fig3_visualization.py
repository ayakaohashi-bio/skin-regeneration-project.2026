
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import plotly.graph_objects as go


# ============================================================
# Paths
# ============================================================
HOME = Path.home()

CSV_PATH = (
    HOME
    / "Desktop"
    / "resnet50_pca_mahalanobis"
    / "resnet50_pca_mahalanobis.csv"
)

OUT_DIR = CSV_PATH.parent
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Params（解析時と合わせる）
# ============================================================
DIST_Q = 0.8
ALPHA = 0.5


# ============================================================
# Grouping
# ============================================================
def group_from_name(name: str) -> str:
    s = str(name)

    if s.startswith("8cm"):
        return "8cm"

    if s.startswith("12cm"):
        return "12cm"

    if s.startswith("intact"):
        return "intact"

    return "other"


group_order = [
    "8cm",
    "12cm",
    "intact",
    "other"
]

group_colors_mpl = {
    "8cm": "tab:blue",
    "12cm": "tab:orange",
    "intact": "tab:green",
    "other": "tab:gray",
}

group_colors_plotly = {
    "8cm": "blue",
    "12cm": "orange",
    "intact": "green",
    "other": "gray",
}

marker_map_mpl = {
    1: "o",
    0: "x"
}

symbol_map_plotly = {
    1: "circle",
    0: "x"
}


# ============================================================
# Ellipsoid helpers
# ============================================================
def mahal_ellipsoid(
    mu,
    cov,
    radius,
    n_u=48,
    n_v=24
):
    lam, V = np.linalg.eigh(cov)

    lam = np.clip(
        lam,
        1e-12,
        None
    )

    u = np.linspace(
        0,
        2 * np.pi,
        n_u
    )

    v = np.linspace(
        0,
        np.pi,
        n_v
    )

    uu, vv = np.meshgrid(u, v)

    xs = np.cos(uu) * np.sin(vv)
    ys = np.sin(uu) * np.sin(vv)
    zs = np.cos(vv)

    S = np.stack(
        [xs, ys, zs],
        axis=0
    ).reshape(3, -1)

    scales = radius * np.sqrt(lam)

    E = V @ (
        scales[:, None] * S
    )

    E = E + mu[:, None]

    X = E[0, :].reshape(xs.shape)
    Y = E[1, :].reshape(xs.shape)
    Z = E[2, :].reshape(xs.shape)

    return X, Y, Z


def ellipse_2d_from_cov(
    mu2,
    cov2,
    radius,
    n=240
):
    lam, V = np.linalg.eigh(cov2)

    lam = np.clip(
        lam,
        1e-12,
        None
    )

    t = np.linspace(
        0,
        2 * np.pi,
        n
    )

    circle = np.stack(
        [np.cos(t), np.sin(t)],
        axis=0
    )

    scales = radius * np.sqrt(lam)

    E = V @ (
        scales[:, None] * circle
    )

    E = E + mu2[:, None]

    return E[0, :], E[1, :]


# ============================================================
# Load CSV
# ============================================================
df = pd.read_csv(CSV_PATH)

need = {
    "pc1",
    "pc2",
    "pc3",
    "lattice_pred",
    "mahal_dist",
    "name"
}

missing = need - set(df.columns)

if missing:
    raise ValueError(
        f"Missing columns in CSV: {missing}"
    )

df["group"] = df["name"].apply(
    group_from_name
)


# ============================================================
# Reference (intact)
# ============================================================
is_ref = df["group"] == "intact"

if is_ref.sum() < 5:
    raise ValueError(
        "Too few intact reference images (need >= 5)."
    )

X_ref = df.loc[
    is_ref,
    ["pc1", "pc2", "pc3"]
].to_numpy()

mu = X_ref.mean(axis=0)

cov = np.cov(
    X_ref,
    rowvar=False
)

ref_dist = df.loc[
    is_ref,
    "mahal_dist"
].to_numpy()

thr = float(
    np.quantile(ref_dist, DIST_Q)
    + ALPHA * ref_dist.std()
)

print("Loaded:", CSV_PATH)

print(
    "Reference (intact) n =",
    int(is_ref.sum())
)

print(
    "Threshold (re-estimated) thr =",
    thr
)


# ============================================================
# Build ellipsoid
# ============================================================
Xe, Ye, Ze = mahal_ellipsoid(
    mu,
    cov,
    thr,
    n_u=52,
    n_v=26
)


# ============================================================
# XYZ軸のスケール統一
# ============================================================

# PCAデータと楕円体の両方を含む
all_x = np.concatenate([
    df["pc1"].to_numpy(),
    Xe.ravel()
])

all_y = np.concatenate([
    df["pc2"].to_numpy(),
    Ye.ravel()
])

all_z = np.concatenate([
    df["pc3"].to_numpy(),
    Ze.ravel()
])

# XYZ各軸の最小値
mins = np.array([
    np.min(all_x),
    np.min(all_y),
    np.min(all_z)
])

# XYZ各軸の最大値
maxs = np.array([
    np.max(all_x),
    np.max(all_y),
    np.max(all_z)
])

# 各軸の中心
centers = (mins + maxs) / 2

# 最大のデータ範囲を取得
max_range = float(
    np.max(maxs - mins)
)

# 全座標が同じ場合にも対応
if max_range == 0:
    max_range = 1.0

# 10%の余白を確保
half_range = max_range * 0.55

# 全軸で同じ目盛り間隔
tick_interval = max_range / 5

# 軸の表示範囲
x_range = [
    centers[0] - half_range,
    centers[0] + half_range
]

y_range = [
    centers[1] - half_range,
    centers[1] + half_range
]

z_range = [
    centers[2] - half_range,
    centers[2] + half_range
]

print("\nXYZ axis settings")
print("X range:", x_range)
print("Y range:", y_range)
print("Z range:", z_range)
print("Tick interval:", tick_interval)


# ============================================================
# A) Static 3D PNG (Matplotlib)
# ============================================================
fig = plt.figure(
    figsize=(10, 9)
)

ax = fig.add_subplot(
    111,
    projection="3d"
)

# Scatter points
for g in group_order:

    subg = df[
        df["group"] == g
    ]

    for lp in [0, 1]:

        sub = subg[
            subg["lattice_pred"] == lp
        ]

        if len(sub) == 0:
            continue

        ax.scatter(
            sub["pc1"],
            sub["pc2"],
            sub["pc3"],
            c=group_colors_mpl[g],
            marker=marker_map_mpl[lp],
            alpha=0.75,
            s=28,
            label=(
                f"{g} | "
                f"{'lattice' if lp == 1 else 'non'} "
                f"(n={len(sub)})"
            )
        )


# Reference highlight
ref_df = df[is_ref]

ax.scatter(
    ref_df["pc1"],
    ref_df["pc2"],
    ref_df["pc3"],
    s=70,
    facecolors="none",
    edgecolors="k",
    linewidths=1.5,
    label=(
        f"intact reference "
        f"(n={len(ref_df)})"
    )
)


# Ellipsoid wireframe
ax.plot_wireframe(
    Xe,
    Ye,
    Ze,
    rstride=2,
    cstride=2,
    linewidth=0.6,
    alpha=0.35,
    color="black"
)


# ============================================================
# Matplotlib XYZ軸の統一
# ============================================================
ax.set_xlim(x_range)
ax.set_ylim(y_range)
ax.set_zlim(z_range)

# XYZ軸の物理的な表示比率を統一
ax.set_box_aspect((1, 1, 1))

# 目盛り間隔を統一
ax.xaxis.set_major_locator(
    MultipleLocator(tick_interval)
)

ax.yaxis.set_major_locator(
    MultipleLocator(tick_interval)
)

ax.zaxis.set_major_locator(
    MultipleLocator(tick_interval)
)

ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_zlabel("PC3")

ax.set_title(
    "3D PCA + Mahalanobis equal-distance ellipsoid\n"
    "Equal XYZ axis scale"
)

ax.legend(
    fontsize=7,
    loc="best"
)

# 視点を設定
ax.view_init(
    elev=25,
    azim=45
)

plt.tight_layout()

out_png_3d = (
    OUT_DIR
    / "pca3d_with_mahal_ellipsoid_equal_axes.png"
)

plt.savefig(
    out_png_3d,
    dpi=220,
    bbox_inches="tight"
)

plt.close()

print("Saved:", out_png_3d)


# ============================================================
# B) 2D PC1-PC2 with projected ellipse (PNG)
# ============================================================
fig2, ax2 = plt.subplots(
    figsize=(8, 7)
)

for g in group_order:

    subg = df[
        df["group"] == g
    ]

    for lp in [0, 1]:

        sub = subg[
            subg["lattice_pred"] == lp
        ]

        if len(sub) == 0:
            continue

        ax2.scatter(
            sub["pc1"],
            sub["pc2"],
            c=group_colors_mpl[g],
            marker=marker_map_mpl[lp],
            alpha=0.8,
            label=(
                f"{g} | "
                f"{'lattice' if lp == 1 else 'non'} "
                f"(n={len(sub)})"
            )
        )


# Reference highlight
ax2.scatter(
    ref_df["pc1"],
    ref_df["pc2"],
    s=120,
    facecolors="none",
    edgecolors="k",
    linewidths=1.5,
    label="intact reference"
)


# Projected ellipse
mu2 = mu[:2]
cov2 = cov[:2, :2]

ex, ey = ellipse_2d_from_cov(
    mu2,
    cov2,
    thr,
    n=240
)

ax2.plot(
    ex,
    ey,
    "k--",
    linewidth=1.2,
    label=(
        "Mahalanobis ellipse "
        "(PC1-PC2 projection)"
    )
)

ax2.set_xlabel("PC1")
ax2.set_ylabel("PC2")

ax2.set_title(
    "PC1-PC2 + Mahalanobis ellipse projection"
)

# 2Dも数値1単位あたりの長さを統一
ax2.set_aspect(
    "equal",
    adjustable="box"
)

ax2.legend(
    fontsize=8,
    loc="best"
)

plt.tight_layout()

out_png_2d = (
    OUT_DIR
    / "pc1_pc2_with_mahal_ellipse_equal_axes.png"
)

plt.savefig(
    out_png_2d,
    dpi=220,
    bbox_inches="tight"
)

plt.close()

print("Saved:", out_png_2d)


# ============================================================
# C) Interactive 3D HTML (Plotly)
# ============================================================
fig3 = go.Figure()


# Scatter
for g in group_order:

    subg = df[
        df["group"] == g
    ]

    for lp in [0, 1]:

        sub = subg[
            subg["lattice_pred"] == lp
        ]

        if len(sub) == 0:
            continue

        fig3.add_trace(
            go.Scatter3d(
                x=sub["pc1"],
                y=sub["pc2"],
                z=sub["pc3"],
                mode="markers",
                name=(
                    f"{g} | "
                    f"{'lattice' if lp == 1 else 'non'} "
                    f"(n={len(sub)})"
                ),
                marker=dict(
                    size=6,
                    color=group_colors_plotly[g],
                    symbol=symbol_map_plotly[lp],
                    opacity=0.85
                ),
                text=sub["name"],
                customdata=sub[
                    ["mahal_dist"]
                ].to_numpy(),
                hovertemplate=(
                    "<b>%{text}</b><br>"
                    "PC1=%{x:.2f}<br>"
                    "PC2=%{y:.2f}<br>"
                    "PC3=%{z:.2f}<br>"
                    "MahDist=%{customdata[0]:.2f}"
                    "<extra></extra>"
                )
            )
        )


# Reference highlight
fig3.add_trace(
    go.Scatter3d(
        x=ref_df["pc1"],
        y=ref_df["pc2"],
        z=ref_df["pc3"],
        mode="markers",
        name=(
            f"intact reference "
            f"(n={len(ref_df)})"
        ),
        marker=dict(
            size=8,
            color="black",
            symbol="circle"
        ),
        text=ref_df["name"],
        hovertemplate=(
            "<b>%{text}</b><br>"
            "Reference intact"
            "<extra></extra>"
        )
    )
)


# Ellipsoid surface
fig3.add_trace(
    go.Surface(
        x=Xe,
        y=Ye,
        z=Ze,
        opacity=0.22,
        showscale=False,
        colorscale="Greys",
        name="Mahalanobis surface",
        hoverinfo="skip"
    )
)


# ============================================================
# Plotly XYZ軸の統一
# ============================================================
fig3.update_layout(
    title=(
        "Interactive 3D PCA + Mahalanobis "
        "equal-distance surface"
    ),

    scene=dict(
        xaxis=dict(
            title="PC1",
            range=x_range,
            dtick=tick_interval
        ),

        yaxis=dict(
            title="PC2",
            range=y_range,
            dtick=tick_interval
        ),

        zaxis=dict(
            title="PC3",
            range=z_range,
            dtick=tick_interval
        ),

        # XYZの表示範囲が同じなのでcubeで等スケール
        aspectmode="cube"
    ),

    legend=dict(
        itemsizing="constant"
    ),

    width=1000,
    height=850
)


out_html = (
    OUT_DIR
    / "interactive_3d_pca_mahalanobis_equal_axes.html"
)

fig3.write_html(
    out_html,
    include_plotlyjs=True
)

print("Saved:", out_html)

print(
    "\nDONE. Open the HTML in your browser "
    "to rotate the 3D plot."
)
