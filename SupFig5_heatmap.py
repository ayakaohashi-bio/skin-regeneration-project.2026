#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""XZ side-view heatmaps from existing 5-sample collagen segmentation masks.

Requires prior execution of collagen_5samples_stacked.py.
No segmentation, calibration, or thresholds are recomputed here.
"""
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import tifffile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

BASE = Path.home() / 'Desktop' / '3'
RESULTS = BASE / 'collagen_results_auto90'
OUT = RESULTS / 'XZ_side_heatmaps_center50'
SAMPLES = [f'sample{i}' for i in range(1, 6)]
DEPTH_GRID = np.linspace(0, 100, 101)
# Keep the central 50% of X and central 50% of Y for every Z slice.
XY_CENTER_FRACTION = 0.50
# Plot colors only; segmentation masks are not modified.
RED = '#F3A0A6'
CYAN = '#8ED5DB'
# Set to a positive micrometers-per-pixel value ONLY if known.
XY_PIXEL_SIZE_UM = None
# Set to a positive micrometers-per-step value ONLY if known.
Z_STEP_UM = None

RED_CMAP = LinearSegmentedColormap.from_list('red_occupancy', ['#ffffff', RED, '#B23B50'])
CYAN_CMAP = LinearSegmentedColormap.from_list('cyan_occupancy', ['#ffffff', CYAN, '#176C7B'])


def load_mask(path):
    if not path.exists():
        raise FileNotFoundError(f'Mask not found: {path}\nRun collagen_5samples_stacked.py first.')
    with tifffile.TiffFile(path) as tf:
        a = tf.series[0].asarray()
        axes = tf.series[0].axes.upper()
    for i in reversed(range(len(axes))):
        if axes[i] not in 'ZYX' and a.shape[i] == 1:
            a = np.squeeze(a, axis=i)
            axes = axes[:i] + axes[i+1:]
    if len(axes) != 3 or set(axes) != set('ZYX'):
        raise ValueError(f'{path.name}: expected ZYX, got axes={axes}, shape={a.shape}')
    a = np.transpose(a, [axes.index(c) for c in 'ZYX'])
    return a > 0


def read_sample(name):
    r = load_mask(RESULTS / f'{name}_red_only_mask.tif')
    c = load_mask(RESULTS / f'{name}_common_mask.tif')
    if r.shape != c.shape:
        raise ValueError(f'{name}: red-only/common shape mismatch: {r.shape}, {c.shape}')
    if np.any(r & c):
        raise ValueError(f'{name}: red-only and common masks overlap; check input files')
    # Crop XY centrally, preserving all Z planes and the existing segmentation.
    nz, ny, nx = r.shape
    crop_y = max(1, int(round(ny * XY_CENTER_FRACTION)))
    crop_x = max(1, int(round(nx * XY_CENTER_FRACTION)))
    y0 = (ny - crop_y) // 2
    x0 = (nx - crop_x) // 2
    y1, x1 = y0 + crop_y, x0 + crop_x
    r = r[:, y0:y1, x0:x1]
    c = c[:, y0:y1, x0:x1]
    # Mean along Y within the central ROI: each (Z,X) pixel is % positive.
    r_xz = r.mean(axis=1, dtype=np.float32) * 100.0
    c_xz = c.mean(axis=1, dtype=np.float32) * 100.0
    # Profile is fraction of entire XY image at each Z, consistent with previous analysis.
    r_profile = r_xz.mean(axis=1)
    c_profile = c_xz.mean(axis=1)
    z = np.linspace(0, 100, len(r_profile))
    vector = np.concatenate([np.interp(DEPTH_GRID, z, r_profile),
                             np.interp(DEPTH_GRID, z, c_profile)])
    return {'red': r_xz, 'common': c_xz, 'vector': vector, 'shape': r.shape,
            'crop_bounds': (x0, x1, y0, y1), 'original_shape': (nz, ny, nx),
            'red_volume_percent': float(r.mean() * 100),
            'common_volume_percent': float(c.mean() * 100)}


def overlay_rgb(red, common, vmax):
    """White background with red/cyan contributions. Colors blend where both occur."""
    rn = np.clip(red / vmax, 0, 1)[..., None]
    cn = np.clip(common / vmax, 0, 1)[..., None]
    r_color = np.array([243, 160, 166], dtype=np.float32) / 255
    c_color = np.array([142, 213, 219], dtype=np.float32) / 255
    # Multiplicative CMY-like blending; white where no positives.
    rgb = (1 - rn * (1 - r_color)) * (1 - cn * (1 - c_color))
    return np.clip(rgb, 0, 1)


def show_heatmap(ax, a, kind, vmax, title, is_last=False):
    extent = [0, (a[0].shape[1] if kind == 'overlay' else a.shape[1]), 100, 0]  # Z=0 at top
    if kind == 'red':
        ax.imshow(a, cmap=RED_CMAP, vmin=0, vmax=vmax, aspect='auto',
                  interpolation='nearest', extent=extent)
    elif kind == 'common':
        ax.imshow(a, cmap=CYAN_CMAP, vmin=0, vmax=vmax, aspect='auto',
                  interpolation='nearest', extent=extent)
    else:
        ax.imshow(overlay_rgb(*a, vmax), aspect='auto',
                  interpolation='nearest', extent=extent)
    ax.set_title(title, fontsize=11, pad=7)
    ax.set_ylabel('Normalized Z depth (%)')
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlim(0, extent[1])
    ax.set_ylim(100, 0)
    ax.set_xlabel('X position (pixels)' if XY_PIXEL_SIZE_UM is None else 'X position (pixels; see metadata)')
    ax.tick_params(labelsize=9)


def save_one(name, d, vmax):
    fig, axes = plt.subplots(3, 1, figsize=(11.5, 8.4), layout='constrained')
    show_heatmap(axes[0], d['red'], 'red', vmax, f'{name} | Red-only (R+ G−)')
    show_heatmap(axes[1], d['common'], 'common', vmax, f'{name} | Red + green common (R+ G+)')
    show_heatmap(axes[2], (d['red'], d['common']), 'overlay', vmax,
                 f'{name} | Side-view overlay (red-only + common)')
    fig.suptitle('XZ side-view | central 50% XY | all Z slices', fontsize=14, fontweight='bold')
    # One common scale for all samples and both channels.
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0, vmax), cmap=RED_CMAP),
                      ax=axes, location='right', shrink=0.7, pad=0.025)
    cb.set_label(f'Y-direction positive occupancy (%)\nshared display range 0–{vmax:g}%')
    fig.savefig(OUT / f'{name}_XZ_heatmap.png', dpi=250, bbox_inches='tight')
    fig.savefig(OUT / f'{name}_XZ_heatmap.pdf', bbox_inches='tight')
    plt.close(fig)
    tifffile.imwrite(OUT / f'{name}_XZ_red_only_occupancy_percent.tif',
                     d['red'].astype(np.float32))
    tifffile.imwrite(OUT / f'{name}_XZ_common_occupancy_percent.tif',
                     d['common'].astype(np.float32))


def save_montage(data, vmax, representative):
    fig, axes = plt.subplots(5, 3, figsize=(16, 12), layout='constrained')
    titles = ['Red-only', 'Red + green common', 'Overlay']
    for col, title in enumerate(titles):
        axes[0, col].set_title(title, fontsize=13, fontweight='bold')
    for row, name in enumerate(SAMPLES):
        d = data[name]
        images = [(d['red'], 'red'), (d['common'], 'common'), ((d['red'], d['common']), 'overlay')]
        for col, (a, kind) in enumerate(images):
            ax = axes[row, col]
            extent = [0, d['shape'][2], 100, 0]
            if kind == 'overlay':
                ax.imshow(overlay_rgb(*a, vmax), aspect='auto', extent=extent,
                          interpolation='nearest')
            else:
                ax.imshow(a, cmap=RED_CMAP if kind == 'red' else CYAN_CMAP,
                          vmin=0, vmax=vmax, aspect='auto', extent=extent,
                          interpolation='nearest')
            ax.set_ylim(100, 0)
            ax.set_yticks([0, 50, 100])
            ax.tick_params(labelsize=8)
            if col == 0:
                label = name + (' (representative)' if name == representative else '')
                ax.set_ylabel(label + '\nZ depth (%)', fontsize=10)
            if row == 4:
                ax.set_xlabel('X position (pixels)')
    fig.suptitle('All five samples | central 50% XY | all Z slices | shared color scale', fontsize=15)
    fig.savefig(OUT / 'all_5_samples_XZ_comparison.png', dpi=230, bbox_inches='tight')
    fig.savefig(OUT / 'all_5_samples_XZ_comparison.pdf', bbox_inches='tight')
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {name: read_sample(name) for name in SAMPLES}
    # Representative: closest joint red-only + common normalized-depth profile
    # to componentwise 5-sample median, with no image selection by aesthetics.
    profiles = np.stack([data[name]['vector'] for name in SAMPLES])
    median = np.median(profiles, axis=0)
    distances = np.sqrt(np.mean((profiles - median) ** 2, axis=1))
    representative = SAMPLES[int(np.argmin(distances))]
    # A fixed common display scale from all pixels, robust to isolated high occupancy.
    values = np.concatenate([data[n]['red'].ravel() for n in SAMPLES] +
                            [data[n]['common'].ravel() for n in SAMPLES])
    positive = values[values > 0]
    vmax = float(np.percentile(positive, 99)) if len(positive) else 1.0
    vmax = max(vmax, 1.0)
    summary = []
    for i, name in enumerate(SAMPLES):
        d = data[name]
        save_one(name, d, vmax)
        summary.append({'sample': name, 'z_slices': d['shape'][0],
                        'original_height_y_pixels': d['original_shape'][1],
                        'original_width_x_pixels': d['original_shape'][2],
                        'cropped_height_y_pixels': d['shape'][1],
                        'cropped_width_x_pixels': d['shape'][2],
                        'crop_x_start_inclusive': d['crop_bounds'][0],
                        'crop_x_end_exclusive': d['crop_bounds'][1],
                        'crop_y_start_inclusive': d['crop_bounds'][2],
                        'crop_y_end_exclusive': d['crop_bounds'][3],
                        'red_only_volume_percent': d['red_volume_percent'],
                        'common_volume_percent': d['common_volume_percent'],
                        'distance_to_5sample_median_RMSE_percentage_points': distances[i],
                        'selected_representative': name == representative,
                        'shared_display_vmax_percent': vmax})
        print(f'{name}: {d["shape"][0]} Z slices; RMSE to median={distances[i]:.3f} pp')
    pd.DataFrame(summary).to_csv(OUT / 'representative_selection_and_QC.csv', index=False)
    save_montage(data, vmax, representative)
    for suffix in ('png', 'pdf'):
        shutil.copyfile(OUT / f'{representative}_XZ_heatmap.{suffix}',
                        OUT / f'REPRESENTATIVE_XZ_heatmap.{suffix}')
    (OUT / 'README_method.txt').write_text(
        'XZ side-view projection of previously segmented collagen masks.\n'
        'Crop the central 50% in X and central 50% in Y in EVERY retained Z slice.\n'
        'All Z slices are used. The XY crop is centered using integer pixel indices.\n'
        'Each pixel (Z,X) = 100 * mean_Y(binary-positive mask) within the cropped XY ROI.\n'
        'Red-only = C3 positive and C2 negative; common = both positive.\n'
        'Z=0 is first retained slice after Fiji cropping.\n'
        'Z displayed normalized to 0-100% per sample; X shown in pixels.\n'
        'Overlay combines red-only and common occupancy using multiplicative RGB blending.\n'
        'Color scaling uses the shared 99th percentile of nonzero occupancy across all five samples,\n'
        'with values above the display limit clipped; quantitative TIFFs are NOT clipped.\n'
        'Representative selection uses profiles calculated WITHIN the cropped central XY ROI.\n'
        'Representative = minimum RMSE to componentwise five-sample median of red-only and\n'
        'common per-Z XY-area-fraction profiles interpolated onto 101 depth points.\n'
        'Not a fluorescence intensity projection; not a single physical XZ slice.\n'
        'Pixel anisotropy and real physical Z step are not corrected in plot aspect ratio.\n'
        'Thresholding and masks are inherited unchanged from collagen_5samples_stacked.py.\n'
        'Central ROI selection changes the plotted region and representative choice, not the masks.\n',
        encoding='utf-8')
    print(f'\nRepresentative: {representative}')
    print(f'Output folder: {OUT}')
    print('Representative figure: REPRESENTATIVE_XZ_heatmap.png / .pdf')


if __name__ == '__main__':
    main()
