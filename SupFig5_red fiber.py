#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone: 10 samples, XZ red-only heatmaps and PER-X-COLUMN onset alignment.

Data: ~/Desktop/{3,4}/sample{1..5}/, one C2 and one C3 ZYX TIFF per sample.
ROI: central 50% of X AND central 50% of Y (25% of XY area).
Thresholds: original 5-sample method on WHOLE XY, then crop masks/intensity.
Heatmap: XZ (Y projection) = mean red-only corrected C3 intensity across central Y.
Graph: at each X column, find first sustained Z run with enough red-only Y pixels.
Shift each X column so its own onset is aligned at offset=0. Then sum intensity
across X columns at each offset, preserving all rows after onset.
Missing X columns and missing Z rows are NOT filled with zero.
Different Z lengths: aggregate available samples only; report n at each offset.
Plots: individual sample traces, group mean, and sample SD (ddof=1).
Physical depth: read step1.0/step2.0 from TIFF names and interpolate on a 1-um grid.
Brightness units are globally max-matched background-corrected C3 counts, not calibrated photons.
"""
from pathlib import Path
import re
import warnings
import numpy as np
import pandas as pd
import tifffile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator, MultipleLocator
from skimage.filters import threshold_otsu

HOME = Path.home() / 'Desktop'
OUT = HOME / 'collagen_XZ_redonly_mean_SD_individual_step_brightness_5x2'
GROUPS = {'Set_3': HOME / '3', 'Set_4': HOME / '4'}
SAMPLES = [f'sample{i}' for i in range(1, 6)]
BACKGROUND_PERCENTILE = 5.0
KEEP_PRELIMINARY_PERCENT = 90.0
COMMON_DEPTH_STEP_UM = 1.0  # Common physical depth sampling; no extrapolation
MIN_ONSET_PIXELS_PER_COLUMN = 5  # At least this many red-only Y pixels at one (Z,X).
MIN_ONSET_FRACTION_OF_Y = 0.0  # Optional fraction, e.g. 0.05 = 5% of ROI Y; uses max of both criteria.
MIN_CONSECUTIVE_Z_SLICES = 2  # Require qualifying signal in this many consecutive Z slices.
# Change to 3 or more for stricter onset; these settings affect onset ONLY,
# not the original segmentation, brightness factors, or intensity sum after onset.
# Each sample has its own fluorescence gain/threshold as in original script.
# Brightness matching: strongest background-corrected C3 maximum among all 10 samples.
# All other samples are multiplied by global_max / sample_max (>=1).
# Segmentation is computed BEFORE brightness matching to keep classification unchanged.
# This is display/relative intensity normalization, NOT instrument calibration.
# Heatmaps share a global intensity scale for visual comparison.
RED = '#df3543'
COLORS = {'Set_3': '#c83f55', 'Set_4': '#c83f55'}


def locate_channel(folder, channel):
    files = [p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in ('.tif', '.tiff')]
    pat = re.compile(rf'(?<![A-Za-z0-9]){re.escape(channel)}(?![A-Za-z0-9])', re.I)
    matches = [p for p in files if pat.search(p.stem)]
    if len(matches) != 1:
        raise ValueError(f'{folder}: expected exactly one {channel} TIFF; found {len(matches)}: {[p.name for p in matches]}')
    return matches[0]


def parse_z_step_um(*paths):
    """Read the Z spacing from TIFF filenames, e.g. step1.0 / step2.0.

    If C2 and C3 both specify a step, they must agree. Never silently assume
    a step, since that would invalidate the physical-depth comparison.
    """
    values = []
    for path in paths:
        m = re.search(r'(?i)step[_\s=-]*([0-9]+(?:\.[0-9]+)?)', path.stem)
        if m:
            values.append(float(m.group(1)))
    if not values:
        raise ValueError(f'No step value in TIFF filenames: {[p.name for p in paths]}. '
                         'Expected e.g. step1.0 or step2.0')
    if any(abs(v - values[0]) > 1e-8 for v in values):
        raise ValueError(f'C2/C3 Z steps disagree: {[p.name for p in paths]}: {values}')
    if values[0] <= 0:
        raise ValueError('Z step must be positive')
    return values[0]


def interpolate_physical_profile(values, step_um):
    """Convert aligned slice-index samples to a shared 1-um physical-depth grid.

    The original values are intensity SUMS per acquired Z plane (not integrated
    intensity per micrometre). Interpolation estimates that per-plane signal
    at the requested depth, with no zero padding or extrapolation.
    """
    if not len(values):
        return np.array([], float)
    end = (len(values) - 1) * step_um
    grid = np.arange(0, int(np.floor(end / COMMON_DEPTH_STEP_UM + 1e-9)) + 1,
                     dtype=float) * COMMON_DEPTH_STEP_UM
    native = np.arange(len(values), dtype=float) * step_um
    return np.interp(grid, native, np.asarray(values, dtype=float))


def read_zyx(path):
    with tifffile.TiffFile(path) as tf:
        s = tf.series[0]
        a = s.asarray()
        axes = s.axes.upper()
    for j in reversed(range(len(axes))):
        if axes[j] not in 'ZYX' and a.shape[j] == 1:
            a = np.squeeze(a, axis=j)
            axes = axes[:j] + axes[j+1:]
    if len(axes) != 3 or set(axes) != set('ZYX'):
        raise ValueError(f'{path}: expected ZYX, got axes={axes}, shape={a.shape}')
    a = np.transpose(a, [axes.index(c) for c in 'ZYX'])
    if a.shape[0] < 2:
        raise ValueError(f'{path}: fewer than 2 Z slices')
    return a.astype(np.float32)


def subtract_background(a):
    bg = np.percentile(a, BACKGROUND_PERCENTILE, axis=(1, 2)).astype(np.float32)
    return np.maximum(a - bg[:, None, None], 0)


def otsu_reference(a):
    values = a[np.isfinite(a)]
    if values.size == 0 or values.max() <= values.min():
        raise ValueError('No usable intensity range')
    otsu = float(threshold_otsu(values))
    preliminary = values[values > otsu]
    if preliminary.size < 100:
        raise ValueError('Too few Otsu-positive pixels')
    return otsu, preliminary


def classify(red, green):
    # Original gain calibration: channel-specific initial thresholds, then median
    # red/green ratio among initial overlapping positive pixels.
    ro, rref = otsu_reference(red)
    go, gref = otsu_reference(green)
    rth = float(np.percentile(rref, 100 - KEEP_PRELIMINARY_PERCENT))
    gth = float(np.percentile(gref, 100 - KEEP_PRELIMINARY_PERCENT))
    overlap = (red >= rth) & (green >= gth)
    if np.count_nonzero(overlap) < 100:
        raise ValueError('Too few overlapping positive pixels for gain calibration')
    ratio = red[overlap] / np.maximum(green[overlap], 1e-6)
    gain = float(np.median(ratio[np.isfinite(ratio)]))
    if not np.isfinite(gain) or gain <= 0:
        raise ValueError('Invalid gain')
    adjusted = green * gain
    ro, rr = otsu_reference(red)
    go, gg = otsu_reference(adjusted)
    threshold = float(np.percentile(np.concatenate((rr, gg)), 100 - KEEP_PRELIMINARY_PERCENT))
    mask = (red >= threshold) & ~(adjusted >= threshold)
    return mask, gain, threshold


def center50_slices(height, width):
    y0, y1 = height // 4, height - height // 4
    x0, x1 = width // 4, width - width // 4
    return slice(y0, y1), slice(x0, x1)


def savefig(fig, stem):
    fig.tight_layout()
    fig.savefig(OUT / (stem + '.png'), dpi=220, bbox_inches='tight')
    fig.savefig(OUT / (stem + '.pdf'), bbox_inches='tight')
    plt.close(fig)




def align_each_x_column(signal_zx, count_zx, roi_y_pixels):
    """Align each X column at its own first red-only Z position.

    signal_zx: summed corrected red-only C3 intensity over central Y, shape (Z,X).
    count_zx: number of positive Y pixels at each (Z,X).
    Returns (aligned_sum, aligned_count, contributing_columns, onset_per_x).
    An X column with no onset is excluded. Missing rows beyond each column's
    physical end are NaN conceptually; they are never added as measured zeros.
    """
    zsize, xsize = signal_zx.shape
    onsets = np.full(xsize, -1, dtype=np.int32)
    required = max(int(MIN_ONSET_PIXELS_PER_COLUMN),
                   int(np.ceil(MIN_ONSET_FRACTION_OF_Y * roi_y_pixels)))
    if required < 1 or MIN_CONSECUTIVE_Z_SLICES < 1:
        raise ValueError('Onset thresholds must be >= 1')
    for x in range(xsize):
        passes = count_zx[:, x] >= required
        # The first position starting a sustained run, not a solitary red pixel.
        run = np.convolve(passes.astype(np.int32),
                          np.ones(MIN_CONSECUTIVE_Z_SLICES, dtype=np.int32), mode='valid')
        hits = np.flatnonzero(run == MIN_CONSECUTIVE_Z_SLICES)
        if hits.size:
            onsets[x] = int(hits[0])
    valid = np.flatnonzero(onsets >= 0)
    if not valid.size:
        return np.array([], float), np.array([], int), np.array([], int), onsets
    length = int(np.max(zsize - onsets[valid]))
    sums = np.zeros(length, dtype=np.float64)
    counts = np.zeros(length, dtype=np.int64)
    n_columns = np.zeros(length, dtype=np.int32)
    for x in valid:
        start = int(onsets[x])
        n = zsize - start
        sums[:n] += signal_zx[start:, x]
        counts[:n] += count_zx[start:, x]
        n_columns[:n] += 1
    return sums, counts, n_columns, onsets


def group_summary(profiles, group):
    members = [p for p in profiles if p['set'] == group and len(p['sum'])]
    if not members:
        raise ValueError(f'{group}: no red-only signal found in any X column')
    length = max(len(p['physical_sum']) for p in members)
    mat = np.full((len(members), length), np.nan)
    for i, p in enumerate(members):
        mat[i, :len(p['physical_sum'])] = p['physical_sum']
    rows = []
    for offset in range(length):
        vals = mat[:, offset]
        vals = vals[np.isfinite(vals)]
        # Sample SD (ddof=1); undefined for n=1, deliberately shown as missing.
        sd = float(np.std(vals, ddof=1)) if len(vals) >= 2 else np.nan
        rows.append(dict(set=group, offset_um=offset * COMMON_DEPTH_STEP_UM,
                         n_samples=len(vals), mean_intensity_sum=float(np.mean(vals)),
                         SD_intensity_sum=sd,
                         lower_mean_minus_SD=float(np.mean(vals)-sd) if len(vals)>=2 else np.nan,
                         upper_mean_plus_SD=float(np.mean(vals)+sd) if len(vals)>=2 else np.nan))
    return pd.DataFrame(rows)


def plot_individual(ax, profiles, group, label_samples=True):
    members = [p for p in profiles if p['set'] == group and len(p['physical_sum'])]
    for p in members:
        y = p['physical_sum']
        x = np.arange(len(y)) * COMMON_DEPTH_STEP_UM
        ax.plot(x, y, color=COLORS[group], lw=0.9, alpha=0.30,
                label=f"{group} {p['sample']}" if label_samples else '_nolegend_', zorder=1)


def plot_group(df, group, profiles):
    x = df.offset_um.to_numpy()
    fig, ax = plt.subplots(figsize=(9, 5))
    plot_individual(ax, profiles, group, label_samples=False)
    mean = df.mean_intensity_sum.to_numpy()
    sd = df.SD_intensity_sum.to_numpy()
    ax.plot(x, mean, color=COLORS[group], lw=2.6, label='Mean', zorder=3)
    ax.fill_between(x, np.maximum(0, mean-sd), mean+sd,
                    where=np.isfinite(sd), color=COLORS[group], alpha=.23,
                    label='Mean ± sample SD (n≥2)', zorder=2)
    ax.set(xlim=(0, max(1, float(x[-1]))), xlabel='Depth from per-X-column red onset (µm)',
           ylabel='Sum of globally max-matched red-only C3 intensity (a.u.)',
           title=f'{group}: individual samples and mean ± SD (n up to 5)')
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    savefig(fig, f'03_{group}_mean_SD_individual')


def plot_compare(summaries, profiles):
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for group, df in summaries.items():
        plot_individual(ax, profiles, group, label_samples=False)
        x = df.offset_um.to_numpy()
        mean = df.mean_intensity_sum.to_numpy()
        sd = df.SD_intensity_sum.to_numpy()
        ax.plot(x, mean, color=COLORS[group], lw=2.6,
                label=f'{group} mean', zorder=3)
        ax.fill_between(x, np.maximum(0, mean-sd), mean+sd,
                        where=np.isfinite(sd), color=COLORS[group], alpha=.18,
                        label=f'{group} ±SD (n≥2)', zorder=2)
    ax.set(xlabel='Depth from per-X-column red onset (µm)',
           ylabel='Sum of globally max-matched red-only C3 intensity (a.u.)',
           title='Red-only intensity: Set 3 vs Set 4 (individual samples, mean ± SD)')
    ax.set_xlim(0, max(1, max(float(df.offset_um.max()) for df in summaries.values())))
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    savefig(fig, '04_Set_3_vs_Set_4_per_column_aligned_mean_SD_individual')

    fig, ax = plt.subplots(figsize=(10, 3.5))
    for group, df in summaries.items():
        ax.step(df.offset_um, df.n_samples, where='post', color=COLORS[group], label=group)
    ax.set(xlabel='Depth from per-X-column red onset (µm)',
           ylabel='Number of contributing samples', ylim=(0, 5.5),
           title='Samples with available Z data at each aligned offset')
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    savefig(fig, '05_number_of_samples_by_offset')


def measure_global_red_maxima():
    """First pass: determine C3 background-corrected maximum for every sample."""
    entries = {}
    for group, base in GROUPS.items():
        for sample in SAMPLES:
            folder = base / sample
            if not folder.is_dir():
                raise FileNotFoundError(f'Missing folder: {folder}')
            rp = locate_channel(folder, 'C3')
            raw = read_zyx(rp)
            corrected = subtract_background(raw)
            peak = float(np.max(corrected))
            if not np.isfinite(peak) or peak <= 0:
                raise ValueError(f'{rp}: background-corrected C3 maximum is not positive')
            entries[(group, sample)] = (rp, peak)
            print(f'Brightness scan {group}/{sample}: C3 corrected maximum={peak:.3f}')
            del raw, corrected
    reference = max(peak for _, peak in entries.values())
    factors = {key: reference / peak for key, (_, peak) in entries.items()}
    table = [dict(set=g, sample=sm, C3_file=entries[(g, sm)][0].name,
                  original_corrected_red_max=entries[(g, sm)][1],
                  global_reference_red_max=reference,
                  red_brightness_multiplier=factors[(g, sm)],
                  calibrated_red_max=entries[(g, sm)][1]*factors[(g, sm)])
             for g, sm in entries]
    pd.DataFrame(table).to_csv(OUT / '00_global_red_brightness_factors.csv', index=False)
    print(f'GLOBAL RED REFERENCE: {reference:.3f} (background-corrected C3 counts)')
    return reference, factors


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print(f'ONSET FILTER: >= {MIN_ONSET_PIXELS_PER_COLUMN} red-only Y pixels; ' +
          f'>= {MIN_CONSECUTIVE_Z_SLICES} consecutive Z slices')
    global_reference, brightness_factors = measure_global_red_maxima()
    profiles, per_row, per_column, qc, physical_rows = [], [], [], [], []
    heatmaps = {}
    for group, base in GROUPS.items():
        for sample in SAMPLES:
            folder = base / sample
            if not folder.is_dir():
                raise FileNotFoundError(f'Missing folder: {folder}')
            rp, gp = locate_channel(folder, 'C3'), locate_channel(folder, 'C2')
            z_step_um = parse_z_step_um(rp, gp)
            red_raw, green_raw = read_zyx(rp), read_zyx(gp)
            if red_raw.shape != green_raw.shape:
                raise ValueError(f'{folder}: C2/C3 shapes differ: {green_raw.shape} vs {red_raw.shape}')
            red, green = subtract_background(red_raw), subtract_background(green_raw)
            # Keep the original red/green threshold and red-only classification.
            # Scale only the C3 intensity used for heatmaps and sums, after classification.
            mask, gain, threshold = classify(red, green)
            brightness_factor = brightness_factors[(group, sample)]
            ys, xs = center50_slices(red.shape[1], red.shape[2])
            roi_mask = mask[:, ys, xs]
            roi_red = red[:, ys, xs] * brightness_factor
            # Y-projection into XZ. Raw heatmap is mean masked red intensity over Y.
            signal_zx = np.sum(np.where(roi_mask, roi_red, 0), axis=1, dtype=np.float64)
            count_zx = np.count_nonzero(roi_mask, axis=1)
            raw_heatmap = signal_zx / roi_mask.shape[1]
            sums, counts, contributing_x, onsets = align_each_x_column(signal_zx, count_zx, roi_mask.shape[1])
            if not sums.size:
                warnings.warn(f'{group}/{sample}: no red-only X columns, excluded from group summary')
                continue
            # Aligned XZ heatmap. Each X column begins at its own first red-only row.
            aligned_hm = np.full((len(sums), len(onsets)), np.nan, dtype=np.float32)
            for x, start in enumerate(onsets):
                if start >= 0:
                    aligned_hm[:len(raw_heatmap)-start, x] = raw_heatmap[start:, x]
            heatmaps[(group, sample)] = (raw_heatmap, aligned_hm)
            physical_sum = interpolate_physical_profile(sums, z_step_um)
            profiles.append(dict(set=group, sample=sample, sum=sums,
                                 physical_sum=physical_sum, step_um=z_step_um))
            for z, (val, count, ncol) in enumerate(zip(sums, counts, contributing_x)):
                per_row.append(dict(set=group, sample=sample, aligned_z_pixel=z,
                                    aligned_depth_um=z*z_step_um, step_um=z_step_um,
                                    intensity_sum=float(val), positive_voxels=int(count),
                                    available_x_columns=int(ncol)))
            for depth_i, val in enumerate(physical_sum):
                physical_rows.append(dict(set=group, sample=sample,
                                          aligned_depth_um=depth_i*COMMON_DEPTH_STEP_UM,
                                          interpolated_intensity_sum=float(val),
                                          step_um=z_step_um))
            for x, start in enumerate(onsets):
                per_column.append(dict(set=group, sample=sample, roi_x_pixel=x,
                                       onset_original_z_pixel=int(start) if start >= 0 else np.nan,
                                       onset_positive_y_pixels=int(count_zx[start, x]) if start >= 0 else 0,
                                       onset_min_y_pixels=max(MIN_ONSET_PIXELS_PER_COLUMN, int(np.ceil(MIN_ONSET_FRACTION_OF_Y * roi_mask.shape[1]))),
                                       onset_min_consecutive_z=MIN_CONSECUTIVE_Z_SLICES,
                                       remaining_z_slices=int(len(raw_heatmap)-start) if start >= 0 else 0))
            qc.append(dict(set=group, sample=sample, C3_file=rp.name, C2_file=gp.name,
                           z_slices=roi_mask.shape[0], z_step_um=z_step_um,
                           original_max_depth_um=(roi_mask.shape[0]-1)*z_step_um,
                           aligned_max_depth_um=(len(sums)-1)*z_step_um, roi_x_pixels=roi_mask.shape[2],
                           roi_y_pixels=roi_mask.shape[1],
                           x_columns_with_red=int(np.sum(onsets >= 0)),
                           x_columns_without_red=int(np.sum(onsets < 0)),
                           max_aligned_z_rows=len(sums), gain=gain,
                           shared_threshold=threshold,
                           original_red_max=global_reference / brightness_factor,
                           global_red_reference_max=global_reference,
                           red_brightness_multiplier=brightness_factor,
                           total_redonly_intensity=float(sums.sum()),
                           total_redonly_positive_voxels=int(counts.sum())))
            print(f'{group}/{sample}: Z={len(raw_heatmap)}, '
                  f'positive X columns={np.sum(onsets>=0)}/{len(onsets)}, '
                  f'aligned length={len(sums)}, total intensity={sums.sum():.1f}')
            del red_raw, green_raw, red, green, mask, roi_mask, roi_red

    pd.DataFrame(per_row).to_csv(OUT / '01_per_sample_aligned_Z_intensity.csv', index=False)
    pd.DataFrame(physical_rows).to_csv(OUT / '01b_per_sample_aligned_physical_depth_intensity.csv', index=False)
    pd.DataFrame(per_column).to_csv(OUT / '02_per_X_column_onset_positions.csv', index=False)
    pd.DataFrame(qc).to_csv(OUT / '03_sample_QC.csv', index=False)
    if not heatmaps:
        raise ValueError('No samples with red-only signal')
    vmax = max(float(np.nanpercentile(raw, 99.5)) for raw, _ in heatmaps.values())
    vmax = max(vmax, 1e-6)
    cmap = plt.get_cmap('Reds').copy()
    cmap.set_bad('white')
    for (group, sample), (raw, aligned) in heatmaps.items():
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=False)
        for ax, data, title in zip(axes, [raw, aligned],
                                   ['Original XZ (Y projection)', 'Each X column aligned to red onset']):
            im = ax.imshow(data, cmap=cmap, vmin=0, vmax=vmax, origin='upper',
                           aspect='auto', interpolation='nearest')
            ax.set(xlabel='X pixel within central 50% ROI',
                   ylabel='Z pixel' if title.startswith('Original') else 'Z offset from column onset (pixel)',
                   title=title)
        fig.colorbar(im, ax=axes, label='Mean globally max-matched red-only C3 intensity over central Y (a.u.)',
                     fraction=.03, pad=.02)
        fig.suptitle(f'{group} / {sample}', fontsize=13)
        # Colorbar on both axes; avoid tight_layout warning with manual spacing.
        fig.subplots_adjust(left=.07, right=.87, bottom=.16, top=.83, wspace=.3)
        fig.savefig(OUT / f'01_XZ_original_and_aligned_{group}_{sample}.png', dpi=200)
        fig.savefig(OUT / f'01_XZ_original_and_aligned_{group}_{sample}.pdf')
        plt.close(fig)
    summaries = {group: group_summary(profiles, group) for group in GROUPS}
    pd.concat(summaries.values(), ignore_index=True).to_csv(OUT / '04_group_mean_SD.csv', index=False)
    for group, df in summaries.items():
        plot_group(df, group, profiles)
    plot_compare(summaries, profiles)
    print(f'\nCompleted. Output folder: {OUT}')
    print('NOTE: The horizontal graph axis is physical depth (um) after per-X-column alignment.')
    print('NOTE: C3 brightness is max-matched across all 10 samples AFTER classification.')
    print('NOTE: See 00_global_red_brightness_factors.csv for sample multipliers.')
    print('NOTE: This is relative normalization, not absolute fluorescence calibration.')
    print('NOTE: step1.0 / step2.0 are converted to micrometres, then interpolated to a 1-um grid.')
    print('NOTE: No Z slices are discarded; no values are extrapolated beyond measured depth.')
    print('NOTE: The Y axis is per-acquired-plane intensity sum, not depth-integrated signal.')
    print('NOTE: Shaded bands are mean +/- sample SD (ddof=1), undefined at n=1.')


if __name__ == '__main__':
    main()
