#!/usr/bin/env python3
"""Color the ORIGINAL paired orientation vectors by Green–Red axial angle difference.

Reads the existing Fiber_orientation_pairs.csv, so sampling positions and
angles are exactly those used for Green_vectors.png and Red_vectors.png.
"""
from pathlib import Path
import argparse
import csv
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

# Classify raw axial differences: [0,1), [1,10], (10,20], ...
COLORS = ['#143b8b','#2675c4','#36b5cb','#54bf83','#b7d86b',
          '#f0dc64','#f5ac4c','#ed7942','#d94b47','#982f63']
LABELS = ['<1°', '1–10°', '>10–20°', '>20–30°', '>30–40°',
          '>40–50°', '>50–60°', '>60–70°', '>70–80°', '>80–90°']

def find_image(folder, stem):
    for p in folder.iterdir():
        if p.is_file() and p.stem.casefold() == stem.casefold() and p.suffix.casefold() in {'.png','.tif','.tiff','.jpg','.jpeg','.webp'}:
            return p
    return None

def read_pairs(csv_path):
    with csv_path.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError('CSV contains no paired sites')
    def values(col):
        return np.array([float(r[col]) for r in rows])
    xs, ys = values('x_px'), values('y_px')
    g, r = values('Green_axis_deg'), values('Red_axis_deg')
    # Correct for axial data: 0° and 180° are equivalent.
    diff = np.abs((g-r+90) % 180 - 90)
    if not all(np.all(np.isfinite(v)) for v in (xs, ys, g, r, diff)):
        raise ValueError("Non-finite CSV values")
    return xs, ys, g, r, diff

def category(diff):
    # Restore CSV precision to avoid floating-point boundary artifacts.
    d = np.round(diff, 6)
    return np.where(d < 1, 0, np.clip(np.ceil(d / 10).astype(int), 1, 9))

def plot_map(image_path, xs, ys, angles, diff, output, length, line_width):
    image = np.asarray(Image.open(image_path).convert('L'))
    h,w = image.shape
    a = np.deg2rad(angles)
    dx,dy = length/2*np.cos(a), length/2*np.sin(a)
    segments = np.stack([np.column_stack([xs-dx,ys-dy]),
                         np.column_stack([xs+dx,ys+dy])],axis=1)
    classes = category(diff)
    fig, ax = plt.subplots(figsize=(9*w/max(h,w),9*h/max(h,w)),dpi=250)
    fig.subplots_adjust(left=0,right=1,top=1,bottom=0)
    ax.imshow(image,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
    ax.add_collection(LineCollection(segments,colors=[COLORS[k] for k in classes],
                                     linewidths=line_width,alpha=1))
    ax.set_xlim(0,w); ax.set_ylim(h,0); ax.set_aspect('equal'); ax.axis('off')
    fig.savefig(output.with_suffix('.png'),dpi=300,pad_inches=0)
    fig.savefig(output.with_suffix('.pdf'),pad_inches=0)
    plt.close(fig)

def plot_original_orientation(image_path, xs, ys, angles, output, length, line_width):
    image = np.asarray(Image.open(image_path).convert('L'))
    h,w = image.shape
    a = np.deg2rad(angles)
    dx,dy = length/2*np.cos(a), length/2*np.sin(a)
    segments = np.stack([np.column_stack([xs-dx,ys-dy]),
                         np.column_stack([xs+dx,ys+dy])],axis=1)
    fig, ax = plt.subplots(figsize=(9*w/max(h,w),9*h/max(h,w)),dpi=250)
    fig.subplots_adjust(left=0,right=1,top=1,bottom=0)
    ax.imshow(image,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
    ax.add_collection(LineCollection(segments,colors="#00E5E9",
                                     linewidths=line_width,alpha=1))
    ax.set_xlim(0,w); ax.set_ylim(h,0); ax.set_aspect('equal'); ax.axis('off')
    fig.savefig(output.with_suffix('.png'),dpi=300,pad_inches=0)
    fig.savefig(output.with_suffix('.pdf'),pad_inches=0)
    plt.close(fig)

def plot_legend(output):
    fig,ax=plt.subplots(figsize=(2.5,5),dpi=200)
    handles=[Line2D([0],[0],color=c,lw=4,label=l) for c,l in zip(COLORS,LABELS)]
    ax.legend(handles=handles,ncol=1,loc='center',frameon=False,fontsize=10, title='Orientation difference',
              columnspacing=1.1,handlelength=1.5)
    ax.axis('off'); fig.tight_layout()
    fig.savefig(output.with_suffix('.png'),dpi=300,bbox_inches='tight')
    fig.savefig(output.with_suffix('.pdf'),bbox_inches='tight')
    plt.close(fig)

GRAPH_SIZE = (4.5, 7)

def plot_group(out, records):
    x = np.arange(0, 91, 10)
    arr = np.array([counts * 100 / n for name, n, counts in records])
    mean, sd = arr.mean(axis=0), arr.std(axis=0, ddof=1)
    fig, ax = plt.subplots(figsize=GRAPH_SIZE, dpi=300)
    for (name, n, counts), freq in zip(records, arr):
        ax.plot(x, freq, lw=1, alpha=.65, label=f"{name} (n={n})")
    ax.fill_between(x, mean-sd, mean+sd, color="#466ba2", alpha=.2, label="Mean ± SD")
    ax.plot(x, mean, color=COLORS[0], lw=2.5, label="Mean (5 samples)")
    ax.set(xlim=(0,90), ylim=(0,None), xlabel="Fiber orientation difference (°)", ylabel="Relative frequency (%)")
    ax.set_xticks(x, labels=["<1", "10", "20", "30", "40", "50", "60", "70", "80", "90"])
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"All_samples_relative_frequency.{ext}", dpi=300)
    plt.close(fig)
    with (out / "All_samples_relative_frequency.csv").open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f)
        wr.writerow(["Category", "Plot_position_deg", *[r[0]+"_percent" for r in records], "Mean_percent", "SD_percent"])
        for j in range(10):
            wr.writerow([LABELS[j], x[j], *arr[:,j], mean[j], sd[j]])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.home()/'Desktop'/'orientation')
    p.add_argument('--length',type=float,default=12,help='vector length in image pixels (default 12)')
    p.add_argument('--width',type=float,default=1.8,help='vector line width (default 1.8)')
    args=p.parse_args()
    if args.length<=0 or args.width<=0: p.error('length and width must be positive')
    root=args.root.expanduser()
    out=root/'orientation_results'/'colored_vectors_under1'
    out.mkdir(parents=True,exist_ok=True)
    plot_legend(out/'angle_difference_legend')
    processed=0
    records=[]
    with (out/'angle_difference_counts.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f)
        writer.writerow(['sample','valid_paired_sites']+LABELS)
        for i in range(1,6):
            folder=root/f'sample_{i}'
            csv_path=folder/'Fiber_orientation_pairs.csv'
            if not csv_path.is_file():
                print(f'[SKIP] {folder}: Fiber_orientation_pairs.csv missing')
                continue
            try:
                xs,ys,g,r,diff=read_pairs(csv_path)
                classes=category(diff)
                counts = np.bincount(classes, minlength=10)
                records.append((folder.name, len(diff), counts))
                writer.writerow([folder.name,len(diff)]+counts.tolist())
                made=[]
                for stem,angles in [('Green',g),('Red',r)]:
                    path=find_image(folder,stem)
                    if path is None:
                        print(f'[WARN] {folder.name}: {stem} image missing')
                        continue
                    target=out/f'{folder.name}_{stem.lower()}_colored_vectors'
                    plot_map(path,xs,ys,angles,diff,target,args.length,args.width)
                    original_target=out/f'{folder.name}_{stem.lower()}_original_vectors'
                    plot_original_orientation(path,xs,ys,angles,original_target,args.length,args.width)
                    made.append(stem)
                if made:
                    processed+=1
                    print(f'[OK] {folder.name}: {len(diff)} paired sites; maps: {", ".join(made)}')
            except (ValueError,KeyError,OSError) as e:
                print(f'[ERROR] {folder.name}: {e}')
    if len(records)==5:
        plot_group(out, records)
        print("Saved group graph and CSV")
    else:
        print("Group graph not updated: five valid CSV files required.")
    print(f'Finished: {processed} sample(s). Results: {out}')
    if processed==0:
        print('Check sample_1..sample_5 folders and their Fiber_orientation_pairs.csv files.')

if __name__=='__main__':
    main()
