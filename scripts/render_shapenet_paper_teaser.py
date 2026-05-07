#!/usr/bin/env python3
"""Render high-IoU ShapeNet segmentation examples for paper figures.

This script selects high-IoU cases from the ShapeNet success manifest,
loads the corresponding *_segmented.glb meshes, and renders them in a clean
mesh-show style using matplotlib 3D.

Outputs:
  - individual PNGs for each selected sample
  - a combined montage PNG for quick paper layout
  - a metadata CSV listing the chosen examples
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


@dataclass(frozen=True)
class Sample:
    category: str
    model_id: str
    query_term: str
    iou: float
    glb_path: Path


DEFAULT_MANIFEST = Path("outputs/shapenet/baseline_success_manifest.csv")
DEFAULT_OUTPUT_DIR = Path("assets/paper_teaser/shapenet_meshshow_style")


DEFAULT_SAMPLES: list[tuple[str, str, str]] = [
    ("Knife", "118141f7d22bc46eaeb7b7328341827a", "blade"),
    ("Mug", "187859d3c3a2fd23f54e1b6f41fdd78a", "handle"),
    ("Earphone", "51245ad5a0571188992fd3dac901d508", "headband"),
    ("Bag", "3077a9b76724b6d35de21284bb515a83", "handle"),
    ("Cap", "4bd0b6df02772d8f59c9250a427b57f", "brim"),
    ("Airplane", "10aa040f470500c6a66ef8df4909ded9", "wing"),
    ("Chair", "1016f4debe988507589aae130c1f06fb", "back"),
    ("Table", "105b9a03ddfaf5c5e7828dbf1991f6a4", "leg"),
]


def load_manifest(manifest_path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with manifest_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def select_samples(rows: list[dict[str, str]], spec: list[tuple[str, str, str]]) -> list[Sample]:
    lookup = {(r["category"], r["model_id"], r["query_term"]): r for r in rows}
    samples: list[Sample] = []
    for category, model_id, query_term in spec:
        row = lookup.get((category, model_id, query_term))
        if row is None:
            continue
        glb_path = Path(row["result_dir"]) / f"{model_id}_segmented.glb"
        samples.append(
            Sample(
                category=category,
                model_id=model_id,
                query_term=query_term,
                iou=float(row["iou"]),
                glb_path=glb_path,
            )
        )
    return samples


def row_to_sample(row: dict[str, str]) -> Sample:
    model_id = row["model_id"]
    return Sample(
        category=row["category"],
        model_id=model_id,
        query_term=row["query_term"],
        iou=float(row["iou"]),
        glb_path=Path(row["result_dir"]) / f"{model_id}_segmented.glb",
    )


def select_diverse_high_iou_samples(
    rows: list[dict[str, str]],
    *,
    max_samples: int,
    min_iou: float,
    max_per_category: int,
) -> list[Sample]:
    """Pick more paper-friendly examples while avoiding one category dominating.

    The selection is deterministic: first take the best available sample for
    each category, then fill remaining slots by global IoU, capped per category.
    This keeps the montage visually diverse while retaining high-quality cases.
    """
    candidates: list[dict[str, str]] = []
    for row in rows:
        try:
            iou = float(row["iou"])
        except (TypeError, ValueError):
            continue
        glb_path = Path(row["result_dir"]) / f"{row['model_id']}_segmented.glb"
        if iou >= min_iou and glb_path.exists():
            candidates.append(row)

    candidates.sort(key=lambda r: float(r["iou"]), reverse=True)
    selected: list[dict[str, str]] = []
    selected_keys: set[tuple[str, str, str]] = set()
    category_counts: dict[str, int] = {}

    def add(row: dict[str, str]) -> bool:
        key = (row["category"], row["model_id"], row["query_term"])
        if key in selected_keys:
            return False
        if category_counts.get(row["category"], 0) >= max_per_category:
            return False
        selected.append(row)
        selected_keys.add(key)
        category_counts[row["category"]] = category_counts.get(row["category"], 0) + 1
        return True

    # One strongest example per category first.
    seen_categories: set[str] = set()
    for row in candidates:
        if len(selected) >= max_samples:
            break
        if row["category"] in seen_categories:
            continue
        if add(row):
            seen_categories.add(row["category"])

    # Then fill by quality under the category cap.
    for row in candidates:
        if len(selected) >= max_samples:
            break
        add(row)

    return [row_to_sample(row) for row in selected]


def load_mesh(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load(path, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"expected Trimesh, got {type(mesh)} for {path}")
    if not hasattr(mesh.visual, "face_colors") or mesh.visual.face_colors is None:
        mesh.visual.face_colors = np.ones((len(mesh.faces), 4), dtype=np.uint8) * 220
    return mesh


def normalize_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    mesh = mesh.copy()
    bounds = mesh.bounds
    center = (bounds[0] + bounds[1]) / 2.0
    scale = np.max(bounds[1] - bounds[0])
    if scale <= 0:
        scale = 1.0
    mesh.vertices = (mesh.vertices - center) / scale
    return mesh


def face_shade(mesh: trimesh.Trimesh, light_dir=(0.3, 0.4, 1.0), ambient=0.52, diffuse=0.48) -> np.ndarray:
    normals = mesh.face_normals.astype(np.float64)
    light = np.asarray(light_dir, dtype=np.float64)
    light /= np.linalg.norm(light) + 1e-12
    intensity = np.clip(normals @ light, 0.0, 1.0)
    shade = ambient + diffuse * intensity

    base = mesh.visual.face_colors[:, :3].astype(np.float64)
    # small gamma lift for paper-friendly output
    rgb = np.clip((base / 255.0) * shade[:, None], 0.0, 1.0) ** 0.92
    return rgb


def render_mesh(mesh: trimesh.Trimesh, out_path: Path, *, elev=18, azim=35, dpi=320) -> None:
    mesh = normalize_mesh(mesh)
    verts = mesh.vertices
    faces = mesh.faces
    face_rgb = face_shade(mesh)

    fig = plt.figure(figsize=(4.8, 4.8), facecolor="white")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("white")

    tris = verts[faces]
    poly = Poly3DCollection(
        tris,
        facecolors=face_rgb,
        edgecolors=(0.12, 0.12, 0.12, 0.12),
        linewidths=0.05,
        antialiased=True,
    )
    poly.set_zsort("average")
    ax.add_collection3d(poly)

    mins = verts.min(axis=0)
    maxs = verts.max(axis=0)
    centers = (mins + maxs) / 2.0
    radius = np.max(maxs - mins) / 2.0
    ax.set_xlim(centers[0] - radius, centers[0] + radius)
    ax.set_ylim(centers[1] - radius, centers[1] + radius)
    ax.set_zlim(centers[2] - radius, centers[2] + radius)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.dist = 8.6  # type: ignore[attr-defined]
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(out_path, dpi=dpi, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def make_montage(image_paths: Iterable[Path], out_path: Path, title_rows: list[str] | None = None) -> None:
    image_paths = list(image_paths)
    cols = 6 if len(image_paths) > 12 else 4
    rows = math.ceil(len(image_paths) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.8, rows * 2.9), facecolor="white")
    axes = np.atleast_1d(axes).reshape(rows, cols)
    for idx, ax in enumerate(axes.flat):
        ax.axis("off")
        if idx >= len(image_paths):
            continue
        img = plt.imread(image_paths[idx])
        ax.imshow(img)
        if title_rows and idx < len(title_rows):
            ax.set_title(title_rows[idx], fontsize=10, pad=6)
    plt.tight_layout(pad=0.8)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--azim", type=float, default=35.0)
    parser.add_argument("--elev", type=float, default=18.0)
    parser.add_argument("--max-samples", type=int, default=24, help="Number of high-quality examples to render.")
    parser.add_argument("--min-iou", type=float, default=0.75, help="Minimum IoU for automatically selected examples.")
    parser.add_argument("--max-per-category", type=int, default=3, help="Diversity cap for automatic selection.")
    parser.add_argument(
        "--use-default-samples",
        action="store_true",
        help="Render the original hand-picked 8 examples instead of automatic high-IoU selection.",
    )
    args = parser.parse_args()

    rows = load_manifest(args.manifest)
    if args.use_default_samples:
        samples = select_samples(rows, DEFAULT_SAMPLES)
    else:
        samples = select_diverse_high_iou_samples(
            rows,
            max_samples=args.max_samples,
            min_iou=args.min_iou,
            max_per_category=args.max_per_category,
        )
    if not samples:
        raise SystemExit("No samples found from the selection criteria.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    individual_dir = args.output_dir / "individual"
    individual_dir.mkdir(parents=True, exist_ok=True)
    for stale_png in individual_dir.glob("*.png"):
        stale_png.unlink()

    metadata_path = args.output_dir / "selected_samples.csv"
    with metadata_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["category", "model_id", "query_term", "iou", "glb_path", "png_path"])

        out_images: list[Path] = []
        title_rows: list[str] = []
        for idx, sample in enumerate(samples):
            mesh = load_mesh(sample.glb_path)
            png_path = individual_dir / f"{idx:02d}_{sample.category}_{sample.query_term}_{sample.model_id}.png"
            render_mesh(mesh, png_path, elev=args.elev, azim=args.azim)
            out_images.append(png_path)
            title_rows.append(f"{sample.category} · {sample.query_term}\nIoU={sample.iou:.3f}")
            writer.writerow([sample.category, sample.model_id, sample.query_term, f"{sample.iou:.6f}", str(sample.glb_path), str(png_path)])

    montage_path = args.output_dir / "shapenet_meshshow_montage.png"
    make_montage(out_images, montage_path, title_rows=title_rows)
    print(f"Rendered {len(out_images)} samples")
    print(f"Individual images: {individual_dir}")
    print(f"Montage: {montage_path}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()