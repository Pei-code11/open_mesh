#!/usr/bin/env python3
"""
Split a triangle mesh into two parts using SAMesh face2label.json.

Default: label 0 -> background mesh, all non-zero labels merged -> foreground mesh.

Usage:
  python scripts/split_mesh_by_face2label.py \\
    --mesh outputs/mesh_segmentation_output/kunkun/kunkun_segmented.glb \\
    --face2label outputs/mesh_segmentation_output/kunkun/kunkun_face2label.json \\
    --out-dir outputs/mesh_segmentation_output/kunkun/segment
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh


def mesh_from_face_indices(
    mesh: trimesh.Trimesh, face_indices: np.ndarray
) -> trimesh.Trimesh:
    """Build a new Trimesh containing only the given faces (vertex subset, fast)."""
    if len(face_indices) == 0:
        raise ValueError("empty face_indices")
    faces = mesh.faces[face_indices].astype(np.int64, copy=False)
    flat = faces.reshape(-1)
    # stable unique order as first occurrence along flattened faces
    vid, inv = np.unique(flat, return_inverse=True)
    new_vertices = mesh.vertices[vid].astype(np.float64, copy=True)
    new_faces = inv.reshape(-1, 3).astype(np.int64, copy=False)
    return trimesh.Trimesh(vertices=new_vertices, faces=new_faces, process=False)


def load_labels(face2label_path: Path, n_faces: int) -> np.ndarray:
    labels = np.zeros(n_faces, dtype=np.int32)
    with face2label_path.open(encoding="utf-8") as f:
        raw = json.load(f)
    for k, v in raw.items():
        idx = int(k)
        if 0 <= idx < n_faces:
            labels[idx] = int(v)
    return labels


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mesh", type=Path, required=True, help="Path to mesh (same topology as face2label).")
    p.add_argument("--face2label", type=Path, required=True, help="Path to *_face2label.json")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory (created if missing).")
    p.add_argument(
        "--background-label",
        type=int,
        default=0,
        help="Label treated as background (default 0).",
    )
    p.add_argument(
        "--foreground-name",
        type=str,
        default="foreground",
        help="Stem for non-background part glb.",
    )
    p.add_argument(
        "--background-name",
        type=str,
        default="background",
        help="Stem for background part glb.",
    )
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    mesh = trimesh.load(str(args.mesh), force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise SystemExit(f"expected Trimesh, got {type(mesh)}")

    n_faces = len(mesh.faces)
    labels = load_labels(args.face2label, n_faces)
    missing = n_faces - np.sum(labels != 0) - np.sum(labels == 0)
    # all faces assigned 0 or non-0; "missing" counts faces never in json -> 0
    bg_label = int(args.background_label)
    faces_bg = np.where(labels == bg_label)[0]
    faces_fg = np.where(labels != bg_label)[0]

    print(f"mesh faces: {n_faces}")
    print(f"unique labels: {np.unique(labels)}")
    print(f"background (label=={bg_label}): {len(faces_bg)} faces")
    print(f"foreground (label!={bg_label}): {len(faces_fg)} faces")

    if len(faces_bg) == 0 or len(faces_fg) == 0:
        raise SystemExit("one part is empty; cannot write two meshes")

    m_bg = mesh_from_face_indices(mesh, faces_bg)
    m_fg = mesh_from_face_indices(mesh, faces_fg)

    out_bg = args.out_dir / f"{args.background_name}.glb"
    out_fg = args.out_dir / f"{args.foreground_name}.glb"
    m_bg.export(out_bg)
    m_fg.export(out_fg)
    print(f"wrote: {out_bg}")
    print(f"wrote: {out_fg}")


if __name__ == "__main__":
    main()
