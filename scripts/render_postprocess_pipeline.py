#!/usr/bin/env python3
"""Render a polished post-processing pipeline figure for the paper.

The figure summarizes the ShapeNet cleanup path after 2D masks are lifted to
mesh faces: visible-coverage filtering, multi-view support gating, conservative
morphology, and seed-preserving smoothing.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle


OUT_PATH = Path("paper_image/fig5-postprocess-pipeline.png")
CANVAS_W = 2502
CANVAS_H = 1055
DPI = 125

BG = "#fbfaf6"
CARD = "#ffffff"
CARD_EDGE = "#ddd6c9"
TEXT = "#202020"
MUTED = "#666159"
SOFT = "#f4efe6"

PALETTE = {
    "sand": "#c7b19a",
    "slate": "#5f6773",
    "rose": "#b8766f",
    "sage": "#8fb49c",
    "plum": "#7b5a72",
    "cream": "#dddcc0",
    "mint": "#b8d8b7",
    "gold": "#d6c08b",
}


def hex_to_rgb01(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def blend(c1: str, c2: str, t: float) -> str:
    a = np.array(hex_to_rgb01(c1))
    b = np.array(hex_to_rgb01(c2))
    c = (1 - t) * a + t * b
    return "#" + "".join(f"{int(round(v * 255)):02x}" for v in c)


def add_shadow(ax, x: float, y: float, w: float, h: float, radius: float = 26.0) -> None:
    shadow = FancyBboxPatch(
        (x + 8, y - 8),
        w,
        h,
        boxstyle=f"round,pad=0.01,rounding_size={radius}",
        linewidth=0,
        facecolor="#000000",
        alpha=0.08,
        zorder=1,
    )
    ax.add_patch(shadow)


def add_card(ax, x: float, y: float, w: float, h: float, accent: str, stage: int, title: str, subtitle: str) -> None:
    add_shadow(ax, x, y, w, h)
    card = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.01,rounding_size=26",
        linewidth=1.2,
        edgecolor=CARD_EDGE,
        facecolor=CARD,
        zorder=2,
    )
    ax.add_patch(card)

    ax.add_patch(Rectangle((x, y + h - 16), w, 16, facecolor=accent, edgecolor="none", zorder=3))

    circ = Circle((x + 36, y + h - 48), 22, facecolor=accent, edgecolor="none", zorder=4)
    ax.add_patch(circ)
    ax.text(
        x + 36,
        y + h - 48,
        str(stage),
        ha="center",
        va="center",
        color="white",
        fontsize=16,
        fontweight="bold",
        zorder=5,
    )

    ax.text(x + 68, y + h - 35, title, ha="left", va="center", fontsize=18, fontweight="bold", color=TEXT, zorder=5)
    ax.text(x + 68, y + h - 64, subtitle, ha="left", va="center", fontsize=11.5, color=MUTED, zorder=5)


def draw_chip(ax, x: float, y: float, w: float, text: str, accent: str, h: float = 32.0, fontsize: float = 11.0) -> None:
    chip = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.01,rounding_size=16",
        facecolor=blend(accent, "#ffffff", 0.72),
        edgecolor=blend(accent, "#ffffff", 0.38),
        linewidth=1.0,
        zorder=4,
    )
    ax.add_patch(chip)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=TEXT,
        zorder=5,
    )


def draw_arrow(ax, x1: float, y1: float, x2: float, y2: float, color: str = "#7c7468") -> None:
    arrow = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=18,
        lw=2.3,
        color=color,
        shrinkA=0,
        shrinkB=0,
        zorder=3,
    )
    ax.add_patch(arrow)


def add_blob(ax, cx: float, cy: float, rx: float, ry: float, *, phase: float = 0.0, color: str = "#cfe5d5", edge: str = "#6e8f7e", alpha: float = 1.0, z: int = 3) -> None:
    theta = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    rough = 1.0 + 0.12 * np.sin(3 * theta + phase) + 0.06 * np.sin(5 * theta + 0.7 * phase)
    x = cx + rx * rough * np.cos(theta)
    y = cy + ry * (1.0 + 0.06 * np.sin(2 * theta + 0.4 * phase)) * np.sin(theta)
    verts = np.column_stack([x, y])
    poly = Polygon(verts, closed=True, facecolor=color, edgecolor=edge, linewidth=1.4, alpha=alpha, zorder=z)
    ax.add_patch(poly)


def add_node(ax, x: float, y: float, r: float = 7.0, color: str = "#6c7a89", z: int = 5, edge: str = "white") -> None:
    ax.add_patch(Circle((x, y), r, facecolor=color, edgecolor=edge, linewidth=1.0, zorder=z))


def pixel_filter_panel(ax, x: float, y: float, w: float, h: float, accent: str) -> None:
    # left: noisy support grid, right: normalized ratio
    gx, gy = x + 34, y + 90
    cell = 22
    rows, cols = 6, 6
    pattern = np.array([
        [0, 0, 1, 1, 0, 0],
        [0, 1, 1, 1, 1, 0],
        [1, 1, 1, 1, 1, 1],
        [0, 1, 1, 1, 1, 0],
        [0, 0, 1, 1, 0, 0],
        [0, 0, 0, 1, 0, 0],
    ])
    # frame
    ax.add_patch(FancyBboxPatch((gx - 18, gy - 18), 180, 180, boxstyle="round,pad=0.01,rounding_size=18", facecolor="#faf7f1", edgecolor="#e4dccf", linewidth=1.0, zorder=2.5))
    for r in range(rows):
        for c in range(cols):
            px = gx + c * cell
            py = gy + (rows - 1 - r) * cell
            on = pattern[r, c] == 1
            fill = accent if on else "#efe7da"
            edge = blend(accent, "#ffffff", 0.6) if on else "#e1d8ca"
            rect = Rectangle((px, py), cell - 3, cell - 3, facecolor=fill, edgecolor=edge, linewidth=0.8, zorder=3)
            ax.add_patch(rect)
            if on and (r + c) % 3 == 0:
                ax.add_patch(Circle((px + 8.5, py + 8.5), 3.1, facecolor="white", edgecolor="none", alpha=0.34, zorder=4))

    # ratio card on the right
    bx = x + 245
    by = y + 88
    ax.add_patch(FancyBboxPatch((bx, by), 150, 180, boxstyle="round,pad=0.01,rounding_size=18", facecolor=blend(accent, "#ffffff", 0.84), edgecolor=blend(accent, "#ffffff", 0.45), linewidth=1.0, zorder=2.5))
    ax.text(bx + 75, by + 144, "NVC", ha="center", va="center", fontsize=16, fontweight="bold", color=TEXT, zorder=4)
    ax.text(bx + 75, by + 114, "visible / total", ha="center", va="center", fontsize=10.5, color=MUTED, zorder=4)
    ax.text(bx + 75, by + 77, "8 / 10", ha="center", va="center", fontsize=24, fontweight="bold", color=accent, zorder=4)
    ax.text(bx + 75, by + 42, r"keep if $S_{v,f} > \tau_{\mathrm{nvc}}$", ha="center", va="center", fontsize=11.2, color=TEXT, zorder=4)
    ax.add_patch(Rectangle((bx + 25, by + 18), 100, 7, facecolor="#eadfce", edgecolor="none", zorder=3))
    ax.add_patch(Rectangle((bx + 25, by + 18), 72, 7, facecolor=accent, edgecolor="none", zorder=4))

    ax.text(x + 34, y + 28, "Visible-coverage filter", fontsize=12.5, fontweight="bold", color=TEXT, zorder=4)
    ax.text(x + 34, y + 8, "ratio-based support removes large-face bias", fontsize=9.8, color=MUTED, zorder=4)


def multiview_panel(ax, x: float, y: float, w: float, h: float, accent: str) -> None:
    # three views feeding into a shared support node
    centers = [(x + 86, y + 155), (x + 163, y + 200), (x + 240, y + 155)]
    for idx, (cx, cy) in enumerate(centers, start=1):
        ax.add_patch(Circle((cx, cy), 28, facecolor=blend(accent, "#ffffff", 0.72), edgecolor=blend(accent, "#ffffff", 0.38), linewidth=1.2, zorder=3))
        # tiny "mesh" sketch inside each view
        add_node(ax, cx - 9, cy + 5, 3.6, color=accent, z=4)
        add_node(ax, cx + 8, cy + 4, 3.6, color=accent, z=4)
        add_node(ax, cx - 1, cy - 10, 3.6, color=accent, z=4)
        ax.plot([cx - 9, cx + 8], [cy + 5, cy + 4], color=blend(accent, TEXT, 0.5), lw=1.0, zorder=4)
        ax.plot([cx - 9, cx - 1], [cy + 5, cy - 10], color=blend(accent, TEXT, 0.5), lw=1.0, zorder=4)
        ax.plot([cx + 8, cx - 1], [cy + 4, cy - 10], color=blend(accent, TEXT, 0.5), lw=1.0, zorder=4)
        ax.text(cx, cy - 40, f"v{idx}", ha="center", va="center", fontsize=10.5, color=MUTED)
        draw_arrow(ax, cx, cy - 26, x + 176, y + 85, color=blend(accent, "#666666", 0.45))

    ax.add_patch(FancyBboxPatch((x + 132, y + 54), 120, 84, boxstyle="round,pad=0.01,rounding_size=16", facecolor="#f8f6f0", edgecolor="#e3dbce", linewidth=1.0, zorder=2.5))
    ax.text(x + 192, y + 108, "support", ha="center", va="center", fontsize=11.5, fontweight="bold", color=TEXT, zorder=4)
    ax.text(x + 192, y + 84, r"$N_{\mathrm{support}}(f)$", ha="center", va="center", fontsize=15, color=accent, fontweight="bold", zorder=4)
    ax.text(x + 192, y + 63, r"keep if $\geq$ min views", ha="center", va="center", fontsize=10.2, color=MUTED, zorder=4)

    # central merge region
    ax.add_patch(FancyBboxPatch((x + 55, y + 18), 300, 24, boxstyle="round,pad=0.01,rounding_size=12", facecolor=blend(accent, "#ffffff", 0.88), edgecolor="none", zorder=2.4))
    ax.text(x + 205, y + 30, "multi-view support gating  →  community fusion", ha="center", va="center", fontsize=10.6, color=TEXT, zorder=4)

    ax.text(x + 34, y + 28, "Multi-view consistency", fontsize=12.5, fontweight="bold", color=TEXT, zorder=4)
    ax.text(x + 34, y + 8, "merge repeated evidence; drop single-view hallucinations", fontsize=9.8, color=MUTED, zorder=4)


def morphology_panel(ax, x: float, y: float, w: float, h: float, accent: str) -> None:
    ax.text(x + 34, y + 255, "Conservative morphology", fontsize=12.5, fontweight="bold", color=TEXT, zorder=4)
    ax.text(x + 34, y + 235, "local dilation fills holes; erosion is optional and disabled in ShapeNet", fontsize=9.8, color=MUTED, zorder=4)

    # before/after cards
    for off, label in [(0, "before"), (185, "after")]:
        bx = x + 42 + off
        by = y + 88
        ax.add_patch(FancyBboxPatch((bx, by), 136, 132, boxstyle="round,pad=0.01,rounding_size=18", facecolor="#fbf8f2", edgecolor="#e4dccf", linewidth=1.0, zorder=2.5))
        if label == "before":
            add_blob(ax, bx + 68, by + 68, 45, 32, phase=0.3, color=blend(accent, "#ffffff", 0.75), edge=blend(accent, TEXT, 0.55), z=3)
            ax.add_patch(Circle((bx + 68, by + 68), 11, facecolor="#fbf8f2", edgecolor="#e4dccf", linewidth=1.0, zorder=4))
            ax.text(bx + 68, by + 12, "hole", fontsize=9.4, color=PALETTE["rose"], ha="center", va="bottom")
        else:
            add_blob(ax, bx + 68, by + 68, 50, 36, phase=0.6, color=blend(accent, "#ffffff", 0.68), edge=blend(accent, TEXT, 0.4), z=3)
            for n in [(bx + 52, by + 62), (bx + 72, by + 78), (bx + 84, by + 58)]:
                add_node(ax, *n, 4.0, color=accent, z=4)
            ax.text(bx + 68, by + 12, "filled", fontsize=9.4, color=PALETTE["sage"], ha="center", va="bottom")
        ax.text(bx + 68, by + 112, label, fontsize=10.8, fontweight="bold", color=TEXT, ha="center", va="center")

    # operation arrow + labels
    draw_arrow(ax, x + 180, y + 154, x + 242, y + 154, color=blend(accent, "#666666", 0.45))
    ax.text(x + 211, y + 170, "dilation", fontsize=10.2, color=PALETTE["sage"], ha="center", va="center")
    ax.text(x + 211, y + 138, "optional erosion", fontsize=10.2, color=PALETTE["rose"], ha="center", va="center")

    ax.add_patch(FancyBboxPatch((x + 53, y + 36), 260, 30, boxstyle="round,pad=0.01,rounding_size=13", facecolor=blend(accent, "#ffffff", 0.86), edgecolor="none", zorder=2.4))
    ax.text(x + 183, y + 51, r"dilation = 1  |  erosion = 0  |  single-label neighbor", fontsize=10.4, color=TEXT, ha="center", va="center", zorder=4)


def smoothing_panel(ax, x: float, y: float, w: float, h: float, accent: str) -> None:
    ax.text(x + 34, y + 255, "Component pruning + smoothing", fontsize=12.5, fontweight="bold", color=TEXT, zorder=4)
    ax.text(x + 34, y + 235, "small face islands are removed; the remaining seed set is smoothed locally", fontsize=9.8, color=MUTED, zorder=4)

    # graph-like component before/after
    left = x + 48
    base_y = y + 110
    # before: noisy and tiny island
    add_blob(ax, left + 72, base_y + 56, 58, 40, phase=0.1, color=blend(accent, "#ffffff", 0.74), edge=blend(accent, TEXT, 0.5), z=3)
    for n in [(left + 34, base_y + 58), (left + 64, base_y + 88), (left + 92, base_y + 46), (left + 101, base_y + 78)]:
        add_node(ax, *n, 4.1, color=accent, z=4)
    # tiny component to remove
    ax.add_patch(Circle((left + 150, base_y + 94), 16, facecolor=blend(PALETTE["rose"], "#ffffff", 0.58), edgecolor=PALETTE["rose"], linewidth=1.2, zorder=4))
    ax.text(left + 150, base_y + 58, "tiny CC", fontsize=9.4, color=PALETTE["rose"], ha="center", va="center")
    ax.add_patch(Circle((left + 150, base_y + 94), 20, facecolor="none", edgecolor=PALETTE["rose"], linewidth=1.2, ls="--", zorder=4))
    ax.text(left + 150, base_y + 118, "remove", fontsize=9.2, color=PALETTE["rose"], ha="center", va="bottom")

    draw_arrow(ax, x + 220, y + 170, x + 265, y + 170, color=blend(accent, "#666666", 0.45))
    ax.text(x + 242, y + 186, "local smoothing", fontsize=10.1, color=PALETTE["plum"], ha="center", va="center")

    # after: smoother final set
    rx = x + 260
    add_blob(ax, rx + 64, base_y + 60, 62, 42, phase=0.8, color=blend(accent, "#ffffff", 0.68), edge=blend(accent, TEXT, 0.4), z=3)
    for n in [(rx + 28, base_y + 58), (rx + 56, base_y + 92), (rx + 83, base_y + 44), (rx + 103, base_y + 74), (rx + 87, base_y + 95)]:
        add_node(ax, *n, 4.2, color=accent, z=4)
    ax.text(rx + 64, base_y + 118, "final face set", fontsize=10.8, fontweight="bold", color=TEXT, ha="center", va="center")
    ax.text(rx + 64, base_y + 18, r"seed-preserving diffusion; $r \leq 1$", fontsize=10.0, color=MUTED, ha="center", va="center")

    # component score note
    ax.add_patch(FancyBboxPatch((x + 47, y + 34), 300, 32, boxstyle="round,pad=0.01,rounding_size=14", facecolor="#f8f5ef", edgecolor="#e3dbce", linewidth=1.0, zorder=2.4))
    ax.text(x + 197, y + 50, r"area + face-count score  →  prune weak components", fontsize=10.2, color=TEXT, ha="center", va="center", zorder=4)


def build_figure(out_path: Path = OUT_PATH) -> None:
    fig = plt.figure(figsize=(CANVAS_W / DPI, CANVAS_H / DPI), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, CANVAS_W)
    ax.set_ylim(0, CANVAS_H)
    ax.set_facecolor(BG)
    fig.patch.set_facecolor(BG)
    ax.axis("off")

    # subtle decorative background shapes to echo the method-figure style
    for cx, cy, r, color, alpha in [
        (165, 900, 180, PALETTE["sand"], 0.10),
        (2200, 915, 160, PALETTE["sage"], 0.10),
        (2040, 120, 210, PALETTE["rose"], 0.08),
        (310, 145, 160, PALETTE["plum"], 0.06),
    ]:
        ax.add_patch(Circle((cx, cy), r, facecolor=color, edgecolor="none", alpha=alpha, zorder=0))

    # title bar
    ax.text(68, 987, "ShapeNet post-processing pipeline", fontsize=27, fontweight="bold", color=TEXT, ha="left", va="center")
    ax.text(68, 952, "from lifted face candidates to a clean query-specific mesh segmentation", fontsize=13.2, color=MUTED, ha="left", va="center")
    ax.add_patch(Rectangle((68, 928), 490, 5.5, facecolor=PALETTE["sand"], edgecolor="none", zorder=2))

    # cards
    y = 236
    h = 590
    w = 446
    gap = 28
    total_w = 4 * w + 3 * gap
    x0 = (CANVAS_W - total_w) / 2
    xs = [x0 + i * (w + gap) for i in range(4)]
    accents = [PALETTE["sand"], PALETTE["slate"], PALETTE["sage"], PALETTE["plum"]]
    titles = [
        "Visible-coverage",
        "Multi-view support",
        "Morphology repair",
        "Component smoothing",
    ]
    subtitles = [
        "normalize pixel support per visible face",
        "merge repeated evidence across views",
        "use conservative dilation / optional erosion",
        "remove tiny islands and smooth seeds locally",
    ]

    for i, (x, a, t, s) in enumerate(zip(xs, accents, titles, subtitles), start=1):
        add_card(ax, x, y, w, h, a, i, t, s)

    pixel_filter_panel(ax, xs[0], y, w, h, accents[0])
    multiview_panel(ax, xs[1], y, w, h, accents[1])
    morphology_panel(ax, xs[2], y, w, h, accents[2])
    smoothing_panel(ax, xs[3], y, w, h, accents[3])

    # arrows between cards
    mid_y = y + h / 2 + 14
    for i in range(3):
        draw_arrow(ax, xs[i] + w - 6, mid_y, xs[i + 1] + 6, mid_y, color="#7b7368")

    # bottom configuration strip
    strip_y = 70
    strip_h = 102
    ax.add_patch(FancyBboxPatch((56, strip_y), CANVAS_W - 112, strip_h, boxstyle="round,pad=0.01,rounding_size=28", facecolor="#f7f2e8", edgecolor="#e3dacb", linewidth=1.0, zorder=1.5))
    ax.text(84, strip_y + 74, "ShapeNet defaults used in the paper", fontsize=14.5, fontweight="bold", color=TEXT, ha="left", va="center")
    ax.text(84, strip_y + 46, "configured in configs/mesh_shapenet_segmentation.yaml", fontsize=10.5, color=MUTED, ha="left", va="center")

    chip_specs = [
        (420, "merge_strategy = force_unify", PALETTE["sand"], 208),
        (646, "component_connectivity = geometric", PALETTE["slate"], 246),
        (910, "min_views_for_face = 1", PALETTE["slate"], 176),
        (1100, "effective views ≥ 15", PALETTE["sage"], 178),
        (1290, "dilation 1 / erosion 0", PALETTE["plum"], 186),
        (1494, "smoothing_iterations = 1", PALETTE["gold"], 200),
        (1712, "mask_cc_smallest_remove_percentage = 0.3", PALETTE["sand"], 304),
    ]
    for x, text, acc, ww in chip_specs:
        draw_chip(ax, x, strip_y + 27, ww, text, acc, h=38, fontsize=10.3)

    fig.savefig(out_path, dpi=DPI, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main() -> None:
    build_figure(OUT_PATH)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()