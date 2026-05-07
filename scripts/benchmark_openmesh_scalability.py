#!/usr/bin/env python3
"""
OpenMesh 路径可扩展性基准（与 sam_mesh.load 中面邻接 + mesh_graph 构建一致）。

用法:
  python scripts/benchmark_openmesh_scalability.py --subdiv-max 8 --out-dir outputs/benchmark_openmesh

环境: 建议固定线程数以降低噪声, e.g. export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import igraph as ig
except ImportError:
    ig = None

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import trimesh
from trimesh.base import Trimesh

# NeurIPS / ICML 常见双栏版心宽度（英寸）；单栏约 textwidth/2
NEURIPS_TEXT_WIDTH_IN = 6.75  # 略小于官方 6.875，留出边距
NEURIPS_COL_WIDTH_IN = 3.25


def neurips_rc_params() -> dict:
    """
    接近 NeurIPS 印刷：衬线体、9pt 量级标签、细坐标轴、PDF 嵌入字体（便于 LaTeX）。
    若系统无 Times，matplotlib 会回退到 DejaVu Serif。
    """
    return {
        "font.family": "serif",
        "font.serif": [
            "Times New Roman",
            "Nimbus Roman",
            "Times",
            "DejaVu Serif",
        ],
        "mathtext.fontset": "cm",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.6,
        "grid.linewidth": 0.4,
        "grid.alpha": 0.45,
        "lines.linewidth": 1.25,
        "lines.markersize": 4.5,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }


# 色盲友好、打印对比度较好（Okabe–Ito 变体）
COL_ADJ = "#0072B2"
COL_GRAPH = "#E69F00"
COL_TOTAL = "#009E73"
COL_RSS = "#D55E00"
COL_EADJ = "#CC79A7"


def build_mesh_graph(mesh_edges: np.ndarray) -> defaultdict[int, set[int]]:
    """与 SamMesh.load 中逻辑一致。"""
    mesh_graph: defaultdict[int, set[int]] = defaultdict(set)
    for face1, face2 in mesh_edges:
        mesh_graph[int(face1)].add(int(face2))
        mesh_graph[int(face2)].add(int(face1))
    return mesh_graph


def rss_mb_linux() -> float:
    """当前进程 ru_maxrss (Linux 下为 KB)."""
    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return kb / 1024.0


def bench_once(tmesh: Trimesh) -> tuple[float, float, float, int]:
    """
    返回 (T_adj, T_graph, T_igraph 或 -1, E_adj)。
    igraph 不可用时 T_igraph=-1。
    """
    t0 = time.perf_counter()
    mesh_edges = trimesh.graph.face_adjacency(mesh=tmesh)
    t1 = time.perf_counter()

    mg = build_mesh_graph(mesh_edges)
    t2 = time.perf_counter()

    e_adj = len(mesh_edges)

    t_ig = -1.0
    if ig is not None:
        edges_list = [(int(a), int(b)) for a, b in mesh_edges]
        t_ig0 = time.perf_counter()
        ig.Graph(edges=edges_list, directed=False)
        t_ig = time.perf_counter() - t_ig0

    # 保留引用直到函数结束以便 RSS 有意义；调用方可 del 并 gc
    _ = mg
    return (t1 - t0, t2 - t1, t_ig, e_adj)


def summarize(series: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(series, dtype=np.float64)
    med = float(np.median(arr))
    q1, q3 = float(np.percentile(arr, 25)), float(np.percentile(arr, 75))
    return med, q1, q3


def loglog_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """返回斜率 alpha、截距 log10(c)、R^2；仅在 x,y>0 上拟合."""
    mask = (x > 0) & (y > 0)
    lx = np.log10(x[mask])
    ly = np.log10(y[mask])
    if len(lx) < 2:
        return float("nan"), float("nan"), float("nan")
    coef = np.polyfit(lx, ly, 1)
    alpha, log_c = float(coef[0]), float(coef[1])
    pred = alpha * lx + log_c
    ss_res = np.sum((ly - pred) ** 2)
    ss_tot = np.sum((ly - np.mean(ly)) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return alpha, log_c, r2


def run_benchmark(
    subdiv_min: int,
    subdiv_max: int,
    repeats: int,
    warmup: int,
    skip_igraph: bool,
) -> pd.DataFrame:
    global ig
    if skip_igraph:
        ig = None

    rows = []
    for k in range(subdiv_min, subdiv_max + 1):
        try:
            tmesh = trimesh.creation.icosphere(subdivisions=k)
        except Exception as e:
            rows.append(
                {
                    "subdivisions": k,
                    "status": f"icosphere_failed:{e}",
                    "V": np.nan,
                    "F": np.nan,
                }
            )
            break

        V, F = len(tmesh.vertices), len(tmesh.faces)
        t_adj_l: list[float] = []
        t_gr_l: list[float] = []
        t_ig_l: list[float] = []
        rss_after: list[float] = []

        for _ in range(warmup):
            bench_once(tmesh)
            gc.collect()

        e_adj = 0
        for r in range(repeats):
            gc.collect()
            rss_before = rss_mb_linux()
            ta, tg, tig, e_adj = bench_once(tmesh)
            rss_a = rss_mb_linux()
            gc.collect()

            t_adj_l.append(ta)
            t_gr_l.append(tg)
            if tig >= 0:
                t_ig_l.append(tig)
            rss_after.append(max(rss_before, rss_a))

        med_a, q1a, q3a = summarize(t_adj_l)
        med_g, q1g, q3g = summarize(t_gr_l)
        med_t = med_a + med_g
        # IQR for total: approximate by sqrt sum of variances not correct; store sum of medians + quadrature of IQR from components (rough)
        _, q1t, q3t = summarize([a + g for a, g in zip(t_adj_l, t_gr_l)])

        row = {
            "subdivisions": k,
            "status": "ok",
            "V": V,
            "F": F,
            "E_adj": e_adj,
            "T_adj_median_s": med_a,
            "T_adj_q1_s": q1a,
            "T_adj_q3_s": q3a,
            "T_graph_median_s": med_g,
            "T_graph_q1_s": q1g,
            "T_graph_q3_s": q3g,
            "T_adj_graph_median_s": med_t,
            "T_adj_graph_q1_s": q1t,
            "T_adj_graph_q3_s": q3t,
            "RSS_peak_mb_median": float(np.median(rss_after)),
        }
        if t_ig_l:
            mi, q1i, q3i = summarize(t_ig_l)
            row["T_igraph_median_s"] = mi
            row["T_igraph_q1_s"] = q1i
            row["T_igraph_q3_s"] = q3i
        rows.append(row)

        print(
            f"k={k} V={V} F={F} E_adj={e_adj} "
            f"T_adj+graph={med_t:.6f}s (median) RSS~{row['RSS_peak_mb_median']:.1f}MB"
        )

    return pd.DataFrame(rows)


def plot_results(df: pd.DataFrame, out_dir: Path, fit: dict) -> None:
    """NeurIPS 风格：双栏总宽 ~6.75in，单栏 ~3.25in，衬线字体与 PDF 嵌入。"""
    df_ok = df[df["status"] == "ok"].copy()
    if df_ok.empty:
        print("No successful rows to plot.", file=sys.stderr)
        return

    V = df_ok["V"].to_numpy()
    F = df_ok["F"].to_numpy()
    t_adj = df_ok["T_adj_median_s"].to_numpy()
    t_gr = df_ok["T_graph_median_s"].to_numpy()
    t_tot = df_ok["T_adj_graph_median_s"].to_numpy()
    rss = df_ok["RSS_peak_mb_median"].to_numpy()
    e_adj = df_ok["E_adj"].to_numpy()

    alpha = fit.get("alpha_F_total", float("nan"))
    r2 = fit.get("r2_F_total", float("nan"))

    with plt.rc_context(rc=neurips_rc_params()):
        # ---------- 双栏整页宽（推荐放进 LaTeX figure*） ----------
        fig, (ax1, ax2) = plt.subplots(
            1,
            2,
            figsize=(NEURIPS_TEXT_WIDTH_IN, 2.55),
            constrained_layout=True,
        )

        ax1.loglog(V, t_adj, "o-", color=COL_ADJ, label=r"$T_{\mathrm{adj}}$", lw=1.25, ms=4.5)
        ax1.loglog(V, t_gr, "s-", color=COL_GRAPH, label=r"$T_{\mathrm{graph}}$", lw=1.25, ms=4.5)
        ax1.loglog(V, t_tot, "^-", color=COL_TOTAL, label=r"$T_{\mathrm{adj}}\!+\!T_{\mathrm{graph}}$", lw=1.25, ms=4.5)
        ax1.set_xlabel(r"Number of vertices $V$")
        ax1.set_ylabel("Wall time (s)")
        ax1.grid(True, which="both", ls=":", alpha=0.45)
        leg1 = ax1.legend(loc="lower right", frameon=False, handlelength=2.2)
        ax1.text(
            0.03,
            0.97,
            "(a)",
            transform=ax1.transAxes,
            fontsize=10,
            fontweight="bold",
            ha="left",
            va="top",
        )
        ax1.text(
            0.03,
            0.88,
            rf"$\log_{{10}}T \approx \alpha \log_{{10}}F+\beta$: $\alpha={alpha:.3f}$, $R^2={r2:.3f}$",
            transform=ax1.transAxes,
            fontsize=7.5,
            va="top",
            ha="left",
        )

        ax2.loglog(V, rss, "D-", color=COL_RSS, label="Peak RSS", lw=1.25, ms=4.5)
        ax2.set_xlabel(r"Number of vertices $V$")
        ax2.set_ylabel(r"Peak RSS (MB)")
        ax2.grid(True, which="both", ls=":", alpha=0.45)
        ax2b = ax2.twinx()
        ax2b.loglog(V, e_adj, "x--", color=COL_EADJ, label=r"$E_{\mathrm{adj}}$", lw=1.0, ms=3.8, alpha=0.95)
        ax2b.set_ylabel(r"Adjacency pairs $E_{\mathrm{adj}}$")
        ax2.text(
            0.03,
            0.97,
            "(b)",
            transform=ax2.transAxes,
            fontsize=10,
            fontweight="bold",
            ha="left",
            va="top",
        )
        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2b.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="lower right", frameon=False, fontsize=7.5, handlelength=2.0)

        fig.savefig(out_dir / "fig5_scalability_combined.pdf")
        fig.savefig(out_dir / "fig5_scalability_combined.png", dpi=300)
        plt.close(fig)

        # ---------- 单栏宽，分别插入 columnwidth ----------
        p_time = out_dir / "fig5_scalability_time.pdf"
        p_mem = out_dir / "fig5_scalability_memory.pdf"

        fig1, ax = plt.subplots(figsize=(NEURIPS_COL_WIDTH_IN, 2.45), constrained_layout=True)
        ax.loglog(V, t_adj, "o-", color=COL_ADJ, label=r"$T_{\mathrm{adj}}$", lw=1.25, ms=4.5)
        ax.loglog(V, t_gr, "s-", color=COL_GRAPH, label=r"$T_{\mathrm{graph}}$", lw=1.25, ms=4.5)
        ax.loglog(V, t_tot, "^-", color=COL_TOTAL, label=r"$T_{\mathrm{adj}}\!+\!T_{\mathrm{graph}}$", lw=1.25, ms=4.5)
        ax.set_xlabel(r"Number of vertices $V$")
        ax.set_ylabel("Wall time (s)")
        ax.grid(True, which="both", ls=":", alpha=0.45)
        ax.legend(loc="lower right", frameon=False)
        ax.text(
            0.03,
            0.97,
            rf"$\alpha={alpha:.3f}$, $R^2={r2:.3f}$",
            transform=ax.transAxes,
            fontsize=7.5,
            va="top",
            ha="left",
        )
        fig1.savefig(p_time)
        plt.close(fig1)

        fig2, ax = plt.subplots(figsize=(NEURIPS_COL_WIDTH_IN, 2.45), constrained_layout=True)
        ax.loglog(V, rss, "D-", color=COL_RSS, label="Peak RSS", lw=1.25, ms=4.5)
        ax.set_xlabel(r"Number of vertices $V$")
        ax.set_ylabel(r"Peak RSS (MB)")
        ax.grid(True, which="both", ls=":", alpha=0.45)
        axb = ax.twinx()
        axb.loglog(V, e_adj, "x--", color=COL_EADJ, label=r"$E_{\mathrm{adj}}$", lw=1.0, ms=3.8)
        axb.set_ylabel(r"$E_{\mathrm{adj}}$")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = axb.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="lower right", frameon=False, fontsize=7.5)
        fig2.savefig(p_mem)
        plt.close(fig2)


def main() -> None:
    ap = argparse.ArgumentParser(description="OpenMesh scalability benchmark")
    ap.add_argument("--subdiv-min", type=int, default=0)
    ap.add_argument("--subdiv-max", type=int, default=8)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--skip-igraph", action="store_true", help="跳过 igraph 构图计时（默认同进程仍会 import igraph）")
    ap.add_argument("--out-dir", type=str, default="outputs/benchmark_openmesh")
    ap.add_argument(
        "--replot-only",
        action="store_true",
        help="从已有 scalability_results.csv 与 loglog_fit.json 重新作图，不重跑计时",
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.replot_only:
        csv_path = out_dir / "scalability_results.csv"
        fit_path = out_dir / "loglog_fit.json"
        if not csv_path.is_file():
            print(f"Missing {csv_path}", file=sys.stderr)
            sys.exit(1)
        df = pd.read_csv(csv_path)
        fit = json.loads(fit_path.read_text(encoding="utf-8")) if fit_path.is_file() else {}
        plot_results(df, out_dir, fit)
        print(f"Replotted to {out_dir}")
        return

    meta = {
        "subdiv_min": args.subdiv_min,
        "subdiv_max": args.subdiv_max,
        "repeats": args.repeats,
        "warmup": args.warmup,
        "numpy": np.__version__,
        "trimesh": trimesh.__version__,
        "igraph": getattr(ig, "__version__", None) if ig else None,
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    df = run_benchmark(
        args.subdiv_min,
        args.subdiv_max,
        args.repeats,
        args.warmup,
        args.skip_igraph,
    )
    csv_path = out_dir / "scalability_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"Wrote {csv_path}")

    df_ok = df[df["status"] == "ok"]
    fit: dict = {}
    if len(df_ok) >= 2:
        F = df_ok["F"].to_numpy()
        T = df_ok["T_adj_graph_median_s"].to_numpy()
        alpha, log_c, r2 = loglog_fit(F, T)
        fit["alpha_F_total"] = alpha
        fit["log10_c_F_total"] = log_c
        fit["r2_F_total"] = r2
        (out_dir / "loglog_fit.json").write_text(json.dumps(fit, indent=2), encoding="utf-8")
        print(f"log-log fit vs F: alpha={alpha:.4f} R2={r2:.4f}")

    plot_results(df, out_dir, fit)


if __name__ == "__main__":
    main()
