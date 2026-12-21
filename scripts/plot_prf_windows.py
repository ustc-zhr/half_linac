#!/usr/bin/env python3
"""Plot results of scan_prf_windows.py in the same analysis directory."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


INK, BLUE, TEAL, ORANGE, PLUM = "#16344d", "#2d64b1", "#008570", "#bc500b", "#794599"


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def chart(title):
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.2))
    fig.subplots_adjust(left=.09, bottom=.105, top=.86, right=.96, wspace=.23, hspace=.4)
    fig.text(.09, .93, title, fontsize=17, color=INK, fontweight="bold")
    for ax in axs.flat:
        ax.grid(axis="y", color="#dfe7ee")
        ax.set_axisbelow(True)
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.spines.bottom.set_color("#b9cad6")
        ax.tick_params(length=0, pad=5, colors=INK)
        ax.set_xticks([2, 4, 6, 8, 10, 12, 15])
        ax.set_xlim(2, 15)
        ax.set_xlabel("积分半宽 / 高斯 σ")
    return fig, axs.flat


def plot(root):
    plt.rcParams.update({"font.family": ["DejaVu Sans", "Noto Sans CJK JP"], "axes.titlecolor": INK,
                         "axes.labelcolor": INK, "axes.titlepad": 10, "legend.frameon": False,
                         "legend.fontsize": 9, "font.size": 10.5})
    summary = read(root/"summary.csv")
    regions = read(root/"regions.csv")
    incomplete = [float(r["half_sigma"]) for r in read(root/"fits.csv")
                  if r["plane"] == "y" and r["method"] == "standard" and r["status"] == "incomplete"]

    def col(key, method="standard", plane="x"):
        return np.array([float(r[key] or "nan") for r in summary if r["plane"] == plane and r["method"] == method])

    n = col("half_sigma")
    fig, (eps, twiss, bmag, cv) = chart("QT02 → PRF09    |    X 方向窗口扫描 · 四轮独立反演")
    eps.set(title="归一化发射度 · 阴影为轮间 ±1 个样本标准差", ylabel="εnx (mm·mrad)")
    e, sd = col("epsilon_n_mean"), col("epsilon_n_sd")
    eps.fill_between(n, e-sd, e+sd, color=BLUE, alpha=.22)
    eps.plot(n, e, color=BLUE, lw=2)
    twiss.set(title="QT02 入口 Twiss · 四轮均值", ylabel="βx (m)")
    second = twiss.twinx()
    second.spines[:].set_visible(False)
    second.tick_params(colors=ORANGE, length=0)
    second.set_ylabel("αx", color=ORANGE)
    twiss.plot(n, col("beta_m_mean"), color=BLUE, lw=2)
    twiss.tick_params(axis="y", colors=BLUE)
    twiss.yaxis.label.set_color(BLUE)
    second.plot(n, col("alpha_mean"), color=ORANGE, lw=2)
    bmag.set(title="Twiss 差异 · 同轮比较后取均值", ylabel="Bmag − 1 （对数刻度）")
    bmag.set_yscale("log")
    bmag.tick_params(which="minor", length=0)
    for key, text, color in (("bmag_previous_mean", "相邻 0.25σ", TEAL), ("bmag_4_mean", "相对 ±4σ", ORANGE)):
        delta = col(key)-1
        bmag.plot(n, np.where(delta > 0, delta, np.nan), color=color, lw=2, label=text)
    bmag.legend(loc="lower left")
    cv.set(title="发射度的轮间重复性", ylabel="样本标准差 / 均值 (%)")
    v = col("epsilon_cv_pct")
    i = np.argmin(v)
    cv.plot(n, v, color=TEAL, lw=2)
    cv.set_ylim(bottom=0.5)
    cv.scatter(n[i], v[i], color=ORANGE, zorder=3)
    cv.annotate(f"±{n[i]:g}σ   {v[i]:.3f}%", (n[i], v[i]), xytext=(n[i]-.5, v[i]+.4),
                arrowprops=dict(arrowstyle="-", color=ORANGE), color=ORANGE)
    fig.savefig(root/"windows.png", dpi=145)
    plt.close(fig)

    fig, (bg, growth, sensitivity, y) = chart("QT02 → PRF09    |    本底敏感度与 Y 方向解的稳定性")
    bg.set(title="X 发射度随本底和投影范围的变化", ylabel="εnx (mm·mrad)")
    for method, text, color in (("edge05", "边缘 5%", ORANGE), ("standard", "边缘 10%", INK),
                                ("edge15", "边缘 15%", BLUE), ("strip", "中心条带", PLUM), ("side", "条带减侧带", TEAL)):
        bg.plot(n, col("epsilon_n_mean", method), color=color, label=text, lw=1.8)
    bg.legend(loc="upper left")
    growth.set(title="X 束宽相对 ±4σ 的变化", ylabel="逐帧变化中位数 (%)")
    sensitivity.set(title="X 束宽对本底区宽度的敏感度", ylabel="5% 与 15% 本底所得束宽差异 (%)")
    for region, label, color in (("waist", "束腰附近", TEAL), ("endpoints", "扫描两端", ORANGE)):
        for ax, key in ((growth, "growth_vs_4_pct"), (sensitivity, "edge_change_pct")):
            ax.plot(n, [float(r[key]) for r in regions if r["region"] == region], color=color, lw=2, label=label)
            ax.legend(loc="upper left")
    y.set(title="Y 有物理解且拟合最小值在扫描内部的轮数", ylabel="轮数", yticks=range(5), ylim=(-.15, 4.15))
    for method, label, color in (("standard", "边缘 10%", BLUE), ("edge05", "边缘 5%", ORANGE)):
        counts = col("bracketed_scans", method, "y")
        if method == "standard":
            counts[np.isin(n, incomplete)] = np.nan
        y.step(n, counts, color=color, where="mid", lw=2, label=label)
    if incomplete:
        left = min(incomplete)-.125
        y.axvspan(left, 15, color="#eceff2", zorder=-1)
        y.text((left+15)/2, 2., "10% 不完整", ha="center", rotation=90, color=INK)
    y.legend(loc="upper left")
    fig.savefig(root/"sensitivity.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    plot(parser.parse_args().directory)
