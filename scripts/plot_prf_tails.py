#!/usr/bin/env python3
"""Plot archived outputs of diagnose_prf_tails.py without recomputing optics."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, TEAL, ORANGE, VIOLET, BLUE = "#183652", "#008271", "#bf580e", "#804b9a", "#2362a5"
COLORS = {"A": "#697f94", "B": ORANGE, "B2": BLUE, "C0": VIOLET, "C": TEAL}


def canvas(title):
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.1), layout="constrained")
    fig.suptitle(title, fontsize=16, color=INK, fontweight="bold")
    for ax in axes.flat:
        ax.grid(axis="y", color="#e2e9ee")
        ax.set_axisbelow(True)
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.spines.bottom.set_color("#b4c6d3")
        ax.tick_params(length=0, pad=5, colors=INK)
    return fig, axes.flat


def diagnostics(root, title, name, frames, data):
    fig, (profile, wings, sides, rms) = canvas(title)
    k, guide, axis, obs = (data[name+"_"+v] for v in ("k", "guide", "axis", "signal"))
    profile.set(title="对称对数投影 · 各 K₁ 多帧平均", xlabel="相对位置 / 高斯 σ", ylabel="投影 / 峰值",
                xlim=(-6.5, 6.5), ylim=(-.03 if name == "x" else -.007, 1.3))
    profile.set_yscale("symlog", linthresh=.001)
    waist = int(np.argmin(guide))
    mid = waist if 0 < waist < len(k)-1 else len(k)//2
    for i, color in zip((0, mid, len(k)-1), (BLUE, TEAL, ORANGE)):
        profile.plot(axis/guide[i], obs[i]/np.max(obs[i]), color=color, lw=1.5, label=f"K₁ {k[i]:.3f}")
    u = np.linspace(-5., 5., 200)
    profile.plot(u, np.exp(-u*u/2), "--", color=INK, lw=1, label="高斯")
    profile.legend(ncol=2, loc="lower center")
    wings.set(title="3–6σ 外围信号 · 逐帧与中位数", xlabel="K₁ (m⁻²)", ylabel="外围 / 核心 (%)")
    sides.set(title="3–6σ 两侧信号 · 每点中位数", xlabel="K₁ (m⁻²)", ylabel="单侧 / 核心 (%)")
    f = [r for r in frames if r["channel"] == name]

    def col(key):
        return np.array([float(r[key]) for r in f])

    keys = col("k1")
    for ax, field, label, color in ((wings, "wing_3_6_pct", "两侧合计", TEAL),
                                    (sides, "minus_pct", "负侧", BLUE),
                                    (sides, "plus_pct", "正侧", ORANGE)):
        v = col(field)
        if ax is wings:
            ax.scatter(keys, v, color=color, alpha=.46, s=14)
        ax.plot(k, [np.median(v[keys == a]) for a in k], color=color, label=label, lw=1.8)
    sides.legend()
    rms.set(title="窗口收敛性 · 各帧以 ±3σ 为基准", xlabel="窗口半宽 / 高斯 σ", ylabel="RMS 相对增幅 (%)")
    ns = [3, 4, 5, 6]
    vals = np.array([100*(col(f"rms_{n}_mm")/col("rms_3_mm")-1) for n in ns])
    lo, mid, hi = np.percentile(vals, [5, 50, 95], axis=1)
    rms.fill_between(ns, lo, hi, color=TEAL, alpha=.14, label="第 5–95 百分位")
    rms.plot(ns, mid, "o-", color=TEAL, label="中位数")
    rms.set_xticks(ns)
    rms.legend()
    fig.savefig(root/f"tails_{name}.png", dpi=155)
    plt.close(fig)


def comparison(root, title, channels):
    fig, axes = canvas(title)
    for i, plane in enumerate(("y", "x")):
        val = channels[plane]["validation"]
        left, right = axes[2*i], axes[2*i+1]
        left.set(title=f"{plane.upper()} · 全投影绝对误差", xlabel="归一化轮廓逐点绝对差之和 (%)")
        right.set(title=f"{plane.upper()} · 3–6σ 外围占比的绝对误差", xlabel="与实测占比的偏差 (百分点)")
        for ax, metric in ((left, "l1_pct"), (right, "tail_error_pp")):
            for scheme, height, alpha, text in (("blocked", -.17, 1., "连续区间留出"),
                                                ("interleaved", .17, .45, "交错留出")):
                values = [val[scheme][key]["means"][metric] for key in COLORS]
                bars = ax.barh(np.arange(len(values))+height, values, .32, color=list(COLORS.values()),
                               alpha=alpha, label=text)
                ax.bar_label(bars, fmt="%.3g", padding=3, color=INK, fontsize=9)
            ax.set_yticks(np.arange(5), list(COLORS))
            ax.invert_yaxis()
            ax.set_xlim(0, ax.get_xlim()[1]*1.2)
            ax.grid(False)
            ax.legend(loc="lower right")
    fig.savefig(root/"tail_validation.png", dpi=155)
    plt.close(fig)


def plot(root):
    plt.rcParams.update({"font.family": ["DejaVu Sans", "Noto Sans CJK JP"], "axes.titlecolor": INK,
                         "axes.labelcolor": INK, "axes.titlepad": 10, "legend.frameon": False,
                         "legend.fontsize": 9, "font.size": 10})
    report = json.loads((root/"report.json").read_text())
    title = f"{report['quad']} → {report['screen']}"
    with (root/"frames.csv").open() as handle:
        frames = list(csv.DictReader(handle))
    with np.load(root/"profiles.npz") as data:
        for name, label in (("x", "X"), ("y", "Y"), ("y_side", "Y · 逐行侧带扣除")):
            diagnostics(root, f"{title}   |   {label} 方向束尾诊断", name, frames, data)
    comparison(root, f"{title}   |   跨 K₁ 预测误差 · 每个 K₁ 等权", report["channels"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    plot(cli.parse_args().directory)
