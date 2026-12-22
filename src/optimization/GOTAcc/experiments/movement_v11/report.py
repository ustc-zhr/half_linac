"""Aggregate paired study CSVs and render the Markdown report and figures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import PercentFormatter

from .generate import BATCHES, DEFAULT_ROOT, DIMENSIONS, PROBLEMS
from .replay import MODES

LABELS = {"original": "原序", "distance": "距离优先", "direction": "方向优先"}
COLORS = ["#637083", "#0b7770", "#bc541c"]
METRICS = ["travel_saving_pct", "reversals_saving_pct", "opposite_saving_pct"]
PROBLEM_LABELS = ["ZDT1", "ZDT2", "DTLZ2", "Constrained"]
INK = "#152b44"


def save(fig, target):
    fig.savefig(target, dpi=155, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def improvements(runs, target):
    mean = runs.groupby(["mode", "dim", "batch"])[METRICS].mean()
    palette = LinearSegmentedColormap.from_list("saving", ["#c55d2c", "#f4f5ef", "#00665d"])
    norm = TwoSlopeNorm(0, min(-10, mean.min().min()), max(50, mean.max().max()))
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 6.8), layout="constrained")
    for row, mode in enumerate(MODES[1:]):
        for col, field in enumerate(METRICS):
            ax = axes[row, col]
            matrix = mean.loc[mode, field].unstack().loc[list(DIMENSIONS), list(BATCHES)]
            ax.imshow(matrix, cmap=palette, norm=norm, aspect="auto")
            for (i, j), v in np.ndenumerate(matrix.to_numpy()):
                ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=11,
                        color="white" if norm(v) > 0.81 or norm(v) < 0.16 else INK)
            ax.set_xticks(range(4), labels=BATCHES)
            ax.set_yticks(range(4), labels=DIMENSIONS)
            ax.tick_params(length=0)
            if row == 0:
                ax.set_title(["Travel", "Reversals", "Against preference"][col], pad=10)
            else:
                ax.set_xlabel("Batch size")
            if col == 0:
                ax.set_ylabel(f"{mode.capitalize()} priority\nAxes", labelpad=12)
    fig.suptitle("Average reduction from original order", fontsize=17, weight="bold")
    save(fig, target)


def convergence(batches, target):
    # All modes coincide for the memoryless functions, so draw one line per batch size.
    source = batches[batches["mode"] == "original"]
    means = source.groupby(["problem", "batch", "generation"]).hv.mean()
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.7), layout="constrained")
    for problem, title, ax in zip(PROBLEMS, PROBLEM_LABELS, axes.flat):
        for b, color in zip(BATCHES, ["#203955", "#078375", "#c05c21", "#755299"]):
            curve = means.loc[problem, b]
            ax.plot(curve.index, curve, color=color, lw=2, label=f"Batch {b}")
        ax.set_title(title, loc="left", weight="bold")
        ax.set_ylabel("Mean HV")
        ax.grid(axis="y", color="#dfe5eb")
        last = int(source.generation.max())
        ax.set_xticks(np.unique(np.linspace(0, last, min(6, last + 1)).round().astype(int)))
    axes[0, 0].legend(ncol=2, frameon=False, fontsize=9)
    for ax in axes[1]:
        ax.set_xlabel("Generation (0 = initial population)")
    fig.suptitle("All three policies yield the same hypervolume trajectory",
                 fontsize=15, weight="bold")
    save(fig, target)


def limits(batches, target, step):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3), layout="constrained")
    for mode, color in zip(MODES, COLORS):
        part = batches[batches["mode"] == mode]
        for ax, field, value, fn in (
            (axes[0], "dim", "step_success", "mean"),
            (axes[1], "batch", "plan_cpu_ms", "median"),
        ):
            series = part.groupby(field)[value].agg(fn)
            ax.plot(range(4), series, color=color, lw=2, marker="o", label=mode.capitalize())
            ax.set_xticks(range(4), labels=series.index)
            ax.grid(axis="y", color="#dfe5eb")
    axes[0].set_ylim(0, 1)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_title(f"Routes found at step limit {step:g}", loc="left")
    axes[0].set_xlabel("Axes")
    axes[1].set_title("Median planning CPU time (ms)", loc="left")
    axes[1].set_xlabel("Batch size")
    axes[1].legend(frameon=False, loc="upper left")
    save(fig, target)


def interval(frame, field):
    """Paired bootstrap over seeds. Preserve the complete factorial grid in each draw."""
    means = frame.groupby("seed")[field].mean().to_numpy()
    if len(means) < 2:
        return f"{means.mean():.2f}%"
    rng = np.random.default_rng(20261220)
    samples = rng.choice(means, (5000, len(means))).mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return f"{means.mean():.2f}%（{low:.2f} 至 {high:.2f}）"


def validate(runs, batches, axes, manifest):
    keys = ["problem", "dim", "batch", "seed", "mode"]
    generations = runs.generations.unique()
    seeds = runs.seed.nunique()
    expected = pd.MultiIndex.from_product(
        [PROBLEMS, DIMENSIONS, BATCHES, range(seeds), MODES], names=keys)
    actual = runs.set_index(keys).index
    if len(generations) != 1 or not actual.is_unique or not actual.sort_values().equals(expected.sort_values()):
        raise ValueError("Incomplete or duplicated parameter grid")
    g = int(generations[0])
    if (manifest["trajectories"] * len(MODES) != len(runs)
            or runs.evaluations.sum() != manifest["rows"]
            or not runs.evaluations.eq(runs.batch * (g + 1)).all()
            or len(batches) != len(runs) * (g + 1)
            or batches.duplicated(keys + ["generation"]).any()
            or not batches.generation.between(0, g).all()
            or not batches.set_index(keys).index.isin(actual).all()):
        raise ValueError("Run, generation or manifest mismatch")
    if not np.allclose(batches.hv, batches.optimizer_hv, rtol=1e-10, atol=1e-12):
        raise ValueError("Hypervolume differs from the optimizer")
    if axes.duplicated(keys + ["axis"]).any() or len(axes) != runs.dim.sum():
        raise ValueError("Missing or duplicated axes")
    for frame, columns in (
        (axes, {"travel": "sum", "reversals": "sum", "opposite": "sum", "max_step": "max"}),
        (batches, {"travel": "sum", "feasible": "sum", "changed": "sum", "step_success": "sum"}),
    ):
        totals = frame.groupby(keys).agg(columns).rename(columns={"max_step": "peak"}).loc[actual]
        if not np.allclose(totals, runs[totals.columns], atol=1e-10, rtol=1e-12):
            raise ValueError("Trajectory and detailed metrics disagree")
    return seeds, g


def summarize(root: Path, out: Path):
    runs = pd.read_csv(root / "runs.csv")
    batches = pd.read_csv(root / "batches.csv")
    axes = pd.read_csv(root / "axes.csv")
    manifest = json.loads((root / "manifest.json").read_text())
    seeds, g = validate(runs, batches, axes, manifest)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "font.size": 10})
    improvements(runs, out / "savings.png")
    convergence(batches, out / "hypervolume.png")
    limits(batches, out / "limits.png", manifest["step"])
    runs["step_success_pct"] = 100 * runs.step_success / (g + 1)
    runs["peak_increased_pct"] = (runs.peak_saving_pct < -1e-10) * 100
    fields = ["travel", "reversals", "opposite", "peak", *METRICS, "peak_saving_pct",
              "peak_increased_pct", "step_success_pct", "plan_cpu_ms", "plan_ms", "final_hv"]
    runs.groupby(["problem", "dim", "batch", "mode"])[fields].mean().to_csv(
        out / "summary.csv", float_format="%.8g")
    ids = ["problem", "dim", "batch", "seed"]
    peak_by_axis = axes.pivot(index=ids + ["axis"], columns="mode", values="max_step")
    steps = peak_by_axis.sub(peak_by_axis.original, axis=0)
    any_increase = (steps > 1e-12).groupby(level=ids).any().mean()
    axes.groupby(["dim", "axis", "mode"])[["travel", "max_step", "reversals", "opposite"]].mean().to_csv(
        out / "axis_summary.csv", float_format="%.8g")
    step = manifest["step"]
    n = manifest["trajectories"]
    n_batches = n * (g + 1)
    n_rows = manifest["rows"] // len(MODES)
    misses = int((runs[runs["mode"] == "original"].step_success < g + 1).sum())
    retries = int((runs[runs["mode"] == "original"].gp_restarts > 1).sum())
    warnings = "、".join(f"{key} {num} 条" for key, num in manifest["warnings"].items()) or "无"
    gains, diagnostics, by_problem = [], [], []
    for mode in MODES:
        group = runs[runs["mode"] == mode]
        per_batch = batches[batches["mode"] == mode]
        name = LABELS[mode]
        if mode != "original":
            gains.append(f"| {name} | " + " | ".join(interval(group, f) for f in METRICS) + " |")
        diagnostics.append(
            f"| {name} | {group.peak.mean():.4f} | {group.peak_increased_pct.mean():.2f}% "
            f"| {per_batch.step_success.mean():.2%} | {per_batch.rescued.sum():,} "
            f"| {per_batch.plan_cpu_ms.median():.3f} | {per_batch.plan_cpu_ms.quantile(0.95):.3f} |"
        )
        if mode != "original":
            for problem, title in zip(PROBLEMS, PROBLEM_LABELS):
                subset = group[group.problem == problem]
                by_problem.append(
                    f"| {title} | {name} | " + " | ".join(f"{subset[f].mean():.2f}%" for f in METRICS)
                    + f" | {(subset.travel_saving_pct < -1e-10).sum()} / {len(subset)} |"
                )
    max_err = abs(batches.hv - batches.optimizer_hv).max()
    effects = runs[runs["mode"] != "original"].groupby("mode")[METRICS].mean()
    best_travel = LABELS[effects.travel_saving_pct.idxmax()]
    best_direction = LABELS[effects.opposite_saving_pct.idxmax()]
    by_grid = runs[runs["mode"] == "distance"].groupby(["dim", "batch"]).travel_saving_pct.mean()
    high_dim, high_batch = by_grid.idxmax()
    low_dim, low_batch = by_grid.idxmin()
    worst_index = steps[list(MODES[1:])].stack().idxmax()
    problem, dim, batch, seed, axis, mode = worst_index
    worst = peak_by_axis.loc[worst_index[:-1]]
    example = (f"例如 {problem} 的 {dim} 维、批次 {batch}、种子 {seed}，"
               f"{axis} 的最大步长从原序 {worst.original:.4f} 增至{LABELS[mode]}的 {worst[mode]:.4f}。"
               if worst[mode] > worst.original + 1e-12 else "")
    text = f"""# 四极铁移动策略 V1.1 离线配对实验

共 {seeds} 个种子、{n:,} 条真实 ConsMGGPO 轨迹。每条轨迹包括初始种群和 {g} 代优化。三种访问顺序各回放 {n_batches:,} 批、{n_rows:,} 行，合计 {manifest['rows']:,} 次模拟评价。

## 同一候选序列下的变化

按平均降幅比较，减少总行程表现最好的是**{best_travel}**，减少逆偏好步数表现最好的是**{best_direction}**。换向统计的是同一根轴相邻非零移动之间的符号变化，逆偏好统计的是与指定方向相反的移动，两者应分开判断。

| 策略 | 总行程降幅 | 换向降幅 | 逆偏好步数降幅 |
|---|---:|---:|---:|
{chr(10).join(gains)}

每条轨迹先与自身原序配对计算降幅，再对各组合等权平均。正值表示减少，负值表示增加。括号内为按种子整组重采样 5,000 次得到的 95% 百分位区间，单位为百分比。种子只有一个时不显示区间。

![分维度与批次的平均降幅](savings.png)

距离优先的行程降幅在 {high_dim} 维、每批 {high_batch} 点时最高（{by_grid.max():.2f}%），在 {low_dim} 维、每批 {low_batch} 点时最低（{by_grid.min():.2f}%）。这里对同一规模下的四个任务和全部种子取平均。

| 任务 | 策略 | 行程降幅 | 换向降幅 | 逆偏好降幅 | 行程增加的轨迹 |
|---|---|---:|---:|---:|---:|
{chr(10).join(by_problem)}

## 最大步长、路径成功率与计算时间

| 策略 | 平均峰值 | 峰值增大占比 | 限步成功率 | 新增成功批次 | CPU 中位数 ms | CPU P95 ms |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(diagnostics)}

主实验从各轴 0.5 出发，各策略从自身上一批的终点继续，换向统计跨代连续。峰值为整条轨迹所有轴的最大单步绝对变化，峰值增大占比按轨迹计。V1 对同一起点的单批行程和各轴峰值有上限，跨代起点变化后整条轨迹的峰值仍可能上升。

按单轴分别比较，距离优先有 {any_increase.distance:.2%} 的轨迹至少一根轴的最大步长增加，方向优先为 {any_increase.direction:.2%}。{example}评估单个电源时应同时查看[逐轴均值](axis_summary.csv)和逐轨迹明细。

限步实验单独进行，所有轴统一限步 {step:g}。每批均从原序上一批的终点独立开始，首批从中心出发。原序有 {misses:,} 条轨迹至少一批超限。新增成功批次指原序超限而重排找到完整路径的批数。未找到路径不能证明无解。规划时间仅覆盖主实验的 plan 调用，排除了日志、采样、拟合和独立限步实验。并行负载会影响耗时。

![步长压力测试与规划耗时](limits.png)

## 数据对应与超体积

每批验证行号排列、实际访问顺序和起点，逐行复算目标、约束、状态与可行性，检查恢复原行号后与优化器历史完全一致。重复点不合并。累计可行点的二维超体积由独立矩形面积算法复算，与优化器记录的最大绝对差为 {max_err:.3g}。两种重排共改变了 {int(batches.changed.sum()):,} 批访问顺序。

![按任务和批次大小绘制的超体积均值](hypervolume.png)

每条轨迹只拟合一次优化过程，再回放三种顺序。这里验证固定候选点和无记忆函数下的结果一致性。不同批次大小对应不同评价预算，图中曲线仅供检查收敛过程，各任务的参考点也不同。模拟行程和换向不代表实际磁滞或束流改善。

## 复核记录

- 维度为 4、8、12、16，批次大小为 4、8、16、32，种子为 0 至 {seeds-1}。模拟坐标均在单位区间内，尺度为 1，死区为 0，各轴偏好增加。
- {retries} 条轨迹因拟合失败从同一种子重跑。生成阶段记录的警告包括 {warnings}。最终统计只接受完整参数矩阵。
- [分组均值 CSV](summary.csv) 包含各任务、维度、批次和策略的详细结果。完整逐轴、逐代记录及候选缓存位置见实验说明。
"""
    (out / "report.md").write_text(text, encoding="utf-8")
    print(out / "report.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    summarize(args.root, args.out or args.root / "report")
