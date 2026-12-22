# V1.1 四极铁移动策略配对实验

[完整报告](report/report.md) · [按任务及规模汇总](report/summary.csv) · [逐轴汇总](report/axis_summary.csv)

本实验只调用离线任务，使用真实 ConsMGGPO 和现有的 `MovementPolicy`、`MovementSession.evaluate_batch`。实验代码没有 EPICS 接口、历史机器数据或磁滞模型。所有距离与步长均为归一化量。

## 复现

在仓库根目录运行。需要 GOTAcc 项目依赖，报告另用 pandas。本次使用 Python 3.11.5、NumPy 2.2.5、SciPy 1.15.3、PyTorch 2.12.0+cu130、BoTorch 0.17.2、GPyTorch 1.15.2、Matplotlib 3.10.0 和 pandas 3.0.3。使用 CPU，每个进程限制为一个数值计算线程。

```bash
export PYTHONPATH=src
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg
python -m experiments.movement_v11.generate --workers 4
python -m experiments.movement_v11.replay --workers 4
python -m experiments.movement_v11.report
python -m pytest -q tests/test_movement_v11.py
```

默认输出到 `runs/movement_v11/`，报告位于其下的 `report/`。本目录的 `report/` 是完整实验的留档。可用 `report --out` 指定报告保存位置。工作进程数应按可用内存与 CPU 调整。规划耗时受负载影响，比较时优先参考单进程 CPU 时间。

短试跑可给前两条 Python 命令同时加 `--seeds 1 --generations 2 --root runs/movement_v11_trial`，并给报告命令加相同的 `--root`。前两个参数分别指定从 0 开始的种子数和初始种群以外的代数。每次至少运行全部 64 个任务与规模组合。不要用短试跑的输出替代完整报告。

## 方法

1. `generate.py` 通过 `task_config()` 和 `run_task()` 生成候选轨迹。每个任务、维度、批次大小和种子的组合独立拟合。候选点直接取自优化器历史，保留重复点和批次边界。
2. `replay.py` 按原序、距离优先、方向优先分别回放。同一策略连续继承上一批的终点，统计整条轨迹中的换向，忽略零步。复算函数按实际访问顺序取值，批量接口将结果放回原始行。逐行比对后，再用二维矩形面积独立验证每代可行点超体积。
3. 额外的步长压力测试固定上限为 0.65，即每根轴全量程的 65%。这是用于比较路径搜索的实验参数。每批从同一个原序起点单独尝试，既不改变主实验，也不把无法规划的批次当作已执行。V1 贪心搜索至多尝试 12 个首点，成功率表示能找到路径的批次比例。
4. `report.py` 在检查实验矩阵、各代超体积、逐轴和逐批总量后输出报告。百分比为逐轨迹配对降幅的等权均值，不以某类任务的行程总量加权。按种子整组重采样可保留同一随机种子下各规模及任务之间的相关性。

## 参数与参考点

- 维度为 4、8、12、16，初始种群大小及每代评价数均为 4、8、16、32 中的同一个值。种子为 0 至 29。每条轨迹包括初始种群与 20 代，合计 21 批。起点各分量为 0.5，所有轴的尺度为 1，偏好增加，死区为零。主实验不额外限步。
- 任务均为向量模式、两目标最小化。保留 ConsMGGPO 的 UCB 默认设置，每个个体产生两个变异子代与两个交叉子代。GP 使用当前种群与最近 8 行历史，按优化器已有逻辑去重。默认一次拟合，遇到 BoTorch 的 `ModelFittingError` 才从相同种子重新运行整条轨迹，依次把 `gp_restarts` 提高到 2、4。重试不会额外计入样本数。
- ZDT1 和 ZDT2 的超体积参考点为 (1.1, 11)，DTLZ2 为 (5, 5)，约束模拟任务为 (1, 1)。约束任务的两个目标分别为各坐标到 0.2 和 0.8 的均方距离，可行条件为坐标均值不超过 0.6 且 `x0 - x1 ≤ 0.2`。各任务的参考点固定，便于检查同一任务不同访问顺序的收敛曲线。
- 所有任务无记忆，重排后的数据对应性与行程可直接比较。这里没有重新拟合三次独立优化过程。真实优化器与模拟 EPICS 通信的独立端到端测试见 [V1 测试](../../tests/test_movement_consmggpo.py)。

## 输出文件与续跑

| 文件 | 内容 |
|---|---|
| `trajectories/*.npz` | 单条轨迹的候选点、目标、约束、可行性、状态、超体积、拟合次数设置与警告计数 |
| `runs.csv` | 各轨迹和策略的总行程、换向、逆偏好、峰值、配对降幅和耗时 |
| `axes.csv` | 各轨迹逐轴的行程、平均步长、最大步长、换向和逆偏好次数 |
| `batches.csv` | 每代访问行号、行程、原序同起点对照、耗时、超体积及独立限步测试结果 |
| `manifest.json` | 轨迹与行数、阈值、警告计数、生成环境与关键源码的摘要 |
| `report/` | Markdown 报告、汇总 CSV 和三张统计图 |

生成中断后用原参数重跑。每条完成的轨迹独立保存，已有文件的源码和环境摘要必须匹配。如需更换环境或生成算法，请使用新的输出目录。缺少轨迹时回放会停止。原始缓存与明细只保存在本机，Git 仅跟踪脚本、测试、报告及汇总。
