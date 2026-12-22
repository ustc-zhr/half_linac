# V2.0-C　Online EPICS 入口模拟验证

[28 组结果](runs.csv) 共 448 次评价。逐行核对后，两个独立设定、联动从轴、两项目标、两项约束及可行状态均对应原候选行。按设备分别与 GUI Off、关闭写后确认的对照比较，各组优化器历史、最终种群和超体积一致。每组 16 点中有 10 个可行点。

| 模拟设备 | 模式 | 访问位置改变的行数 | 归一化行程 | 三轴换向合计 |
|---|---|---:|---:|---:|
| 内存电流 | Monitor | 0 | 13.070 | 32 |
| 内存电流 | Distance / Direction | 11 | 8.497 | 20 |
| HALF VM | Monitor | 0 | 12.034 | 23 |
| HALF VM | Distance | 11 | 8.986 | 23 |
| HALF VM | Direction | 9 | 9.032 | 20 |

Off 与 Monitor 同序，Off 不生成移动日志。统计从初值到第一点开始，止于最后一次评价，不计实验清场恢复。在本次 HALF 输入和种子下，Distance 缩短行程 25.3%，Direction 缩短 24.9% 并少换向 3 次。这里只统计设定值。两种设备均未模拟磁滞、真实电源动态或异步诊断延迟。

## 运行路径和核验

- [实验脚本](verify.py) 从 Studio 在线任务构造配置，直接使用后端工厂、ConsMGGPO 和脚本 `run_task` 或 GUI `EngineWorker.run`。Worker 在主线程同步运行，核对信号，不操作真实窗口。内存组替换通信接口，两组均在原采样函数前同步更新模拟诊断。批次调度、单点评价和优化器均使用仓库实现。
- 每种设备分别运行 GUI Off 和脚本、GUI 各自的 Monitor、Distance、Direction。每项均测写后确认开与关，共 14 组。脚本 Off 保留原有 EPICS 单点评价接口，未用于 ConsMGGPO 整批对照。
- 采用[上一阶段](../movement_v20b/README.md)的内存电流算例和 [HALF VM](../movement_v17/README.md) 的三轴设置。随机种子 17，批次大小依次为 8、4、4，第三轴变化量为第一轴的 −0.5 倍。HALF 使用 2167 个粒子，最小化 PRF04 横纵束斑尺寸，PRF06 横纵上限分别为初值的 100% 和 105%。
- HALF 组使用随机前缀、回环地址和临时 softIOC。三个 K1 设定记录通过 FLNK 更新三个独立命名的模拟回读记录。采样前读取设定并调用 Elegant。回读值是设定的镜像，未验证真实电流反馈。每组结束后实验显式恢复并核对初值。
- 从批次计划提取全局行号，核验每批行号无缺漏、无重复且末行固定。把优化器历史映射至访问顺序，逐行与设备采样比较。另核对 GUI 实时结果及移动日志中的行号、访问序号和移动编号。内存测试还核对写入和读回次数。
- 本次与 V2.0-B 留档配对的 28 组 `visits.dat` 和 `history_hypervolume.dat` 逐字节一致。Studio 将两个最小化目标乘以 −1 后最大化，V2.0-B 直接最小化。统一两列目标的符号后，`history.dat` 和 `history_pareto.dat` 数值一致。

## 复现

在仓库根目录、带 PyQt5 和完整优化依赖的环境中执行。前两条 Python 命令只用内存设备。最后一条还需要同级 HALF 仓库、回环套接字和 V1.7 所列 EPICS 与 Elegant 环境。

```bash
export PYTHONPATH=src:.. PYTHONDONTWRITEBYTECODE=1 QT_QPA_PLATFORM=offscreen
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python -m pytest -q tests/test_movement_v20c.py
python -m experiments.movement_v20c.verify
python -m experiments.movement_v20c.verify --half-vm
```

结果位于 `runs/movement_v20c/<运行编号>/`，每次运行生成 `report.json` 和分组文件。跨版本比对需要另保留 V2.0-B 结果。[专项测试](../../tests/test_movement_v20c.py) 还覆盖非法配置、首批拒绝、设定值读取失败、从轴回读冻结、采样超时、Stop、Abort & Restore 和脚本中断。
