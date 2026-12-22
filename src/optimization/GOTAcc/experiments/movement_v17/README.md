# V1.7　HALF VM 同步联调

本实验单独启动临时 softIOC，使用真实 Channel Access、GOTAcc 的 `EpicsObjective` 和 ConsMGGPO，逐点调用 Elegant。只在离线批量函数中调用 `MovementSession`。在线任务的移动策略仍被禁用，实验不会启动 HALF 的 IOC 管理器、GUI 或异步文件监视器。

## 复现

从 GOTAcc 根目录启动独立 Python 进程。需要同级的 `../half_linac`、可运行的 `softIoc`、`elegant`、`sddsprintout` 和 Python 的 pyepics、HALF 解析器依赖与完整优化环境。本次使用 PyTorch 2.12.0、BoTorch 0.17.2、GPyTorch 1.15.2、pyepics 3.5.7。

```bash
export PYTHONPATH=src:.. PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python -m experiments.movement_v17.verify
```

- 脚本从 HALF 的 `vm.json` 核对固定通道清单，用 `quad.template`、`flag_sigx.template` 和 `flag_sigy.template` 生成带随机前缀的临时记录。CA 搜索仅指向随机端口的 127.0.0.1，禁用自动搜索。写入前逐一检查连接地址和端口。脚本没有外部 IOC 地址或真机选项。
- 每次从 `half_elegant/halflinac.json` 取当前格点快照，在临时目录由 HALF 的 `ElegantParser` 生成输入。使用 `ALL_MAIN`，从 `HALFpre_1A_main_n30000.dat` 每 10 个粒子抽取一个，本次跟踪 2167 个。更换本地输入会改变数值。
- 采样前同步读取三个 K1 设定，以它们为输入重新跟踪并从 `one.sig` 取横纵 RMS 束斑尺寸，换算为 mm 写入四个临时诊断 PV。随后调用原后端采样函数。这个同步步骤避免读到上一点的诊断值，未覆盖异步发布延迟、屏幕图像处理和真实电源响应。
- 全部运行记录保存在 `runs/movement_v17/<运行编号>/`。各组 `visits.dat` 按实际访问顺序保存全局候选行号、三个 K1 与四个跟踪值。`history.dat` 按优化器原序保存候选、目标、约束和可行性。除 Off 外另有 `movement.jsonl`。全部核对通过后输出 `report.json`。

## 验证内容

QL07、QL08 各在初值 ±0.1 内优化，QL09 采用 `delta_link`，变化量为 QL07 变化量的 −0.5 倍。三轴归一化分母分别为 0.2、0.2、0.1，方向均偏好向上。最小化 PRF04 横纵束斑尺寸。PRF06 横纵尺寸上限分别为初始值的 100% 和 105%。随机种子 17，初始 8 点，随后两代各 4 点。

独立核验程序从每批计划取得行号，检查完整排列和固定末点，再将优化器历史按行号映射到实际采样顺序，逐项比对设定值、联动值、两项目标、两项约束、可行性及状态。各组再与关闭策略和回读确认的原序对照比较历史、最终种群和超体积。另核对六位小数的历史文件。行程和换向统计包含从初值到第一点的移动，不计最终恢复。

**回读边界**　VM 只有 K1 设定 PV。正常组开启确认时，后端检查这三个 PV 的写后值。关闭时跳过该检查，初值快照、联动基准、模拟跟踪取值和独立核验仍会读取设定。实验无法验证独立电流反馈、磁铁达到稳态或磁滞变化。

**异常恢复**　开启确认时，将联动回读指向冻结在初值的临时记录，首点超差后应停止且不采样。关闭确认时，模拟第二点诊断超时，只有首点成功，第三点不得执行。两种异常均检查 `batch_failed`。实验在 `finally` 中调用原有 `restore_initial()`，并核对三个设定均回到初值。此处只验证模拟设备的恢复结果。

## 本次结果

原序、Distance 和 Direction 的实际访问顺序如下。各行从 0 开始编号，竖线分隔三批。Off 与 Monitor 的顺序一致。

```text
原序        0 1 2 3 4 5 6 7 |  8 9 10 11 | 12 13 14 15
Distance    1 6 0 2 5 4 3 7 | 10 9  8 11 | 14 13 12 15
Direction   1 6 0 2 5 4 3 7 | 10 9  8 11 | 12 13 14 15
```

| 模式 | 访问位置改变的行数 | 归一化行程 | QL07 / QL08 / QL09 换向次数 | 各轴逆偏好步数合计 |
|---|---:|---:|---:|---:|
| Off / Monitor | 0 | 12.0345 | 6 / 11 / 6 | 23 |
| Distance | 11 | 8.9862 | 7 / 9 / 7 | 25 |
| Direction | 9 | 9.0322 | 6 / 8 / 6 | 24 |

按实际访问记录从初始设定复算，Distance 比原序少走 25.3%，三轴总换向仍为 23 次。Direction 比原序少走 24.9%，总换向降到 20 次。Direction 的逆偏好步数比 Distance 少 1 步，比原序多 1 步。方向限制以 Distance 为比较基准。本例的负增益联动还会让 QL07 与 QL09 在有变化时方向相反，统一向上偏好无法同时满足。

[八组汇总](report.json) 中每种模式各运行两次。回读确认关闭时每组检查 0 次，开启时每组检查 16 次。共 128 次正常评价，每组 10 个可行点、6 个可行 Pareto 解。按原始候选编号还原后，各组的候选、目标、约束、状态、最终种群和超体积历史一致。两个异常案例均按预期停止并恢复初值。
