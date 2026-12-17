# Twiss Transport 使用与验证

在 Emittance → Twiss 中按比较目的选择预设。所有线性计算都使用模型 RF。四极铁 K₁ 快照完整并不保证历史 RF、束流分布和轨道条件相同。

1. 用 **Use Result** 导入四极扫描或多屏测量，也可直接输入参考点的 β、α 和动能。ε 为可选的几何发射度，单位 mm·mrad。Twiss 页的能量与扫描设置分开。
2. 选择 K₁ 来源。导入测量后默认 Measurement。Current 需要点击 **Read K₁**，结果保持冻结，直至下次显式读取。Design 用设计值，Load 可以打开快照、扫描 metadata.json 或多屏 JSON。
3. 用 **K₁ details** 核对磁铁参数。No fill 仅计算连续已知区段。Fill · Current 需要再点击 Read K₁，Fill · Design 只补入缺失的设计值。补齐结果会标为 Mixed。
4. 点击 **Calculate Twiss**。修改输入或预设后重新计算。图例复选框控制叠图，Bmag−1 始终对应当前预设的两条曲线。仅有部分区段时，右侧结果为实际覆盖的末端。
5. 用 **Use Result → Open Twiss Archive** 打开 twissResults.jsonl。v1 只供查看，v2 可以恢复输入并按冻结快照重算。重新执行 Tracking Validation 将重新读取最新 VM 结果，历史叠图保留在归档中。


保留现有单平面分析、手动输入和传输矩阵显示。复用 [Matching](emittance_twiss_matching.md) 的参考点、失配公式和能量约定。保持 Matching 求解、目标、应用及恢复流程不变。Twiss Transport 不写 PV，不修改 IOC、运行中的 VM 或生成的 lattice。

## 1. 先确定比较对象

| 曲线 | 入口条件 | K₁ | 能量与 RF | 计算来源 |
|---|---|---|---|---|
| A · Design Optics | 设计 Twiss | 设计值 | 设计值 | 固定设计线性光学 |
| B · Current Optics | 设计 Twiss | 选定快照 | 本次比较条件 | 线性正推 |
| C · Reconstructed | 参考点测量值反推的等效入口 Twiss | 与 B 相同 | 与 B 相同 | 线性反推、正推 |
| D · Tracked Twiss | 该次 VM 的粒子分布 | 该次运行输入 | 该次运行输入 | 粒子统计 |

界面中 B 的图例附带快照来源，如 `Current Optics · Measurement`。A 始终保留原始设计。C 是测量约束下的线性推算，测量点只用一个实心标记，上游标为反推，下游标为预测。

| 模式 | 默认曲线 | 固定条件与结论 |
|---|---|---|
| Beam Mismatch，导入测量后默认 | B / C | 共用 K₁、入口能量、RF 和线路。评估等效入射失配，其中可能包含测量和模型误差 |
| Lattice Change，无测量也可用 | A / B | 默认锁定设计入口 Twiss、能量与 RF，只改变 K₁。能量或 RF 改变后标明综合差异 |
| Design Comparison | A / C | 评价与设计目标的总偏差，允许 K₁ 不同 |
| Tracking Validation，V1.2 起 | C / D | 先比较同状态、同位置、同统计定义的测量点，再看其他位置。单独验证传输模型见 V1.3 |

切换模式若改变了能量或 RF，重新计算受影响的曲线，并显示采用的条件。禁止把设计能量下的 B 与测量能量下的 C 当作同条件结果。只切换图例、指标或光标位置时复用已计算的结果。

## 2. 线性重建与快照

### 01 · V1.0 统一参考点和能量

涉及 [main.py](../../src/apps/emit_measure/main.py)、[matching_import.py](../../src/apps/emit_measure/matching_import.py) 的导入约定及 [model_backend.py](../../src/shared/machine_profile/model_backend.py)。

- [x] 从同一份测量记录读取线路、平面、β、α、可选几何发射度、参考点动能和快照。四极扫描用扫描磁铁入口，多屏用参考元件出口。手动输入允许选择边界，修改导入值后保留原值并标明覆盖项。缺失能量时清空旧值。
- [x] 给 `get_full_twiss_profile` 及其协议增加可选参考边界，旧调用默认入口。入口用 `ent2ent`，出口用 `ent2exit`，能量反推使用同一段元件。相同边界使用单位矩阵。按线路中的出现序号区分重名元件，归档无法唯一定位时提示选择。
- [x] 以同一边界计算光标位置、测量标记和残差。跨 RF 使用参考点动能和模型 RF 推算入口能量，记录来源。K₁ 沿用现有换算，不做二次能量缩放。

**验收**　对非零长度四极铁，入口和出口分别与独立矩阵结果一致。对 RF 腔，选择出口只多计一次该腔增益。覆盖线路首元件、重复出现的元件、单平面有效和连续导入不同能量的两次测量。

### 02 · V1.0 保存并选择 K₁ 快照

新增 `src/apps/emit_measure/twiss_snapshot.py`，复用 [model_snapshot.py](../../src/shared/machine_profile/model_snapshot.py)。在四极扫描和 [多屏会话](../../src/apps/emit_measure/multi_screen.py) 的创建及存档处接入。

- [x] 按实际线路和边界推导所需四极铁。保留原有局部 `model_snapshot`，VM 测量在扫描前或多屏会话开始时尽量保存 `full_line_snapshot`、采集时间、线路、模型指纹及可用的 VM 运行标识。局部与全线重叠字段取同一批读数。全线额外字段缺失不影响原有局部测量。仅在 VM 已就绪、输入版本和线路相符、重叠 K₁ 一致时使用该次冻结输入补全。真机采集保持原有局部读取范围。
- [x] 分开记录扫描前基准、各扫描点和恢复写入状态。恢复记录不证明电流已稳定。基准用于重建，扫描点用于拟合。多屏会话及逐点扫描跨越多个时刻，保存的是起始状态，不能据此推定全程不变。
- [x] 提供 Measurement、Current、Design、Load 四种来源。导入测量默认 Measurement。只有选择读取当前值或显式刷新时才为 Twiss 分析读取当前后端。一次计算冻结一份快照，B、C 和归档共用。
- [x] 状态行显示来源、覆盖数和时间。详情列出缺失项、逐磁铁来源、设计值、选定值及 ΔK₁。检查机器、后端、线路、单位和模型指纹，区分不兼容与旧归档缺少证据。

| 快照情况 | 允许的操作 | 界面提示 |
|---|---|---|
| 全线 K₁ 齐全 | 计算完整曲线，另列 RF 和能量来源 | 显示覆盖数，不推定已复现全部运行条件 |
| 只有扫描段 | 从测量点向两侧计算连续覆盖区段，遇到未知 K₁ 停止。缺少入口到测量点的路径时不生成 B 或全线反推结果 | 显示缺失元件与可用区段 |
| 显式用当前或设计值补齐 | 仅填缺失项，保留原始快照和合并后的逐项来源 | Mixed，假设分析 |
| 用历史测量配合整套当前或设计 K₁ | 固定测量点重新推算，标出上游 K₁ 的变化 | 假设分析，不能据此认定磁铁变化后测量点仍保持原状态 |

**验收**　用禁止 PV 访问的测试回放完整及缺失快照。只有 QL09、QL10 的记录仍可推到 PRF03，但不能穿过快照外的未知四极铁。刷新后旧结果过期，补齐不改原归档。

### 03 · V1.1 计算三条线性曲线和指标

新增 `src/apps/emit_measure/twiss_transport.py`，只处理冻结输入、模型计算和结果组织。复用 [matching.py](../../src/apps/emit_measure/matching.py) 的 `Point`、`TwissTarget` 和 `mismatch()`，支持仅给 β、α 的输入。

- [x] A 调用现有设计光学接口。B 用设计入口 Twiss 和选定条件正推。C 在完整路径上反推至入口再正推，局部路径直接以测量边界为起点。每条曲线保存有效范围、入口条件、方法和数据来源。
- [x] 在同一物理边界比较 β、α 和 Bmag−1。位置按线路、元件序号、边界对齐，不能只按名称或最近的 s 合并。α 报绝对差，β 可报相对差。缺失或无效量留空。
- [x] 同一无耦合线性映射下，B/C 的 Bmag−1 以摘要为主，沿线漂移用于检查数值一致性。A/B、A/C 可查看沿线变化。闭合误差只作为计算自检。

**验收**　全设计输入时 A、B、C 重合。固定测量状态只改入口 Twiss，A、B 不变。固定设计入口只改 QL10，B 在 QL10 上游不变。用独立硬边矩阵校验下列 X 平面样例，β 和 α 按表中精度取舍后应一致。

| QL09 入口 β / α | QL10 K₁ (m⁻²) | PRF03 β (m) | PRF03 α |
|---|---:|---:|---:|
| 22.11 / 6.02 | −2.753931 | 14.514 | −0.04476 |
| 22.11 / 6.02 | −2.513931 | 13.471 | 0.46611 |

样例使用 QL09、QL10 各长 0.15 m，QL09 K₁ 为 0.4677693 m⁻²，两磁铁之间漂移 0.35 m，QL10 至 PRF03 漂移 0.925 m。把这些输入做成独立测试夹具，避免依赖本机历史运行目录。

### 04 · V1.1 接入 GUI 和归档

- [x] 在 `main.py` 保留现有线程和曲线区，增加参考边界、K₁ 来源、快照详情和前三种对比预设。保留 β、√β、α、γ 和矩阵显示。光标显示边界、各曲线数值与该处 ΔK₁。
- [x] 提交计算时固定输入和请求编号。输入变化将结果标为过期，迟到的线程结果不得覆盖新状态或写入另一条测量记录。单条参考曲线失败时保留可用结果并说明原因。
- [x] 在 `twissResults.jsonl` 追加 `twiss_result_v2`，保存参考点、原始测量及覆盖项、选定快照、模型指纹、能量与 RF 来源、曲线、有效范围和诊断。兼容 v1 的 `profile` 和 `design_profile`，旧记录的未知状态保持未知。

**首批交付判据**　从扫描或多屏导入后可完成默认比较，从空白界面可独立分析 K₁ 变化。切换指标不调用 Elegant、不读 PV。v2 能在相同模型下离线复算，v1 可查看，部分结果不会被误标为全线验证。

## 3. 粒子验证

### 05 · V1.2 只读接入 VM Tracking

- [x] 新增 `src/apps/emit_measure/twiss_tracking.py`。优先读取 [VM Workbench](../../src/virtual_machine/workbench_data.py) 已发布的 `result.json`，核对完成状态、session、计算编号和输入版本，防止读取过程中切换运行。无需在 GUI 中启动跟踪。
- [x] 核对线路、元件边界、基准 K₁、RF、入口束流、能量及可追溯的测量状态。扫描期间磁铁有意变化，比较参考点时使用可核实的基准运行。状态不同或无法确认时只允许明确标记的参考叠图，关闭同状态验证结论。
- [x] 核实本地 Elegant 输出列的含义和单位，用同一次 WATCH 坐标独立复核投影 β、α、发射度。按需扩展 Workbench 归档。分开显示投影和色散修正结果，缺少 α 时禁用相应 Bmag，缺少修正量时不替代。
- [x] 增加 RMS、归一化发射度及测量点残差。线性曲线共用测量归一化发射度，按局部动量换算几何发射度，注明仅含 betatron 的包络。Tracking 使用实际统计值并显示传输率。未提供发射度时仍可计算 α、β。

**验收**　覆盖结果更新中、旧版本归档、状态不符、重复元件、缺列及有色散场景。使用相同粒子样本校核统计定义。读取失败不影响原有线性分析。

### 06 · V1.3 独立离线验证

- [x] 参考 [独立线路验证](../../scripts/validate_matching_independent.py) 和 [测量链诊断](../../scripts/diagnose_emittance_measurement.py)，新增独立 Twiss 验证脚本。使用临时目录和冻结输入，保存模型、粒子源、随机种子、样本数和报告。
- [x] **测量误差**：在同一测量边界比较扫描或多屏重建与粒子统计。**传输误差**：从该边界同一批粒子的二阶矩启动线性预测，与这些粒子的下游跟踪对比。另选未参与拟合的屏幕检查预测残差。
- [x] 先验证小发射度、零能散、零电荷的线性极限，再逐项加入能散、电荷及实际 VM 设置。覆盖 QL、QT、跨 RF、色散段和人为偏置输入。线性极限按数值精度和采样误差设置测试容差，实际束流报告差异及不确定度，不套用 Matching 的目标容差。

**验收**　报告能区分测量点偏差和下游传输偏差。人为偏置的测量即使正反算闭合，也应在独立比较中暴露偏差。历史粒子或非 K₁ 状态不完整时，将实验标为近似复现。

## 4. 实施时的回归检查

在 half_linac Python 环境中运行。独立跟踪需要 Elegant 和 SDDS。

```bash
source scripts/setup.sh
export QT_QPA_PLATFORM=offscreen
python3 -m unittest discover -s tests -p 'test_emit_twiss_*.py' -v
python3 -m unittest tests.test_elegant_backend tests.test_machine_snapshot \
  tests.test_emit_multi_screen tests.test_emit_multi_screen_workspace \
  tests.test_emit_width_method tests.test_vm_workbench
python3 -m unittest discover -s tests -p 'test_emittance_matching*.py' -v
bash scripts/check.sh
python3 scripts/validate_twiss_transport.py --output /tmp
```

[独立验证脚本](../../scripts/validate_twiss_transport.py) 在新建的临时目录中保存输入、WATCH 粒子和各工况的 report.json。可用 `--case` 单独选择 linear、radiation、spread、charge 或 vm。vm 使用本地 HALF VM 输入文件和粒子源，不访问 PV。其余工况采用可重复的合成束流。使用 WATCH 的粒子 RMS 做三位置反演，QL12 和 PRF09 留作预测检查，未经过相机成像或图像拟合。

- linear 关闭弯铁辐射，使用零电荷、零初始能散的小发射度束流。radiation 保留弯铁辐射。spread 引入有限束长、能散，charge 在此基础上引入电荷。有限束流结果用于诊断，不套用线性极限容差。
- transport 中的 bmag_minus_one 使用起点全束流预测，retained_bmag_minus_one 先用 particleID 筛选到达终点的粒子，再计算起点二阶矩。transmission 为这两个位置之间的粒子数比例。
- 线性曲线的 RMS 仅含 betatron 项。VM 默认投影 β、α 由束斑、几何发射度和位置斜率协方差计算。勾选 Dispersion corrected 后读取 Elegant 的 betaxBeam、alphaxBeam 等色散修正列。旧版 VM 结果若缺少 α，仍可显示 β，不能计算跟踪 Bmag。下一次使用更新后的 VM 管理器生成新结果时会保存新增列。
- VM 结果与基准运行、能量、K₁ 或 RF 不相符时仅用于参考。不同线路拒绝叠图。即使运行一致，图像高斯拟合和粒子 RMS 仍可能有系统差异。
