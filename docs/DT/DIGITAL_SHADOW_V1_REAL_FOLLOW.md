# HALF Digital Shadow V1 工作指南：单次捕获与 Follow

V1 提供两种只读操作。**单次捕获**记录一个真机工作点，用同一快照驱动 IMPACT‑T 和 ELEGANT，得到从预注入器到下游的计算结果。**持续 Follow** 在会话开始时固定一份有来源的六维入口束流，随下游真机读回更新 ELEGANT。V1 验收关注真机参数是否进入了正确的模型、结果对应哪个时刻、能否离线重放。模型校准与实测预测精度评估见 [V2 工作展望](DIGITAL_SHADOW_V2_ROADMAP.md)。

## 1. 单次捕获并计算全线

1. **先捕获，再计算。** 一次点击，在同一有界采集窗口读入预注入器和下游所需参数，校验后冻结快照。快照逐项保存 PV、原始值、单位、源时间、接收时间、质量和告警。顺序读取时记录起止时间，有可靠的共同脉冲或发布版本时一并保存。慢更新通道按其发布规则判断新鲜度。
2. **用上游读回生成 IMPACT‑T 输入。** 按下面的映射表渲染本次作业的输入卡和场图，记录真实读回、转换关系及固定假设。运行 IMPACT‑T，导出本次计算的六维粒子、电荷、参考动量和交接记录。
3. **让 ELEGANT 接收本次束流。** 从同一快照取下游四极铁强度，生成 `ALL_MAIN` 格架，用刚导出的粒子跟踪，给出 PRF02–PRF14 的横纵 RMS 和末端存活粒子数。保存上下游输入文件、交接粒子及其摘要、各阶段状态和结果。计算期间即使机器变化，两个阶段都使用最初冻结的工作点。
4. **显示进度，保留失败证据。** 现有本机全量 IMPACT‑T 算例约需 67–85 分钟。界面显示采集时间、当前阶段、耗时和取消入口。缺少必需读回、上游失败或交接校验失败时，下游保持未运行，归档注明具体原因。完整结果可作为后续 Follow 的入口来源。[既有串联算例和时序](IMPACT_ELEGANT_DIGITAL_SHADOW_HANDOFF_20261119.md) · [串联执行器](../../src/shared/digital_shadow/coupled_model.py)

### 真机读回怎样进入模型

| 对象 | V1 要建立的输入关系 | 首次核对要点 |
| --- | --- | --- |
| 枪和发射 | 把热阴极 DC 枪电压映射到枪场幅度。区分阴极发射电荷、时间分布和下游测量的电荷。缺少直接测量的发射分布可采用有来源的固定分布 | 记录电压极性、单位、参考幅度和分布来源。逐项标出由真机驱动的参数和固定假设 |
| RF | 将预聚束器、主聚束器及 L01A/L01B 的可用幅相读回映射到对应 IMPACT‑T 卡。记录名义参考、相位零点及相对幅相的换算 | 保留 KLY1/LLRF01 公共源与各段相对读数的关系，避免将同一变化施加两次。无法确定参考的读数标为仅监视 |
| 螺线管 | 读取五路轴上峰值 B 设定（G），乘以 10⁻⁴ 并按束线方向缩放各自的二维场型，再叠加 Br、Bz。现场程序负责从 B 换算电源电流 | 两份原始场型与五个名义中心已复现 P0 总场。现场核对各线圈的 B 设定值及其沿束流 +z 的方向。峰值、单位和转换见下节。[现有励磁数据](../../configs/machines/half/calibrations/solenoids.json) |
| 上下游交接 | 沿用原生过面 `z = 9.2994809 m`、已有选窗和六维粒子契约，记录电荷、时钟和参考动量。末端 RF 后的 100 mm 已计入上游，额外漂移采用名义 0 mm | 校验送入 ELEGANT 的粒子与本次 IMPACT‑T 输出匹配，并保留实物基准待核的说明。[交接定义](IMPACT_ELEGANT_DIGITAL_SHADOW_HANDOFF_20261119.md) |
| 下游四极铁 | 按实际格架和机器 profile 推导所需元件。当前有 63 个独立的 `K1_total` 真机映射，用 m⁻² 写入 ELEGANT 的对应 `K1` | 核对读回或派生量的含义、单位、极性、更新时间与最终格架。其余沿用的名义格架参数列为固定输入 |
| 真机诊断 | 可选记录屏幕标量、原图或电荷，附采集时间、来源和宽度定义 | 测量缺失时仍可出模型结果。时间或宽度定义不匹配时分列展示，残差留空 |

每个上线的模型输入应能追溯到“读回 → 单位或参考值换算 → 输入卡或格架字段”。V1 可使用有依据的名义系数和设计场图。缺少映射依据的通道须在覆盖清单上标明，界面和归档都要能区分已应用、仅监视、固定假设及待接入项。单次模式的验收必须有真实上游读回驱动 IMPACT‑T 的证据。

### Pre-injector 建议新增的设置

五路螺线管电流已可独立设置，L01B 场幅已有固定 +1% 算例。建议下一批优先开放 **PB 的场幅、相位，以及 KLY1/LLRF01 公共源的场幅、相位**，并允许这四项与五路螺线管一起变化。HALF 的 476 MHz 预聚束器负责首级脉冲压缩，主聚束器继续压缩和加速。只改变横向聚焦无法表达这两段纵向工作点的变化。[HALF 注入器介绍](https://en.nsrl.ustc.edu.cn/2025/0910/c39896a699701/page.htm)

| 顺序 | 建议输入及单位 | 主要看什么 | 接入条件 |
| --- | --- | --- | --- |
| 1 | PB 场幅相对参考值（%）、相位偏移（°，476 MHz） | PB 出口能量调制，后续束长、入窗电荷 | 已有 LLRFPB 幅相通道和 CH2 拾取幅度波形。先支持相对有记录工作点的离线变化。接真机时确认束流经过时的采样点、幅度换算及相位符号 |
| 1 | KLY1/LLRF01 公共场幅相对参考值（%）、公共相位偏移（°，2.856 GHz） | 主聚束器、L01A、L01B 的共同响应，以及交接面的动量、能散 | 以 P0 各段幅度比和相位差为初始参考。分支独立微调须有对应移相器、衰减器或拾取依据，公共变化只施加一次。L01B 单段 +1% 保留为离线回归 |
| 2 | DC 枪高压（kV） | 低能段速度、到达 RF 的时刻、输运 | 已接入 `EGUN_HV/voltage_readback`。保留读回符号，用电压幅值缩放静电枪场 |
| 2 | 阴极单束团发射电荷（pC） | 空间电荷引起的束斑、发射度与传输电荷变化 | 初版可固定分布形状，只改变宏粒子权重及对应束流电流。P0 约 522 pC。FCT1 测峰值电流，ICT01 测下游通过电荷，两者均须保留测量位置和用途 |
| 3 | 发射中心相对 RF 的时刻（ps）、发射脉宽（ps，注明 RMS 或 FWHM） | 捕获窗口、出口束长与能散 | 先定义共同时间零点及栅控脉冲到实际发射分布的关系。枪触发变化只计入一次，保留真实发射时差对各频段的影响 |

**高级输入按用途开放。** 要复现轨道或孔径损失时，再加入有场积分与位置依据的上游校正铁，以及初始束心与角度。研究发射分布时，再选择带版本的源粒子文件，或设置阴极发射尺寸和横向动量分布。宏粒子数、PIC 网格、时间步长适合数值收敛研究。交接面、相位选窗和电荷定义随模型版本保存，以便同一口径比较工况。

**界面与首轮验收。** P0 可作为初始值，RF 场幅显示为参考值的 100%，相位偏移为 0°。归档同时保存参考工况、实际进入输入卡的值和来源（快照读回、手动覆盖或名义值）。先验证默认参数复现 P0，再用已有 L01B +1% 验证幅度作用范围，最后分别改变 PB 相位和公共源相位，核对受影响的输入卡及各段间相位差。单次捕获可沿用同一组模型参数，Follow 继续使用冻结入口。[RF 参考及 P1 验收](IMPACT_ELEGANT_DIGITAL_SHADOW_HANDOFF_20261119.md#5-p1-离线上游重算) · [真机通道](../../configs/machines/half/control_backends/real.json)

### 螺线管场型与 P0 离线复核（2026-12-03）

两份 T7 都给出了二维柱坐标场 Br、Bz。按原 MATLAB 脚本，对每种场型用同一个轴上 Bz 最大值归一化两个分量，再乘以该线圈的峰值，平移到束线坐标中的中心，最后逐点求和。原脚本输出 PARMELA 所用的 `SOLENOID.T7`。下表是复现 P0 的**模型名义值**。[组合脚本](../../configs/machines/half/field_maps/solenoid/CombineSolenoid.m) · [短螺场型](../../configs/machines/half/field_maps/solenoid/SHORT3.T7) · [中螺场型](../../configs/machines/half/field_maps/solenoid/MIDDLE3.T7)

| 线圈 | 场型 | 模型中心 z（cm） | 名义单线圈峰值（G） |
| --- | --- | ---: | ---: |
| SS01 | SHORT3 | 40 | 390 |
| SS02 | SHORT3 | 92 | 430 |
| SM01 | MIDDLE3 | 131 | 680 |
| SL01-1 | MIDDLE3 | 324 | 790 |
| SL01-2 | MIDDLE3 | 365 | 790 |

**PARMELA → IMPACT‑T。** PARMELA 网格的 r 为 0–1.5 cm，束线 z 为 −10–500 cm，二者步长均为 0.01 cm。P0 的 IMPACT‑T 类型 3 场图沿 z 每隔一个点取样，表内使用局部 z = 0–510 cm，输入卡起点为 −0.1 m。r 保持原步长，从 1.5 cm 到 3.1 cm 的额外网格复制最外圈场值。输出保持 Br、Bz 列序、每个 z 截面内 r 变化最快，磁场从 G 乘以 10⁻⁴ 转为 T。额外径向范围是插值用的边界延拓。[P0 输入卡与场图说明](IMPACT_ELEGANT_DIGITAL_SHADOW_HANDOFF_20261119.md#5-p1-离线上游重算)

**复核结果。** 用两份单磁铁原图和表中名义值重建，与既有归档逐点比较。PARMELA 总图（51,001 × 151 个 z、r 点）的 Br、Bz 最大绝对差均约 5 × 10⁻⁶ G。转换后的 IMPACT‑T 总图（25,501 × 311 点）与归档 `1T2.T7` 的两个分量最大绝对差均约 5 × 10⁻¹⁰ T，与文本输出舍入一致。该项验收覆盖场图输入，未运行粒子跟踪。

**五路独立输入。** 原脚本用 `Mscale3 = Mscale2` 让最后两块中螺在名义工况下等强。现场单次工况分别读取五路 B 设定值，将 G 换为 T，并按各自的束线方向缩放场型。离线电流工况通过每块线圈的励磁曲线得到以 T 为单位的峰值。两条路径共用场型平移和叠加步骤。可逐路检查总场差是否等于该线圈平移后的归一化场型乘以峰值改变量，包括中螺重叠区域。[现场配置](../../configs/machines/half/apps/digital_shadow.json) · [离线励磁曲线](../../configs/machines/half/calibrations/solenoids.json)

### 使用五路电流生成 IMPACT‑T 输入

在 **Offline particle model → Pre-injector only** 或 **Coupled** 选择上游工况 **Five solenoid currents · offline**，填入五路安培值，再运行模型。作业使用自己生成的 `impact/1T2.T7`。归档保留每路电流、峰值、模型中心、场型文件及励磁数据的 SHA-256，交接记录也保存本轮场图的 SHA-256。原有 P0、P1 仍可分别选择。当前五路按 P0 正场方向合成，超出任一路励磁实测区间时会指出磁铁和区间。

只检查输入时，使用 `prepare-solenoids` 可跳过粒子跟踪。以仓库的 HALF Python 环境，在一个新的输出目录生成 `1T2.T7` 和 `solenoid_field.json`。以下为根据 P0 峰值反算的离线测试电流：

```sh
mkdir -p runs/solenoid-check
echo '{"SS01":4.837515171788183,"SS02":5.31454449220542,"SM01":42.77005064419658,"SL01-1":49.72030578558494,"SL01-2":49.7702481984967}' > runs/solenoid-check/p0-currents.json
python3 scripts/run_digital_shadow.py prepare-solenoids --currents runs/solenoid-check/p0-currents.json --output-dir runs/solenoid-check/p0
```

同一命令也接受 `--snapshot 已保存的快照.json` 替换 `--currents`。它从 HALF 真机 profile 对应的 `MachineStateSnapshot` 取五个 `current_readback`，检查 PV 映射、单位、质量和采集窗口，并把输入快照一并归档。CLI 和 GUI 均可离线运行。粒子模型请求使用 `impact_variant="solenoid-currents"` 和以五个元件名为键的 `solenoid_currents_a` 对象。

2026-12-03 已通过全网格验收。由上述名义电流生成的场与 P0 两分量最大绝对差为 5.01 × 10⁻¹⁰ T 以内。分别只增加一路 1 A，将生成文件减去名义文件，五组差场与各自原图独立计算的差场相差均小于 1.0 × 10⁻¹⁰ T。在 z = 345 cm 的轴上，单改 SL01-1 与单改 SL01-2 分别使 Bz 增加 0.659 mT 和 0.735 mT。用实际 IMPACT‑T 可执行文件和新名义场图做了 20 步输入检查并正常退出。全程未连接真机，本次未重复 42,000 步全线跟踪。[本机验收报告](../../runs/digital-shadow-solenoids-98d6r15j/acceptance.json)

## 2. 持续 Follow 先跟随下游

- **开始会话。** 操作员选择一次成功单次捕获导出的入口，或另一份带交接记录的可用归档。冻结入口、格架模板和资源，显示入口来源快照、时间和假设。首份有效下游快照立即触发 ELEGANT。
- **决定何时重算。** 持续只读采集下游。采集窗口内的稳定性容差与触发重算的变化阈值分别记录，依据设备分辨率和稳定段读回确定。重算时与上次用于计算的输入比较，避免漏掉多次小步累积的变化。保留原始值。当前模拟路径要求两次读数完全相同，Follow 对浮点值取精确摘要，这两处都需要用现场噪声记录验证。[采集校验](../../src/shared/digital_shadow/particle_capture.py) · [Follow 调度](../../src/shared/digital_shadow/particle_follow.py)
- **机器变化快于计算时。** 同时最多运行一个 ELEGANT 作业，保留一份最新待算快照，记录跳过的工况数。界面分别显示最新读回、正在计算和已发布结果的快照 ID、时间和结果年龄。上游监视量若偏离入口工况，明确提示“入口对应较早工况”，继续标明当前下游结果使用的入口。要更新入口，可重新做一次单次全线计算，再以新入口开始会话。
- **异常和停止。** 断连、必需读回过期或跟踪失败时保留最后成功结果，显示原因及时间。连接恢复后检查最新有效工况。Stop 结束本会话的采集与计算，已完成轮次仍可离线重放。
- **确定可用节拍。** 现有默认每秒检查一次、采集预算 5 秒。隔离 VM 从采完到 GUI 发布为 14.8–20.8 秒。现场分别记录采集、排队、跟踪和发布耗时，再按每班次的归档量设定容量和保留策略。[既有 Follow 验收](IMPACT_ELEGANT_DIGITAL_SHADOW_HANDOFF_20261119.md#10-全线快照采集与-follow-验收)

## 3. 从现有实现到现场验收

### 使用同一快照准备输入、跟踪和重放

在 **Offline particle model → Coupled → Full-line snapshot · gun HV and solenoid B** 选择快照文件，点击 **Prepare inputs** 检查输入，或点击 **Run coupled model** 跟踪。导入归档的 `request.json` 可恢复快照和采集证据路径。GUI 的 **Capture real and run** 在五路现场映射齐备后可用，单击后在同一读取窗口采集枪压、五路 B 设定和格架需要的 63 项 K1_total，共 69 项。枪压和四极铁的来源是读回，磁场的来源是设定值；RF 与发射分布使用 P0。每路保存 IOC 源时间、接收时间、质量和单位。窗口是有界的顺序或并批采集，未建立共同脉冲的对应关系。

枪压读回取自 `HALF:EG:HV:voltage:ai`（kV）。五路磁场只有设定值，采集器读取 `IN:MG:L002:<线圈>:B:ao`，其中线圈为 `SS01`、`SS02`、`SM01`、`SL01-1` 和 `SL01-2`。B 通道须提供 G 或 Gauss 工程单位。五路磁场方向待现场确认。配置中的 `direction` 指定峰值怎样换算到束流坐标系。带符号的轴向场用 `"signed_z"`，非负幅值用整数 `1` 或 `-1` 指定方向。[HALF 配置](../../configs/machines/half/apps/digital_shadow.json)

在 HALF Python 环境中运行下列命令。示例从环境变量 `HALF_IMPACT_BENCHMARK` 和 `HALF_IMPACT_LIB_DIR` 获取 P0 算例与运行库目录，也可给 `example` 和 `run-coupled-real` 传入 `--impact-benchmark-dir`、`--impact-library-dir`。

```sh
python3 scripts/run_digital_shadow.py example --coupled --output-dir runs/coupled-example
python3 scripts/run_digital_shadow.py run-model --request runs/coupled-example/request.json --prepare-only --output-root runs/coupled-preview
python3 scripts/run_digital_shadow.py run-model --request runs/coupled-example/request.json --output-root runs/coupled-tracking
```

准备归档中，`applied_inputs.json` 列出实际使用的峰值、方向、四极铁强度及固定假设；`input_diff.json` 比较 P0 输入和设计格架。生成文件位于 `upstream/impact/ImpactT.in`、`upstream/impact/1T2.T7` 和 `downstream/tracking.lte`。预览时入口电荷和参考动量待上游跟踪确定。正式计算依次运行两段，两段共享快照 ID、内容摘要和交接证据。用 `run-model --request <归档>/request.json --output-root <新目录>` 可在具有相同模型资源的主机上断开 EPICS 重放。

现场单次入口为 `python3 scripts/run_digital_shadow.py run-coupled-real --connect-real --output-root runs/coupled-real`。下游 Follow 继续使用 VM 或模拟真机入口，真机 Follow 留待取得单次归档后的下一阶段。[GUI 操作](DIGITAL_SHADOW_GUI.md)

2026-12-04 完成离线验收。隔离的本机 IOC 在一次采集中返回了全部 69 项。用合成快照逐项扰动时，枪压仅改变 P0 枪输入卡，QT02 仅改变格架中的 QT02。五路 B 各自增加 1 G 后，整张 Br、Bz 差场与单线圈预期差场的最大绝对差均小于 10⁻¹⁰ T。用 800 个宏粒子和 16 × 16 × 16 的 PIC 网格运行实际 IMPACT‑T 和 ELEGANT，再用同一归档重复运行，交接束流统计和 13 个屏幕的 26 个横纵 RMS 逐项相同。生产 P0 采用 40,000 个宏粒子，本轮全线重放使用了较小的算例。现场验收仍需用一份真机归档核对五路磁场及其方向。[采集回归测试](../../tests/test_digital_shadow_coupled_capture.py)

| 顺序 | 交付物 | 通过条件 |
| --- | --- | --- |
| 1 · 核清输入 | 上下游字段覆盖清单、映射版本和一次只读采集 | 离线注入缺项、错误单位、断连和过期值，能定位通道并区分必需与可选。VM、模拟真机和实机来源在界面与归档可辨 |
| 2 · 验证输入传递 | 用成对离线快照生成实际输入文件 | 逐路只改一个已映射的上游量，核对预期输入卡或该线圈场分量发生变化，其余独立设置保持一致。另设仅改变一个下游四极铁的用例，核对上游输入一致、对应 ELEGANT 格架字段变化 |
| 3 · 验收单次 | 在控制室一次点击只读捕获，自动依次运行两段 | 两段引用同一真机快照。能从下游输入追溯到本次生成的六维粒子，并从归档断网重放两段，在记录的数值容差内复现交接量和逐屏结果。中止或上游失败均有阶段记录 |
| 4 · 验收 Follow | 用已验收的单次归档启动仅下游会话 | 以**相同入口、相同下游快照和相同跟踪配置**离线对照，Follow 与单次的下游结果一致。用录制数据覆盖稳定、连续变化、上游偏离、断连恢复与 Stop，确认各轮共用冻结入口且只调度 ELEGANT |
| 5 · 值班席观察 | 保存一个实际运行时段的单次和 Follow 记录 | 操作员能指出最近读到哪一刻、当前显示哪轮、上游来自哪次捕获。记录真实耗时、跳过的工况和存储占用，确认结束后无本会话残留任务 |

初期可用于班次交接、工作点差异定位和异常后复盘。例如，比较两轮归档就能查明 QT02 的真实读回是否进入格架，以及更早的预注入器变化是否已反映在当前使用的入口束流中。这些结论可由时间、快照和模型输入直接核查。

### 离线基准和后续现场核对

**RF 离线基准。** L01B 的模型场幅提高 1% 时，应只改变指定的 172 张 RF 卡的幅度。已有 P0/P1 归档可用于复核交接和 13 屏结果。用真机 RF 信号驱动这项参数还需确定拾取通道和幅度参考。[L01B 基准](../../configs/machines/half/benchmarks/digital_shadow_p1.json) · [归档复验脚本](../../scripts/check_digital_shadow_coupled.py)

现场核对涉及以下三类信号。

- **螺线管。** 用已复现的两类场型和五个名义中心做单线圈扰动测试，同时核对五路 B 设定及方向。现场归档保存原始 Gauss、采用的有符号峰值、场型版本和本轮合成场图摘要。[磁测原件](../../configs/machines/half/references/solenoid/)
- **RF。** 核对 L01B 拾取信号、单位、名义幅度参考，以及它与 LLRF01 公共源的关系。相位接入时另核对符号与零点。可先归档未确认的读数，并标为仅监视。[现有 RF 核对记录](IMPACT_ELEGANT_DIGITAL_SHADOW_HANDOFF_20261119.md#5-p1-离线上游重算)
- **枪压。** `HALF:EG:HV:voltage:ai` 是 DC 枪电压读回，现场确认工程单位为 kV。在粒子模型的 Pre-injector 或 Coupled 页面点击 **Read real PV**，核对采集时间和幅值后运行。也可以手动输入非负 kV 进行离线试算，留空使用原 P0 输入。该按钮只读取枪压。现场整线作业使用上文的 **Capture real and run**。[真机配置](../../configs/machines/half/control_backends/real.json)

枪压换算采用 P0 枪场图 `1T1.T7` 的轴上纵向电场积分，约 −99.992688 kV。程序将电压幅值除以积分绝对值，只更新静电枪卡的场幅系数。例如 80 kV 对应约 0.800059。快照保留原始符号和时间戳；若 IOC 未返回单位，采用 HALF 配置中的 kV，若返回冲突单位则提示核对。请求和交接记录可追溯到同一份已保存的读数。

命令行单次采集用 `python3 scripts/run_digital_shadow.py capture-gun-voltage --connect-real --output-root runs/gun`。离线计算用 `python3 scripts/run_digital_shadow.py run-model --request request.json --gun-snapshot <machine_snapshot.json> --output-root runs/model`。其中 `request.json` 为 Pre-injector 或 Coupled 请求，`--gun-snapshot` 指向采集命令返回的文件。

下游 Follow 可同时用已有六维入口开发。等单次实机链路产出第一份入口归档后，用该入口和同一份下游快照交叉验收两个模式。这使螺线管资料核对与 Follow 开发各自推进。
