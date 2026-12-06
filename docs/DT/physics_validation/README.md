# 物理验证：证据核验与下一步采集

2026-12-05，实施规划第三项的离线部分。当前范围按用户说明调整：暂不考虑模拟与实机的相位对齐，暂不开展局部验证；屏幕束宽输出按高斯拟合 σ 记录。新增统一入口 `scripts/check_vm_dt_physics.py`，复用现有 P0/P1 原始归档检查和 WP2-01 留出分析，不重复实现物理模型、拟合器或图像算法。它只读取文件，不启动求解器、不连接 PV、不改动 VM/IOC 同步和机器配置。

当前结论：P0/P1 多工况数值复验通过；此前独立留出流程的示例为合成数据，当前暂缓局部验证。按用户后续指示忽略交接机械偏移，保持 IMPACT-T 输出面及零额外漂移，相关机械／末端场图与法兰对应不再作为当前待完成项。诊断测量面、独立实测与完整误差预算仍未完成核定；模拟与实机的相位对齐暂不纳入本阶段。

## 1. 交接基准

[handoff-basis.json](handoff-basis.json)记录数值接法与四项待补证据。读取时核对与现有冻结基准一致，拒绝重复漂移、错误参考面、缺项及伪造的文件校验值。

| 已有数值约定 | 数值 |
| --- | --- |
| IMPACT-T 末端 RF 面 | z = 9.1994809 m |
| 原生过面 | 264 号，z = 9.2994809 m |
| IMPACT-T 已跟踪漂移 | 0.1 m，仅计一次 |
| ELEGANT 参考面 | ALL_MAIN / C#1 entrance，名义额外漂移 0 mm |
| C#1 至 BL01A 入口 | 源格架的两段 0.25 m 漂移 |

机械偏移定义沿用既有审查：`Δ = D − 0.5 m − 0.1 m − δ_RF`，下游为正。D 为选定法兰到 BL01A 入口的同基准轴向距离，δ_RF 为末端 RF 面相对该法兰的偏移。历史记录中的约 600.7 mm 来自 `(934.72 − 906.34) pt × 21.167 mm/pt`，不是直接标注尺寸；相减得到约 `+0.7 mm`。记录同时指出图元坐标步长折合约 2.54 mm，因此该取点方法不足以支持亚毫米偏移结论。此数仅用于历史灵敏度试验；不能把图上约 +0.7 mm 的偏移改写成正式补偿值。证据与既有灵敏度试验见[交接记录](../IMPACT_ELEGANT_DIGITAL_SHADOW_HANDOFF_20261119.md#6-p2-截面绑定核对)。

清单保留机械基准、场图坐标注册、RF/到达时间时钟、诊断有效测量面四项。其中交接机械偏移、末端场图与法兰的偏移对应、RF 与实机的相位对齐标为 `deferred`，不列为本阶段待完成项；模拟内部的时间与相位约定检查保留。忽略机械偏移是本阶段采用的模型约定，不表示安装测量已完成。每项可附 `{path, sha256}` 文件引用，路径相对证据清单；`documented` 仅表示已提供且校验通过，不能自动认证对齐正确。新证据若要求改变名义接法，应建立新基准版本并重做回归，保留原 P0/P1 记录。

## 2. 诊断定义

报告从当前 MachineProfile 和 `apps/digital_shadow.json` 读取有 Real 映射的束宽通道；不复制另一份可选设备列表，也不连接这些地址。

| 观测 | 当前定义 | 验证用途 |
| --- | --- | --- |
| ELEGANT WATCH 粒子 | population RMS，标准差围绕质心计算 | 冻结数值回归与粒子预测 |
| ELEGANT 屏幕横纵投影 | Gaussian sigma，零背景粒子计数拟合 | VM / DT 的拟合宽度和形状展示，归档保留拟合质量 |
| PRF06、PRF08 SIZE | Gaussian sigma | 保留原定义，不能直接作为粒子 RMS 精度残差 |
| PRF07、PRF09 SIZE | Gaussian sigma，2026-12-05 用户确认；单位 mm | 与 PRF06/08 统一记录为高斯拟合 σ |
| WP2 原始图像处理（暂缓） | 冻结 ROI/背景/标定后的投影 RMS | 保留历史局部验证流程，不替代现场 Gaussian sigma 定义 |

仓库里的 [Beam Monitor](../../../src/apps/beam_monitor/main.py) 默认对相机图像的横纵投影做高斯拟合，拟合常数背景项。ROI 或显示窗口、背景扣除和强度阈值可随操作设置变化。界面单独读取设备发布的 SIZE。现有证据确认 PRF06–09 的 SIZE 是高斯拟合 σ，发布端的具体窗口和预处理仍待核实。

模拟采用 [共享投影拟合器](../../../src/shared/beam_diagnostics/image_fit.py)。每平面均匀分 100 箱，范围覆盖所有粒子和质心两侧各 4 倍粒子 RMS。以箱中心拟合归一化计数，固定背景为零。全线复算曾发现，在有限窗口内放开常数项会让部分平顶分布给出远超分布范围的 σ。归档记录拟合参数、归一化残差和分辨率或截断等质量标志。现场 SIZE 的精度比较仍需确认观测处理一致，现有残差门控继续适用。

VM 的 Screen 和 DT 的 **Beam evolution…** 均可选择 **X profile / Y profile**，[运行导出](../SHARED_TRACKING_RUNTIME.md#完整运行导出)包含拟合数据。原始 P0/P1 归档复算各得到 13 屏的 26 项拟合，冻结 P0 的 VM 和 DT 拟合逐项一致。[复算数据](../../../runs/vm-dt-physics/20261205/gaussian-profiles-verified/widths.csv) · [屏幕示例](../../../runs/vm-dt-physics/20261205/gaussian-profiles-verified/p0-prf08-view.png)。

2026-12-06，DT 可将 WATCH 粒子和对应屏幕的归档原图放到相同像素网格、ROI 和拟合规则下比较。PRF06–09 的已有 VM 原图与同次计算的 WATCH 逐像素核对后，8 项拟合 σ 逐项一致。另用 P0 粒子和合成原图演练回放，结果标明数据来源。已验证界面入口和 ZIP 重开。该结果检验图像处理流程，实机精度差值仍待同工况实测。[操作方法](../IMAGE_ARCHIVE_20261118.md#全线屏幕投影对照) · [验收结果](../../../runs/vm-dt-physics/20261206/profile-replay/acceptance.json)。

## 3. 多工况与留出流程

P0/P1 复验读取实际归档的输入卡、L01A 出口粒子、交接束流、SDDS、快照和 WATCH 输出。报告显示各工况入口/末端粒子数、参考动量、13 屏横纵 RMS 与参考残差。L01B +1% 是模型扰动，属于数值一致性和响应检查；它不是独立实机留出数据。

以下局部验证流程保留为历史能力，当前暂不执行；只有显式传入 `--include-local-validation` 才纳入报告。独立预测检验复用 [WP2-01 协议](../wp2_01/README.md)：7 个预注册标定点与 6 个留出点，按工况划分，同点重复帧留在同组。使用[已有分析命令](../wp2_01/OFFLINE_ANALYSIS.md)先生成冻结文件，再评估：

```bash
python scripts/analyze_wp2_01.py fit /path/protocol.json /path/calibration-only.json --output /path/frozen.json
python scripts/check_vm_dt_physics.py --include-local-validation \
  --protocol /path/protocol.json --manifest /path/full-sample-manifest.json \
  --frozen /path/frozen.json --output-dir runs/physics-validation/session-001
```

统一核验入口从不拟合；没有 `--frozen` 时只展示清单完整性，不读取留出观测做拟合。分析器继续拒绝跨组重复帧/图像数组、被修改的标定输入、协议或算法版本不匹配的冻结文件。对于代码升级导致的旧冻结失效，应保存旧文件；确认升级方案后只用原标定组生成新冻结，不根据留出表现调参。真实研究若据留出结果改变模型或处理规则，应另取新的独立验证工况。

当前全线数值复验入口：

```bash
python scripts/check_vm_dt_physics.py \
  --p0-run /path/to/p0-coupled-run \
  --p1-run /path/to/p1-coupled-run \
  --reference-dir /path/to/vm-same-working-point \
  --output-dir runs/physics-validation/session-002
```

默认报告不读取 WP2 协议或样本清单，局部验证和现场相位对齐在“本阶段暂不纳入”中列示：

```bash
python scripts/check_vm_dt_physics.py --output-dir runs/physics-validation/preflight-001
```

输出目录须为新目录，避免覆盖旧报告。输出 `report.json`、独立可打开的 `index.html`，以及数据齐备时的 SVG/PNG 图。HTML 分开展示数值回归、留出分析、物理证据状态，保留逐屏/逐点状态与待确认原因；无需网络或 GUI 服务。来源文件和分析实现有 SHA-256 记录。

退出码：`1` 为输入/校验/写入错误，`2` 为已输出报告但物理证据不足，`3` 为数值残差未通过。当前离线草案没有返回“物理验收成功”的路径。`audit_status=complete` 或 `analysis_status=complete` 仅表示计算完成。

## 4. 本轮证据

[当前范围报告](../../../runs/vm-dt-physics/20261205/nominal-no-offset/index.html) · [JSON](../../../runs/vm-dt-physics/20261205/nominal-no-offset/report.json)。忽略交接机械偏移，默认暂缓现场相位对齐及局部验证，诊断定义记录用户确认的高斯拟合 σ。

调整范围前的[历史离线报告](../../../runs/vm-dt-physics/20261205/verified/index.html) · [JSON](../../../runs/vm-dt-physics/20261205/verified/report.json) · [P0/P1 图](../../../runs/vm-dt-physics/20261205/verified/working-points.svg) · [合成留出图](../../../runs/vm-dt-physics/20261205/verified/holdout.svg)。以下留出结果为历史流程检查。`runs/` 为本地非源码产物，其他 checkout 需要另行提供。

- P0/P1 两份已有全线归档复验通过，分别核对 26 项屏幕 RMS；P1 参考动量相对 P0 增加约 0.51816236 MeV/c。原始粒子、输入卡和下游快照检查沿用既有验收器。本轮没有重跑 IMPACT-T 或 ELEGANT。
- 旧合成留出冻结因实现指纹不匹配而被拒绝。将既有示例复制到独立目录后，仅用 7 个标定点重新冻结，6 个留出点分析完成。数据来源明确保留 `synthetic`，物理状态仍为 `insufficient_evidence`。误差棒仅反映帧间重复性，部分 z 分数还考虑入口矩协方差，不含完整系统误差。
- 新核验器与既有 WP2 测试共 44 项、18 个子测试通过。覆盖错误漂移/参考、证据缺失或损坏、空清单、跨组泄漏、诊断定义和报告内容转义。图表已目视检查；HTML 的原生浏览器兼容仍需在实际桌面确认。

## 5. 下一步实际工作

当前已能查看模拟屏幕高斯拟合 σ。实机精度评估仍需核对现场 SIZE 发布端的观测处理与诊断位置。忽略交接机械偏移，保持 IMPACT-T 第 264 面、z = 9.2994809 m 和 0 mm 额外漂移。模拟与实机的相位对齐、QT02→PRF06 局部扫描及留出验证均暂缓。
