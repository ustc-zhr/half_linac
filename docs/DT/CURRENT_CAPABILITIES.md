# VM 与 Digital Shadow 当前能力

更新于 2026-12-05。本页用于选择当前可用入口与核对验收范围，后续方向见[实施规划](VM_DT_REVIEW_20261205.md#7-分阶段推进与交付)。

| 能力 | 使用入口 | 当前范围与证据 |
| --- | --- | --- |
| 虚拟机器与诊断 | Control Room → VM，先启动 softIOC，再启动 VM Runtime | HALF/IRFEL，设备设置、束线选择、沿程曲线、屏幕图像和磁铁基线。[操作说明](../vm_workbench.md) |
| 上下游分阶段跟踪 | HALF VM → ALL_MAIN → Beam Source → IMPACT-T → ELEGANT | 手动枪压与五路电流，P0 默认，缓存、取消、换束及重启恢复。完整 P0 13 屏 26 项 RMS 验收通过。[报告](../../runs/vm-tracking/half-p0-c075be3b/acceptance.json) |
| 局部光学比较 | Digital Shadow → Offline snapshot replay / VM capture | 横向二阶矩传播，支持定义兼容的标量和图像 ROI RMS 比较，保存输入与结果。[接口与范围](MODEL_PIPELINE_CONTRACT_DRAFT.md) |
| 离线粒子模型 | Digital Shadow → Offline particle model | Pre-injector、Downstream、Coupled，支持六维归档与模型资源，输出交接束流或屏幕预测。[物理交接与验收](IMPACT_ELEGANT_DIGITAL_SHADOW_HANDOFF_20261119.md) |
| 下游 Follow | Digital Shadow 粒子模型的 Capture / Follow 操作 | 使用冻结束流跟随新下游工况，记录采集、计算和跳过工况。隔离 VM 验收见[交接记录](IMPACT_ELEGANT_DIGITAL_SHADOW_HANDOFF_20261119.md) |
| 局部 what-if | Digital Shadow → Offline what-if · QT02 → PRF08 | 使用已有冻结拟合，比较当前与候选 QT02 强度。适用范围由该拟合与局部模型决定。[实现](../../src/shared/digital_shadow/what_if.py) |
| 真实机器采集 | Digital Shadow 中显式标记 Real 的操作 | 采集与模型输入映射有各自范围，现场读回、物理精度和部署验收须按具体工况核对。[全线采集规划与记录](DIGITAL_SHADOW_V1_REAL_FOLLOW.md) |
| 第三方模型扩展 | 机器配置的 tracking_chain 与适配器 | 单段、替换两端和三段组合已做接口测试。Cheetah 和上游代理模型处于后续规划。[扩展接口](../vm_workbench.md#adding-an-engine) |
| 共享跟踪结果 | VM 屏幕投影选择；DT → Beam evolution… | 共用曲线、屏幕及三类相空间绘图。新粒子归档具有阶段摘要与 `tracking-view.json`；旧归档保留原有查看方式。[接口说明](SHARED_TRACKING_RUNTIME.md) |
| 完整运行导出 | VM / DT → Export run… | ZIP 包含运行文件、上游阶段、外部图像及校验清单，支持迁移后查看。旧 VM 仅绘图结果需重新运行生成完整目录。[导出与验证](SHARED_TRACKING_RUNTIME.md#完整运行导出) |
| 物理验证证据核验 | `scripts/check_vm_dt_physics.py` | 汇总 P0/P1 原始归档复验、交接待核证据、诊断定义及 WP2 留出分析；生成离线 HTML、JSON 与科学图表。现场物理精度仍待独立证据。[核验说明](physics_validation/README.md) |

## 操作时如何辨认工况

VM 顶部常驻 **Active beam** 和 **Upstream job**。前者描述当前使用的束流，后者显示提交的工况及计算进度、失败或取消状态。切换到其他配置页仍可查看并取消待算任务。下方 **Latest Result / Out of Date / Last Successful Result** 表明显示结果相对当前 VM 设置的状态。

在 Beam Source 选择分阶段跟踪后，**Model resource directories** 展开模型路径。首次缺少路径时自动展开。**Custom working point** 展开枪压和电流输入，关闭时使用模型默认值。修改输入保存为本地草稿，点击固定在页底的 **Compute upstream** 提交。上游计算期间，已有束流继续支持下游计算，新束流通过下游计算与诊断发布后激活。

Digital Shadow 左侧 **Draft for next run** 是下一次运行的输入。右侧 **Displayed run** 显示当前归档身份，附记录时间和可用的快照 ID。改变左侧模式或参数时，右侧归档保留自己的身份。点击 **Load displayed inputs as draft** 可以把归档输入用于下一次计算，历史页同样提供输入恢复。

## 物理验证范围

当前按用户说明忽略交接机械偏移，暂缓模拟与实机的相位对齐及局部验证。PRF06–PRF09 的实测屏幕束宽均按高斯拟合 σ 记录。VM 与 DT 粒子结果提供横纵投影的高斯拟合 σ 和粒子 RMS，拟合曲线、窗口和质量随运行导出。现场 SIZE 的预处理仍待核实，详见[诊断定义](physics_validation/README.md#2-诊断定义)。

完整 P0 名义交接使用 IMPACT-T 第 264 面、9.2994809 m 到 ELEGANT `C#1 entrance`，额外漂移 0 mm。保持当前输出面，不应用历史 +0.7 mm 估算；该机械偏移及末端场图与法兰的对应不作为当前待完成项。数值验收报告支持计算链与冻结基准的一致性，实机预测误差由独立测量确定。

诊断比较保留宽度定义、单位、采集时间和质量。Gaussian σ、未知算法宽度与 ROI RMS 的可比性按原有检查判定。全线快照的模型参数覆盖范围、设计值和冻结入口假设应结合各次归档核对。

第三项已完成离线核验入口与证据清单：P0/P1 数值回归通过；既有 WP2 合成示例按 7 点标定、6 点留出复验，数据来源保留 synthetic，不能作为实机精度结论。当前清单保留诊断测量面及标定待核定，机械偏移、末端场图与法兰对应、实机 RF 对齐及局部验证列为本阶段不纳入，详见[当前报告与待补证据](physics_validation/README.md)。

## 验证与历史资料

界面变更使用离屏 VM/DT 测试，覆盖草稿与归档身份、资源设置、取消入口和窗口布局。静态检查使用 `bash scripts/check.sh`。运行测试应通过 `scripts/repo_python.py` 绑定当前 checkout，避免同级工作区的同名包影响导入。

2026-12-05 第一项实施验证通过 55 项定向测试及 HALF/IRFEL 两个 VM GUI smoke。VM 与 DT 均检查了 1366×768、1920×1080 和 100%/125%/150% 缩放，共 12 组离屏布局。桌面原生显示及操作员任务计时仍需在实际使用中确认。

第二项的共享计算、结果、绘图与导出已交付；同一冻结 P0 的 VM/DT 13 屏 RMS 和相空间输出一致，扩大回归 271 项通过、17 项按条件跳过，另通过真实 ELEGANT 与隔离 IOC 回归。运行目录当前保留所有计算，上游缓存按引用进入导出包；磁盘保留策略尚未自动化。详见[实现与验证记录](SHARED_TRACKING_RUNTIME.md)。

当前审查见 [2026-12-05 报告](VM_DT_REVIEW_20261205.md)。[2026-11-18 交接](NEXT_SESSION_HANDOFF.md) 保留当时的设计与待办，后续已实现能力以本页及对应验收记录为准。`runs/` 中验收文件属于本地运行产物，在其他 checkout 使用时需要同时提供相应归档。
