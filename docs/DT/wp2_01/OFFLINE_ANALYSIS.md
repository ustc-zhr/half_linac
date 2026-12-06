# WP2-01 离线盲验分析

分析器使用 [WP2-01 协议与样本清单](README.md)以及合成或已归档的 QT02 → PRF06 数据。标定和验证通过两次独立命令执行。运行需要仓库 Python 环境和 `jsonschema`。

需要同时查看 VM/DT 多工况回归、交接待核证据与诊断定义时，可使用[统一离线核验报告](../physics_validation/README.md)。该入口只调用冻结后的 evaluate，不隐式拟合或修改此协议。

```bash
python3 scripts/analyze_wp2_01.py fit <protocol.json> <sample-manifest.json> --output <frozen.json>
python3 scripts/analyze_wp2_01.py evaluate <protocol.json> <sample-manifest.json> \
  --frozen <frozen.json> --output <holdout-report.json>
python3 -m unittest discover -s tests -p 'test_wp2_01*.py'
```

先建立输出目录并选用新文件名。`fit` 写出入口矩、参数协方差、使用的标定样本及冻结哈希。`evaluate` 校验冻结哈希、协议、会话、相机证据和分析代码，再打开验证点归档。标定阶段可使用只有标定样本的清单，验证阶段使用含原标定条目和验证条目的清单。保留标定输出及其 `freeze_sha256` 供复核。验证证据不齐时返回 2，并在报告中保留各点状态和原因。契约或冻结校验错误返回 1。

## 归档文件

- 每点引用同一 Digital Shadow 运行目录的 `machine_snapshot.json`、`model_snapshot.json` 和 `result.json`，保留同目录的 `manifest.json` 和 `request.json`。分析器校验运行内文件 hashes、快照 ID 和哈希，以及模型请求边界，从 `transfer_matrices.PRF06` 读取传输矩阵。清单实际 K1 与 QT02 原始 `K1_total` 及模型 K1 必须一致。现有 [契约说明](README.md)描述文件引用和原始帧约定。
- `camera_evidence` 引用相机 JSON。该文件使用 `schema: half_wp2_01_camera_v1`、`screen: PRF06`、`algorithm: projection_rms_v1`，包含 `geometry`、`dark_frame` 和 `saturation_level`。`geometry` 含 `shape: [width, height]`、`pixel_width_mm`、`flip_y` 和 `roi: {x, y, width, height}`，ROI 坐标采用翻转后的显示方向。`dark_frame` 和可选的 `bad_pixel_mask` 使用与清单相同的 `{path, sha256}` 格式，指向原始方向的二维数组。坏点掩码用 1 标记坏点，可选 `psf_sigma_mm` 按 x/y 给出已归档的 PSF 宽度。引用路径均相对于样本清单目录。
- 协议 `entrance_moments_basis` 为 `independent_measurement` 时，`entrance_beam` 引用 `schema: half_wp2_01_entrance_beam_v1` 的 JSON，含 `basis: independent_measurement`、`reference_element: QT02`、`reference_edge: entrance`、`provenance` 和 `moments_si`。每个平面使用 `[⟨x²⟩, ⟨xx′⟩, ⟨x′²⟩]` 或 y 平面等价量，单位分别为 m²、m·rad、rad²。可通过 `parameter_covariance_si` 按平面给出 3×3 参数协方差。当前待确认的协议模板使用仅标定点拟合的离线分支。

## 方法与结果

- 按冻结暗场扣除、坏点遮蔽、方向和 ROI 计算 x/y 投影 RMS。对饱和、裁边、欠分辨率及缺少帧时间或曝光的图像保留拒绝原因。提供 PSF 宽度时在方差空间扣除。每点至少 8 帧有效、最多 10 帧。报告保留暗场扣除后负像素比例和帧对快照源时间的偏移。
- 使用 7 个标定点的均值与帧间标准误进行加权拟合，要求每平面的列归一化设计矩阵秩为 3、条件数不超过 100，且入口协方差正定。拟合后锁定相机输入、协议和实现。校验发现正式点之间复用相同帧或 QT02 读回时，拒绝相关输入。
- 全部 6 个独立验证点有效时，分别汇总两平面的残差、相对残差、RMSE 和偏差。部分不确定度由帧间重复性和入口矩协方差组成，报告据此给出部分 z 分数及覆盖率。响应方向按显著高于帧间重复性的相邻差分统计。两侧束宽最小值均落在内部网格点时，报告离散腰点位置差。
- 结果的 `physics_status` 为 `insufficient_evidence`。目前的草案尚缺已批准的能量来源、扫描包络及现场门控，也未覆盖相机和机器系统误差的传播、工作点稳定性及同束团同步验证。`analysis_status=complete` 表示离线计算完成。

## 真实图像证据门控

在每帧记录中用可选的 `capture_manifest` 引用原始 Digital Shadow Real 运行的 `manifest.json`，并保留同目录的 `machine_snapshot.json`、`image_index.json` 和 `real_capture_evidence.json`。每帧可以引用采集自身的运行。报告按帧、点位和会话给出 `image_evidence.status`，未验证帧附带具体原因。

- `verified` 要求原始归档标记为原生 Real 读取，且同一快照的 ID 和哈希在各文件间一致。分析器按 MachineProfile 核对 PRF06 图像来源、QT02 `K1_total` 和 PRF06 `exposure_time`，校验无告警的原始帧、文件与数组哈希、冻结几何、ROI 和暗场。
- 用协议 `site_thresholds` 中预先冻结的 `max_image_state_offset_s` 和 `qt02_readback_tolerance_m2` 核对帧与原始状态的时间和读回。曝光按秒记录，帧与曝光、K1 读回需有源时间和接收时间。当前协议保留这两项阈值待确认。既有归档缺少曝光读回时，证据状态为 `unverified`。
- 每个点位至少需要协议要求的有效帧数，且每个进入计算的帧都需通过归档校验，点位才能标记为 `verified`。会话状态覆盖所有参与拟合和独立验证的点位。文件封装变化后，数组哈希仍用于识别跨组复用。
- `image_evidence.status` 表示离线归档校验结果。报告同时列出 `physics_blockers`；当前草案的物理验收状态为 `insufficient_evidence`，`same_bunch_confirmed` 始终为 `false`。旧冻结文件绑定了旧分析实现，使用新版时请生成新的冻结文件和报告路径。

## 只读上下文字段预审

[上下文字段模板](context.template.json)复用现有机器快照的标量字段及原始归档格式。以下命令只从仓库 MachineProfile 解析候选地址，并以 JSON 输出待审清单。

```bash
python3 scripts/check_wp2_01_context.py
```

- 优先确认 PRF06 曝光值是否代表帧对应的实际生效值、原始 EGU 和源时间语义。确认 QT02 `K1_total` 的归一化强度与时间语义。现场确认后将配对窗口和读回容差记入新版协议的 `site_thresholds`。
- 每项保留逻辑通道、原始 PV、值、EGU、告警、质量、源时间、带时区的接收时间和原生计数。帧、曝光和强度记录使用原始归档的快照 ID、哈希和明细绑定。离线门控测试覆盖缺少曝光、曝光源时间过旧、QT02 漂移超限和漂移在容差内。
- 能量设定值和各段能量参考分别归档。QT02 入口动能的权威来源、单位和不确定度待确认。BPM 轨道和信号、ICT 电荷、corrector 电流读回及非扫描四极铁上下文保留为候选字段，现场确认原始单位和稳定性阈值后使用。
- PRF06 屏幕状态的只读反馈通道和插入状态编码留空。现有采集入口尚未启用这份候选清单。

## ELEGANT 灵敏度预演

第 6 项的[合成输入](examples/synthetic/sensitivity-input.json)使用独立的能量、入口二阶矩、K1 中心和半宽测试值。预演从协议读取 13 个预注册点，仅对新建目录中的 QT02 → PRF06 模型设置 K1。逐点留存 ELEGANT 输入和日志。

```bash
python3 scripts/preview_wp2_01_sensitivity.py \
  docs/DT/wp2_01/protocol.json docs/DT/wp2_01/examples/synthetic/sensitivity-input.json \
  --output-dir runs/wp2_01/sensitivity-preview
```

`report.json` 包含传输矩阵、两平面 RMS 及 K1 的有限差分灵敏度。设计矩阵使用 7 个标定点，按列归一化且不加权，条件数可与方案建议的 100 相比较。相机采用 MachineProfile 中待确认的 PRF06 像素几何。视场余量是指定合成质心到最近 ROI 边缘的距离减去指定倍数的预测 RMS，按这 13 个离散点计算。

这份报告的包络状态为 `pending_site_confirmation`。正式评估仍需确认入口能量、入口矩、获准的候选半宽、相机标定和允许的轨道范围。
