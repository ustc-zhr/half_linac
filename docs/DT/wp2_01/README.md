# WP2-01 离线数据契约

[验证方案](../WP2_01_REAL_ELEGANT_VALIDATION_PLAN.md)第 15 节第一项。`protocol.json` 是 `1.0.0-draft` 协议模板，范围为 QT02 入口到 PRF06。`scan.points` 预注册 7 个标定点和 6 个独立验证点。`u` 是精确分数，目标值定义为 `K0 + u × ΔKsafe`，单位 `1/m^2`。顺序由 `scan.execution_order` 另行确认。能量来源、入口矩来源、K0、扫描半宽和现场阈值的 `null` 表示待确认。

## 版本与样本身份

- `protocol_sha256` 是协议根对象去掉同名字段后，按 Python `json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)` 序列化为 UTF-8 得到的 SHA-256 小写十六进制值。协议包含版本字段，文件缩进和键顺序不影响哈希，数组顺序参与哈希。
- 样本清单同时记录 `protocol_version` 与 `protocol_sha256`，并把每条记录的 `point_id` 绑定到协议。每个正式点位对应一个 `sample_id`，重复帧放入同一样本的 `frames`。分组按协议中的点位 ID 决定，与样本顺序无关。
- 协议内容变更需要新版本和新哈希，原清单保留原协议身份。留存 pilot 和 K0 稳定性重复证据时，使用独立记录。

`sample-manifest.template.json` 是空样本清单模板。`examples/synthetic/sample-manifest.json` 演示标定点 C04 和验证点 V03 的 ID 关联及合成 K1 元数据。示例为不完整清单，原始证据字段留空，适用于契约验证。

## 离线检查

在具备 Python `jsonschema` 的环境中，从仓库根目录运行：

```bash
python3 scripts/check_wp2_01_contract.py \
  docs/DT/wp2_01/protocol.json docs/DT/wp2_01/examples/synthetic/sample-manifest.json
python3 -m unittest discover -s tests -p test_wp2_01_contract.py
```

检查器验证两个 JSON Schema、协议内容哈希、清单版本与哈希，以及样本 ID、点位和分组关系。证据文件在分析阶段读取并校验。

## 盲验分析器的归档输入

- 先验证 `protocol.json` 和会话的样本清单。分析器按协议点位 ID 选标定样本，冻结拟合结果后再读取独立验证样本的观测。
- 每点读取 `machine_snapshot`、`model_snapshot` 和 `model_result`，可引用现有 Digital Shadow 归档的 `machine_snapshot.json`、`model_snapshot.json` 和 `result.json`。用 QT02 的 `K1_total` 和 `transfer_matrices.PRF06` 对应同一工作点，保留目标 K1 和实际读回的区别。
- 读取 `frames[].raw_image` 所指的 PRF06 无损 `.npy` 或 `.npz` 原始数组，由每帧的源时间、接收时间、曝光和 `camera_evidence` 所指的像素标定、ROI、暗场、坏点、PSF 及算法版本获取 x/y 投影 RMS。整理既有归档时，用 `image_index.json` 将原始图像对象与快照配对，保留原质量、告警和几何证据。
- 入口束流选用独立证据时读取 `entrance_beam`，选用标定时从标定点拟合。归档引用的 `path` 相对于清单目录，`sha256` 校验文件原始字节。
