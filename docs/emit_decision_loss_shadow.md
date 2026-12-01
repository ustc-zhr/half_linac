# 发射度测量优化的决策损失旁路

在 **发射度测量优化 → InfoBAX** 勾选 **决策损失旁路**，并选择标定 JSON。该选项默认关闭。现有 InfoBAX 继续选择实际测量点、做全扫描验证和恢复。旁路读取已提交的观测，在独立 Linux 进程中计算，并把建议记录在运行目录。

## 首轮条件

- HALF，225 MeV，QL13 → PRF04，X 平面，单变量 SS01，7 个候选电流。
- 同一有序 15 点 K1 网格、光学投影、图像测量设置和 SS01 搜索区间。标定扫描和 InfoBAX 每点均为 4 帧。首轮关闭 ICT1 约束。
- 将主流程的观测预算配置到 B32。使用每端 3 个初始化 K1 点时，起始电流位于候选组内部需要 11 个主动点，位于任一端点需要 14 个。B 统计主流程提交到后验的不同查询，包含基线和初始化，排除最终全扫描验证。

## 独立标定

选一个位于搜索区间内的 SS01 电流，避开计划中的 7 个候选，使用同一测量设置扫完 15 个 K1 点。记录实际标定电流，保存该次扫描归档的 `scanResults.txt` 和元数据。数据文件为 60 行，三列依次是 K1、毫米单位的 σₓ 和 σᵧ。

标定输入 `manifest.json` 包含以下字段。

| 字段 | 内容 |
| --- | --- |
| `source_id`, `current_a` | 独立扫描归档标识、标定 SS01 电流（A） |
| `plane`, `variable` | `"x"`, `"SS01"` |
| `current_bounds_a`, `master_seed` | 两个搜索区间端点（A）、预先登记的整数种子 |
| `k1`, `projections` | 15 个 K1 和相同顺序的 15 行 `[R11, R12]` |
| `measurement_contract` | 相同工况的相机、采样、模型及设备配置 |

如有相同工况的 InfoBAX 检查点，可从 `infobax_workflow.json` 中的 `config` 取 `scan_values`、`projections`、`current_low`、`current_high`，并从 `json.loads(config["settings_json"])` 取 `measurement_contract`。另行从普通扫描归档整理时，以 `infobax_framework.measurement_contract()` 的字段为准，投影使用相同模型的 QL13 入口到 PRF04 出口截面，保留归档的测量与光学参数精度。

在本地 Linux 环境运行。研究工作树需要检出 `e59dc4844a141c934af112092ee0294bf0190bbf`，应用环境需要 NumPy、SciPy 和首次编译所用的 `g++`。

```bash
python scripts/run_emit_decision_loss_shadow.py calibrate \
  /path/to/pinned-research manifest.json /path/to/scanResults.txt calibration.json
```

脚本从独立扫描估计各 K1 的方差噪声和对数 Cholesky 先验中心，记录原始文件与清单的 SHA-256。运行时用实际七个候选电流在登记区间内的归一化坐标构造先验协方差，并校验工况、扫描几何和电流候选。原始观测的每点 SEM 随请求归档，旁路似然使用独立标定的噪声。更换光学或采集条件后需要匹配的新标定。

## 查看结果和恢复

- `decision_loss_shadow/profile.json` 保存本次标定，`status.json` 保存旁路进度。
- B28–B31 每步保存同一观测历史下的决策损失和最大预测方差（PV）查询。积分、低收益或不确定性触发研究护栏时仅记录 PV 查询及触发分支。
- B32 保存期望相对发射度损失最小的候选及其电流，包含候选损失和两组链的各自选择。输出没有下一测量点。
- `B28.json` 至 `B32.json` 记录输入摘要、种子、耗时和数值护栏。查询编号从零开始，`query_index = candidate_index * 15 + k1_index`。物理护栏拒绝、超时或进程异常时，该步记录原因。
- 每步运行完整的两组、共 8 条 NUTS 链，每条保留 32,000 个样本。运行期间依次处理已提交的前缀，主流程正常结束后也可继续收口。单步限时 300 秒。暂停时终止当前计算，恢复同一主运行时复用输入摘要匹配的已归档结果，并重算被暂停的步骤。停止或关闭窗口会终止计算。

这批记录反映原 InfoBAX 实际采到的历史，可用于观察建议差异、回退比例和计算延迟。验证真实发射度收益需要单独的在线比较实验。

## 离线复核

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  HALF_DECISION_LOSS_RESEARCH=/path/to/pinned-research \
  python -m unittest discover -s tests -p test_emit_decision_loss_shadow.py
```

冻结的 HALF Elegant 样例用于数值复核。GUI 测试使用模拟图像和 PV 调用，比较旁路开启前后的实际查询和复位序列。
