# 发射度应用实验归档

主程序将新实验保存在 `src/apps/emit_measure/runtime/<machine>/<backend>/runs/`。先核对机器和后端，例如 HALF 的 `real` 与 `vm` 分开存放。目录名采用本机时间，短标识或微秒用于区分同秒创建的记录。

| runs 下的目录 | 如何查找 |
|---|---|
| `quad_scan/` | 以日期、时间、扫描磁铁和观测屏定位。打开 `scanResults.txt` 回看扫描，Matching 导入 `metadata.json` |
| `multi_screen/` | 每次采集归档中的 `measurement.json` |
| `matching/` | 按起止元件、Standard 或 DualXY 查找，详见下文 |
| `optimization/` | 按优化窗口的选项卡进入下表对应的子目录 |

| 优化选项卡 | optimization 下的目录 | 归档入口 |
|---|---|---|
| Conventional | `conventional/` | RCDS 和 BO 使用 `optimization.json` |
| InfoBAX | `infobax/` | `infobax_workflow.json` |
| Continuous BAX | `continuous_bax/` | 实验目录含 `_bax_`，打开 `multipoint_experiment.json`。噪声采集目录含 `_noise_`，加载 `noise_calibration.json` |

`latest/` 仍位于后端目录下。各优化任务内部的扫描、帧、检查点和私有 `latest/` 保留原布局。独立命令行工具继续使用指定输出目录。Multi-Screen 手动导出默认从 `multi_screen/` 开始，仍可自行选择保存位置。

## 如何找回一轮匹配

以 `matching/20261222_091500_QT01-QT06_DualXY_ab12cd34/round_01_091500_1234abcd/` 为例，下表列出这一轮可能生成的文件。

| 文件 | 用途 |
|---|---|
| `summary.json` | 列出每次求解的记录 ID、目标、步长和 Bmag。用 `latest_matching` 找最近保存的建议，用 `applied_matching` 找执行成功且该轮尚未记录恢复的建议 |
| `matching_091520_123456.json` | 某一次建议。复测或首次 Tracking 验证可补充这份文件，重新求解另存 |
| `execution.json` | 本轮执行或恢复记录的副本 |
| `A_X.json`、`B_Y.json` | 双状态的测量输入。新扫描在摘要的 `scans` 下保留相对 `runs/` 的路径和可用的扫描 ID，原始图像保留在扫描目录 |
| `working_point.json`、`combined.json` | 双状态匹配起点与重建结果 |
| `comparison.json` | 本轮复测与上一轮建议的对比 |

在 **Matching → Load previous match…** 选择摘要，有已执行建议时优先打开它，否则打开最近保存的建议。仅采集或重建的轮次没有可加载的建议。也可直接打开任意 `matching_<时间>.json`。在当前会话点击 **Next round** 会建立下一轮。重新打开历史记录后续算会创建新会话，保留轮次编号和上轮记录 ID。

摘要只帮助选文件。继承工作点仍要通过执行记录、模型、通道和回读校验。完整执行日志位于 `matching/executions/<执行ID>/execution.json`，设备恢复仍使用后端目录的 `matching_execution_latest.json`。打开历史文件不会将它设为设备恢复来源。求解失败诊断和 VM 的 PRFD 试验分别位于 `matching/failures/`、`matching/prfd/`。

## 旧数据

文件选择窗口优先进入对应分类。优化子目录尚未建立时，程序会依次查找该选项卡原先的目录（分别为 `runs/optimization/`、`runs/infobax/`、`runs/multipoint/`）和 `runs/`。也可手动返回 `runs/` 直接选取旧记录。原有 `scan_*`、`multi_screen_*`、`optimization_*`、`infobax_*`、`multipoint_*` 目录无需移动。恢复已暂停的优化继续使用原任务目录。

旧匹配可打开 `matching_*/matching.json`，或 `dual_state_*/round_*/` 内的建议。若有多份建议，应选择 `result.record_id` 与同轮 `execution.json` 的 `record_id` 一致的文件。旧版 `matching_execution_<执行ID>/execution.json` 仍参与校验。请保留原文件及目录关系。
