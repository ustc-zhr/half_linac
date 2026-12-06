# VM / DT 共用跟踪与运行导出

2026-12-05，实施规划第二项。本次统一粒子模型的准备、ELEGANT 执行、绘图结果与归档导出。VM 保留工况提交、缓存和诊断发布；DT 保留快照采集、比较与 History。现有 PV 名称、诊断发布规则和实机访问入口未改变。

## 计算与结果接口

`src/shared/tracking/elegant.py` 提供 `BeamInput`、`prepare_tracking` 和 `execute_tracking`。VM 分阶段链的 ELEGANT 适配器和 DT 下游粒子模型调用相同代码，统一冻结束流验证、SDDS 转换、尾场/RPN 资源准备、输入文件生成、超时/取消和结果采集。IMPACT-T 两端继续共用已有 `run_preinjector`。传统 VM Generated/SDDS 路径保留 `./one` 启动约定，改用公共结果采集并保存运行文件。

共享服务只处理调用方已解析的模型输入，不读取实机 PV。目录由调用方独占，运行中不得复用；输入工况、入射束流和结果身份由 VM/DT 各自的事务与归档管理。公共准备过程会修改传入的运行状态，调用者须传私有状态副本。

新增 `tracking-view.json` 使用 `beam_tracking_result_v1`：

| 字段 | 内容与约定 |
| --- | --- |
| `elements` | 有序的元件出现位置，含索引、名称、类型、s、长度及模型参数；重复元件保持不同索引 |
| `curves` | 以物理量名称索引；`s` 单位 m，`x/y` 为数据序列，`unit` 为显示单位，可提供 `labels`；不可用时提供 `error` |
| `screens` | 按元件出现索引组织；含名称、s、x–y 计数直方图、范围、质心与 population RMS（mm） |
| `screens[*].projections` | `X phase space`：mm/mrad；`Y phase space`：mm/mrad；`Time–energy`：相对该屏粒子平均时间的 ps，以及电子动能 MeV |
| `profile_method`、`screens[*].beam_profiles` | 粒子横纵投影的拟合约定、分箱边界、计数、拟合曲线、σ 和中心（mm）、拟合残差与质量。失败的平面保存原因 |
| `stages` | 模型阶段名称及状态；VM 工况和发布结果仍以运行 `result.json`/`manifest.json` 为准 |

屏幕 x–y 图为 100×100 分箱，相空间为 64×64 分箱。图中值是宏粒子计数，不是相机标定强度；相机几何仍由诊断配置决定。时间—能量图使用 `0.51099895 * (sqrt(1 + p²) - 1)`，其中 SDDS `p` 为 βγ。时间居中仅用于显示，不修改跟踪时间基准。禁用、缺失或损坏输出保留原因，不补造零值。RMS、透过率及发射度的现有物理定义不变。

## 查看结果

VM 的 Screen 区域可选择屏幕、相空间和 **X profile / Y profile**。DT 打开粒子归档后，点击 **Beam evolution…** 可用相同组件查看投影计数和拟合曲线。图下同时列出 Gaussian σ 和粒子 RMS（mm）。拟合失败时保留计数和失败原因。窗口显示所选工况身份，旧版 tracking-view 可继续查看其中保存的投影。

旧 DT 归档继续通过原有预测、诊断表与详情查看，没有 `tracking-view.json` 时不提供该按钮。旧 VM 的仅绘图结果无法补回已经删除的原始跟踪文件；更新后重新运行即可生成完整归档。

解压后的 VM/DT 跟踪结果也可独立查看，无须 IOC 或模型程序：

```bash
source scripts/setup.sh
python scripts/repo_python.py -m half_linac.src.shared.tracking.view /path/to/package/run
```

## 完整运行导出

VM 底部及 DT 已显示归档的操作行提供 **Export run…**。后台线程生成 ZIP，不阻塞界面。导出当前显示的运行，包含该运行目录内的输入、快照、计算文件、原始输出、日志、结果、原始 manifest，以及所引用的上游运行和实测图像/背景对象。尚在运行的目录不可导出；失败、取消和仅准备完成的归档保留其真实状态。

ZIP 结构：

```text
run/                    当前运行，保留原始文件内容
  manifest.json
  tracking-view.json    新粒子跟踪归档具有此文件
  ...
dependencies/1/         VM 缓存阶段归档；按实际引用收集
images/<sha256>.npz     外部图像与背景对象，按内容去重
run-package.json        包内文件 SHA-256、字节数及外部资源位置映射
```

导出逐文件核对已有 manifest 校验值。文件缺失、变动或损坏会失败，已有目标 ZIP 保持不变。新包先写临时文件，完成后原子替换目标。原有 manifest、请求、图像索引保持原字节内容，包级映射提供迁移后的资源位置。解压后 DT 可直接打开 `run/`，图像对象从包内解析；迁移后的 VM 包也可再次导出。校验清单用于检测文件变化，不是数字签名。

命令行入口：

```bash
source scripts/setup.sh
python scripts/repo_python.py -m half_linac.src.shared.tracking.archive export /path/to/run /path/to/run.zip
python scripts/repo_python.py -m half_linac.src.shared.tracking.archive verify /path/to/extracted-package
```

包保存模型数据和可用的引擎/实现指纹；IMPACT-T 原运行内已经保存的 `ImpactTexe` 随运行目录一起导出，不额外收集外部 ELEGANT 安装和系统动态库。查看结果不需要求解器；重新计算仍需要匹配的软件环境和资源路径（包括 IMPACT-T 请求中的 benchmark/library 目录）。当前未提供自动重映射所有模型资源并提交任务的通用一键重放。传统 VM 原始文件中的路径不重写，`file-locations.json` 记录外部输入的归档位置与本次刷新文件，迁移后手动执行旧 deck 前需要按该表配置路径。独立图像库中对象若已丢失，不能用截图替代完整导出。

VM 新运行保存在运行 JSON 同目录的 `.vm-workbench/runs/<UUID>/`；上游在 `.vm-workbench/tracking/jobs/`。缓存记录保存每一段目录和 manifest 哈希，导出时收齐链上各段。新束流仍只在当前输入核对及诊断发布成功后激活；未发布的计算标记为 `computed`，不冒充当前成功运行。失败/取消计算留有归档状态。当前不自动清理运行目录，连续调参会累计原始文件；删除历史目录前应导出所需结果，并保留当前 active/cache 引用的上游目录。可配置保留策略与历史索引仍是后续工作。

## 扩展到其他软件

模型链继续按 `kind` 动态加载适配器，接口见 [Adding an engine](../vm_workbench.md#adding-an-engine)。新软件负责将原生结果转为共享观察结构，并明确无法提供的量；界面和 ZIP 导出不添加软件名称分支。入口/出口仍用 `BeamState6D` 的平面、坐标、时钟、表示及电荷约定检查。中间阶段保留束流与运行文件，末端提供诊断和绘图结果。

本次没有把局部二阶矩比较、粒子跟踪、实机采集调度强行合为一种任务。后续用局部 Cheetah 的实际矩阵、RMS、梯度和延迟验证接口；物理基准、诊断可比性及留出验证独立推进。

## 验证记录

本地验收摘要见 [acceptance.json](../../runs/vm-dt-review/20261205-p1/acceptance.json)，界面见 [VM 相空间](../../runs/vm-dt-review/20261205-p1/vm.png)、[DT 归档入口](../../runs/vm-dt-review/20261205-p1/dt.png)及[共享结果窗口](../../runs/vm-dt-review/20261205-p1/evolution.png)。这些 `runs/` 文件属于本地运行产物，跨 checkout 使用时须另行提供。

- 同一冻结 P0 入口与 VM 快照经真实 ELEGANT 分别进入 VM、DT：13 个屏幕的 26 项 RMS，以及三类相空间投影逐项相同。对冻结屏幕参考的最大 RMS 残差为 2.22×10⁻¹⁶ mm。
- 私有 loopback IOC 验证最新工况、取消、缓存修复、路由切换、重启、诊断发布、完整 ZIP 与校验；未连接实机。本轮复用已有 IMPACT-T P0 粒子，未重跑上游完整约 49 分钟计算。
- 定向回归覆盖结果单位与分箱、包迁移及再次导出、损坏/缺失检测、原目标文件保护、DT 历史兼容与共享查看器。扩大回归 271 项通过、17 项按条件跳过。
- 最终布局和元数据调整后复测 70 项通过，最终隔离原生回归 1 项通过；已有真实 IMPACT-T 上游完整归档另行导出并逐文件校验。
- 静态检查通过；VM/DT 的 1366×768、1920×1080、100%/125%/150% 离屏布局均检查，并查看了真实 P0 曲线与投影。原生桌面交互仍应在操作员使用中确认。

上述一致性验证说明共享路径没有改变该冻结算例的数值结果，独立物理准确性仍以交接基准及多工况测量验证为准。
