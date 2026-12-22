# 四极铁移动策略

离线任务和 Online EPICS 均默认关闭移动策略。启用后，一次成功的批量评价内每个候选行评价一次，重复点保留。优化器按原始行号收到目标值、约束和状态，移动日志与 GUI 实时显示按实际访问顺序记录。

## GOTAcc 1.5.0 使用说明（研究阶段 V2.1）

### 选择模式

离线任务在 **Offline Setup → Movement policy** 打开配置窗口，按启用的变量名匹配，点击 **Save** 保存。

在线任务在 **Machine Setup → Policies → Movement Policy** 直接编辑表格。

1. 在 **PV Mapping** 配置设定 PV。若使用 Delta Link，先在 **Policies → Write Policy** 配置从轴。**Run Safeguards** 控制写后回读确认，移动策略页显示当前开关状态。
2. 选择模式并按设定 PV 核对各轴参数，包括 Delta Link 的所有从轴。点击 **Apply** 将配置应用到当前任务，或点击 **Revert** 放弃本页未应用的编辑。选择 **Off** 并点击 **Apply** 可清除策略。以上操作不会写入 PV。
3. 在 Machine Setup 顶部摘要确认已应用的模式。未应用的编辑需要先处理，才能通过校验、启动、保存项目或导出配置。使用 **Save Project** 将任务保存到磁盘。旧项目中保存的在线预览配置通过校验和启动确认后会生效。

若设定 PV 有新增、移除或改名，编辑器会列出变化及被移除轴的旧参数。同名 PV 保留设置，改名按移除旧 PV 和新增 PV 处理。新 PV 默认不设步长阈值。核对表格并勾选确认后才能应用。再次编辑参数或切换模式需重新确认。仅调整行顺序无需确认。**Revert** 不会撤销其他页面的 PV 映射变更。

| 目的 | 模式 | 需要核对的参数 |
|---|---|---|
| 保留原流程，不增加移动读取或日志 | Off | 清除移动配置。老项目未配置时默认使用此模式 |
| 先记录原序行程和换向 | Monitor | Alert step 只统计超限次数，不能拦截移动 |
| 尝试缩短可交换批次的行程 | Distance | Scale 为正归一化分母。Max step 留空表示不额外限步 |
| 在行程预算内减少换向和逆偏好步 | Direction | 至少一轴选 up 或 down。相对 Distance 的行程最多增加 5%，且不超过原序 |

Distance 和 Direction 要求原序满足全部步长上限，保留每批末点。在线重排支持 ConsMGGPO（多目标约束）和 ConsMGGPO-SO（单目标约束）。在线启用任一策略时使用独立轴或 Delta Link，关闭自动最优点写回。Equal 联动保持 Off。详见下方 [Online EPICS 配置](#v20-c-online-epics)。

电流设定任务直接用 A 表示轴值、Scale、Max step 和 Deadband，无需 K1。方向按有符号设定值增减判断。下一批起点与上批末点之差在死区内时保留该轴方向历史，超出时只清除该轴历史。死区不改变步长或回读容差。写后回读确认可独立关闭，移动策略仍会读取设定值。日志中的 `source=setpoint` 不能证明实际电流到位。

### 保存与核对

1. 使用 **Save Project** 保存可继续编辑的 JSON。使用 **Export TaskConfig** 导出运行配置。运行归档的 `task_config.yaml` 与预览使用相同的转换规则，输出路径指向归档目录。重用前请另设输出路径，避免覆盖旧结果。
2. 安装 `yaml` 可选依赖后，可用 `load_task_config` 加载导出的 YAML。离线内置函数通过 `callable_path` 和 `callable_kwargs` 保存目标数和方向。旧版导出若已丢失函数参数，需从原项目重新导出。**命令行运行在线配置会绕过 Studio 确认框，`--dump-config` 打印后仍会执行任务。**
3. 核对 `movement.jsonl` 的批次计划和实际访问记录。用 `batch` 和批内原始行号 `row` 对应优化历史，`visit` 表示访问次序。重排后不要按文件行号直接拼接采样记录和优化历史。
4. 正常结束且关闭自动写回时保留最后位置。Stop 保持当前位置，Abort & Restore 请求恢复初值。手动操作和恢复沿用原流程，均不套用优化步长检查。

仓库根目录运行 `PYTHONPATH=src python examples/demo_movement.py` 即可离线验算。以下按研究阶段保留验证记录，V2.0-C 之前的在线入口限制仅适用于相应阶段。模拟结果不能作为真机运行许可。

## V2.1-B　ConsMGGPO-SO 在线重排

Studio 中选择 **Online EPICS → Single Objective → ConsMGGPO-SO**，配置目标、至少一项输出约束及对应 PV，再到 **Machine Setup → Policies → Movement Policy** 选择并应用移动策略。脚本配置使用 `consmggpo_so`、`combine_mode="weighted_sum"` 和 `runtime.set_best=False`。移动参数与多目标 ConsMGGPO 相同。默认 Off，切换算法不会自动启用重排。

Studio 按访问顺序更新当前可行最优点。若多个可行点得分相同，优先选择批次更早、同批原始行号更小的点，与优化器一致。没有可行点时，优化器返回总约束违反量最小的候选点，Studio 的可行最优点仍为空。

[单目标联调测试](../tests/test_movement_consmggpo_so.py) 使用真实优化器和内存 EPICS。固定算例包含两个独立轴、一个 Delta Link 从轴、一个最小化目标及两个约束。分别核对 Studio Worker、导出 YAML 的脚本运行与 Off 对照。另测无独立回读的三个独立轴、并列最优、全不可行、停止及异常恢复。[离屏 Studio 测试](../tests/test_movement_v20e.py) 在工作线程完成优化后重新加载归档，核对最优点及 Set Best 按钮状态。未连接真机。

## V2.1-A　评价能力与兼容性

[算法能力表](../src/gotacc/interfaces/optimizer_capabilities.py) 按优化器实际提交给评价接口的方式区分逐点与可交换批次。离线重排要求可交换批次，在线重排还要求显式开启该算法的在线支持。Off 和 Monitor 沿用原有顺序。脚本在 Off 下直接调用 EPICS 单点接口，不能自动拆分整批输入。需要按原序逐点评价批次时，可在满足在线配置要求后使用 Monitor。

## V2.0-E　Studio 线程与异步诊断

**写后回读确认无法证明诊断数据属于当前候选点。** 负对照中，三个电流回读全部符合容差，设备仍返回上一帧的两个目标和两个约束。程序接受了这些数值。行号回填只能确保每次评价的结果返回对应候选行，无法从数值判断帧的新旧。此次未增加帧号或时间戳检查，也未改变底层 EPICS 写入与采样流程。

### 控制行为

- Studio 通过 `RunSession` 在独立 `QThread` 运行优化器。现有界面提供 Stop 和 Abort & Restore。暂停与继续使用 `RunSession.request_pause()` 和 `request_resume()`，本次没有新增按钮。
- Worker 在规划下一批前和进入单点评价前检查请求。处于暂停时显示 Paused，保留活动任务的手动写入限制，继续、停止或中止均可唤醒 Worker。已开始的通信和模型拟合仍需等待其返回，不能保证请求立即生效。
- 本次环境中，首次在工作线程加载 PyTorch 2.12.0 后，线程退出时曾在 PyTorch 清理线程局部对象的过程中崩溃。Studio 改在创建工作线程前加载 PyTorch，首次启动可能增加等待时间。RCDS 保持原有轻量加载方式。
- 多目标实时历史保留完整目标向量。每条评价的累计可行率按访问顺序计算，分母是截至当前已完成的点数。旧归档不会自动改写。

### 模拟联调结果

[14 项专项测试](../tests/test_movement_v20e.py) 使用离屏 Studio 主窗口、真实工作线程和独立的内存设备线程。模拟设备延迟提供回读与诊断，在指定评价点等待测试放行。阻塞期间检查主线程定时器持续运行、运行按钮状态以及停止和恢复操作。测试替换了通信接口及人工授权，未连接 IOC 或真机。

| 情形 | 观测结果 |
|---|---|
| Direction 第 8 点暂停再继续，写后确认分别关闭和开启 | 暂停期间没有下一批计划。两组均完成 16 点，各有 10 个可行点，累计可行率为 62.5% |
| 诊断等待中 Stop 或 Abort & Restore | 当前评价结束后停止。Stop 保持最后位置，中止请求一次恢复。Distance 第 16 点中止也恢复初值 |
| 暂停时停止、中止或关闭窗口 | 可退出暂停。确认关闭后等待恢复完成，恢复失败时保留窗口并提示 |
| 从轴回读冻结或诊断超时 | 首点未记为成功，模拟设备恢复初值 |
| 数值有效的旧诊断帧 | 写后确认通过，旧帧仍被采纳。此项用于复现上述限制 |

暂停再继续的两组运行使用与 [V2.0-C 内存实验](../experiments/movement_v20c/README.md) 一致的自动参考点。逐行核验候选、联动值、目标、约束和可行性，另与上版留档比对采样、优化历史、Pareto 和超体积文件，8 对文件逐字节一致。此算例的两个最小化目标转成负分数后，Studio 默认参考点 `[0, 0]` 会得到全零超体积。联调任务显式将 JSON 参数 `ref_point` 设为 `null`，保留 Studio 默认值。

在仓库根目录用新的 Python 进程复现，以覆盖 PyTorch 首次加载及退出。

```bash
QT_QPA_PLATFORM=offscreen PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_movement_v20e.py
```

## V2.0-D　兼容性与恢复审查

**手动操作和恢复不执行移动策略的步长检查，也不执行优化评价的写后回读确认。** 在线动作前的只读预检检查通道能否读取。即使预检成功，也无法据此判断写入是否成功或电源是否到位。

| 操作 | 处理方式 |
|---|---|
| 优化评价 | 按下节所选模式规划和记录，按 `readback_check` 决定是否在采样前检查回读 |
| Stop | 在评价之间停止，保留最后位置，已收到请求时不会为下一批读取规划起点 |
| Abort & Restore | 沿用运行初值和联动基准请求恢复。恢复抛出异常时显示 Restore Failed，不自动重试 |
| Restore Initial、Set Best、Set Selected Evaluation、Set Pareto Point | 核对运行快照与当前配置，预检后单独确认具体值。取消不会写入，确认写入不计入优化移动日志 |

**旧任务与确认框**

- 没有移动配置的任务仍使用原 EPICS 后端。Off 启动确认框补列 Delta Link 和 Equal 从轴，并按独立变量顺序显示主轴初值。Equal 的目标值跟随源轴，不使用单独的从轴回读确认。
- 保存过的在线预览配置仍需经过任务校验、只读预检和启动授权。旧的 `original`、`distance`、`direction` 不支持在线执行，须在编辑器中选择 Off 或受支持的模式。
- 归档结果沿用已有写回限制。Delta Link 需要保存的联动基准与当前规则匹配。选择重排后的历史评价时按该次归档的完整变量值写回，不能把访问序号当作优化器原始行号。

[专项测试](../tests/test_movement_v20d.py) 使用内存 EPICS、真实 ConsMGGPO 和离屏 Qt 窗口。第 8 点和第 16 点分别模拟批末和优化结束前收到的停止请求。Worker 在下一批规划前及优化器返回时检查请求，延迟到达的 Running 消息不会覆盖停止或恢复状态。按停止流程退出时，即使已完成最后一点评价，也不会再执行正常完成阶段的历史导出和 Pareto 汇总。

本次另复跑了 [V2.0-C 内存实验](../experiments/movement_v20c/README.md) 的 14 组正常优化，共 224 次评价。逐组核对 `visits.dat`、`machine.opt`、`history.dat`、`history_pareto.dat` 和 `history_hypervolume.dat`，70 对文件均与改动前逐字节一致。

在仓库根目录执行 `PYTHONPATH=src QT_QPA_PLATFORM=offscreen python -m pytest -q tests/test_movement_v20d.py`。测试同步运行 Worker，未覆盖真实线程调度、通信延迟、部分写入或真机恢复效果。

## V2.0-C　Online EPICS

Studio 入口为 **Online EPICS → Machine Setup → Policies → Movement Policy**。启动确认框列出模式、设定通道、联动从轴和步长。**旧版保存的在线预览配置在通过校验后也会生效**，运行前请复核，或选择 Off 并应用以清除配置。下文 V2.0-A、B 和 V1 的限制仅描述相应版本。

| 模式 | 在线适用范围 | 行为 |
|---|---|---|
| Off | 原有任务 | 省略 `movement_policy`，不增加读取和移动日志 |
| Monitor | 原有受支持的优化器 | 保留原序，Alert step 超限计数，仍继续评价 |
| Distance | ConsMGGPO、ConsMGGPO-SO（V2.1-B 起） | 批内缩短归一化行程，保留原末行 |
| Direction | ConsMGGPO、ConsMGGPO-SO（V2.1-B 起） | 在 Distance 的逐轴峰值和行程预算内减少换向及逆偏好步，保留原末行 |

非 Off 只支持独立轴和 `delta_link`。每个轴以**设定 PV 名**为键，包含所有从轴。Equal 联动、V1 的可变末点模式及自动写回最优点均不支持。若访问先后具有实验意义，请使用 Off 或 Monitor。

脚本通过 `task_config()` 指定 `RuntimeConfig(set_best=False)`，Studio 已设置此项。多目标任务使用 `combine_mode="vector"`。以下是两个独立电流轴在 `BackendConfig(type="epics", ...)` 的 `kwargs` 中使用的配置片段。示例仅描述策略。

```python
movement_policy = {
    "order": "fixed_direction",
    "axes": {
        "Q1:I:SET": {"scale": 1.0, "direction": "up"},
        "Q2:I:SET": {"scale": 1.0, "direction": "either"},
    },
}
```

- 规划、方向判定和统计使用设定值。电流任务用 A，无需转换成 K1。每批开始、每次单点评价前后各读取一次全部设定 PV。三批共 16 点时增加 35 次批量读取，无额外调节指令。关闭写后确认仍需这些读取。
- 写后确认沿用 `readback_check`。开启时每个轴都要有独立回读通道，`readback_tol` 为有限非负标量或按独立轴设置的容差向量。从轴可单独设置容差。关闭时允许缺少独立回读，原有初值快照和联动基准仍需读取，未配置回读时沿用设定 PV。
- Distance 和 Direction 在规划及逐点评价时检查 `max_step`，留空不增加限制。检查只覆盖优化评价，手动操作和恢复仍走原流程。第一次移动尝试前因规划或读取失败退出时，不自动写回初值。已有尝试后按运行配置处理异常恢复。GUI Stop 保持最后位置，Abort & Restore 请求恢复。
- 移动日志的 `source` 为 `setpoint`。Studio 归档运行保存为 `movement.jsonl`，未归档时使用 `save/<任务名>.movement.jsonl`。脚本可设置 `movement_log`，默认将采样日志的后缀替换为 `.movement.jsonl`。

[模拟验证结果和复现方法](../experiments/movement_v20c/README.md) 覆盖脚本和 GUI Worker。设定值记录不能证明实际电流到位或磁滞减小。尚未连接真机验证。

### 移动日志与其他输出文件

在线和离线任务启用移动策略后，`movement_log` 必须与 EPICS 采样日志、已启用的历史文件和收敛图分开。历史文件还包括优化器生成的附加文件。例如，ConsMGGPO-SO 保存 `history.dat` 时还会生成 `history_best.dat` 和 `history_meta.txt`，这三个文件都不能用作移动日志。

启动时会检查解析后的路径和指向同一文件的链接。一个输出文件的路径也不能用作另一个输出文件的父目录。若有冲突，程序在创建后端前报错并指出冲突路径。请更改其中一个路径后重试。脚本自动生成的历史文件名和收敛图文件名使用任务启动时的时间戳。仅在屏幕显示的收敛图不占用文件路径。此检查只比较同一任务的输出，不会锁定其他任务使用的文件。

## 先在离线环境验算

在仓库根目录执行。示例和测试均不需要 EPICS 连接。

```bash
PYTHONPATH=src python examples/demo_movement.py
PYTHONPATH=src python -m pytest -q tests/test_movement.py tests/test_movement_consmggpo.py
```

示例首先用 V1 的可变末点策略从 0 出发，优化器给出 [3, 1, 2]，单步上限为 1。电源访问 [1, 2, 3]，返回的第一列目标值仍是 [3, 1, 2]。随后比较 1,000 批、每批 16 个拉丁超立方样本的行程和换向统计。各批独立从中心出发。该演示未包含磁滞模型、束流或电源动态。

## V2.0-B 统一调度联调

[联调说明和结果](../experiments/movement_v20b/README.md) 覆盖脚本和 GUI Worker、内存 EPICS 和隔离的 HALF VM、四种移动模式及两档写后确认。实验通过离线任务注入模拟设备，实际执行 V2.0-A 的批次调度、逐点评价和异常恢复。

默认运行 `PYTHONPATH=src python -m experiments.movement_v20b.verify` 只使用内存设备。HALF VM 联调需按实验说明单独启动。两种测试均不启用在线移动策略。

## V2.0-A 批次调度

此阶段仅在显式配置移动策略的离线任务中启用统一调度。已有配置无需迁移。GUI 仍将 Online EPICS 移动策略限制为预览，后端工厂在加载 EPICS 通信前拒绝带移动策略的在线任务。

| 入口 | Off 或未配置 | 启用离线移动策略 |
|---|---|---|
| Python `run_task` | 保留原始函数调用，向量化函数仍收到整批输入 | 通过 `MovementSession.bind` 调用单点评价 |
| GUI `EngineWorker` | 沿用逐点执行和结果拼接 | 使用同一调度入口，每次访问仍检查暂停、停止并发送实时结果 |

两条入口共用目标与约束评价函数的选择逻辑。单个向量直接评价，二维矩阵每批只规划一次。执行前核对访问行号为完整的整数排列。实际访问顺序用于移动日志和实时显示，优化器按原始候选行号收到结果。批次中的重复点仍有各自的行号。

如果首批在进入单点评价前因移动规则被拒绝，且本次运行尚无移动尝试，两条入口都会报告错误并跳过自动恢复。已开始移动后采样失败或后续批次被拒绝，仍遵守原有的异常恢复设置。GUI 的 Stop 不恢复，Abort & Restore 仍请求恢复。调度器不会重试失败的批次。

本次没有改变 Off 模式下脚本直接调用 EPICS 单点后端的行为，不能据此认为它已支持向量化优化器整批输入。Equal 联动仍沿用原有的恢复方式。模拟 EPICS 的读写次数及候选行号通过内存设备核验。

## V1.6 模式与回读确认

Studio 中选择 **Offline → Offline Setup → Movement policy**。使用变量表的名称和顺序，禁用变量不参与规划。更名或调整启用项后需重新核对轴配置。

| 模式 | `movement_policy.order` | 离线行为 |
|---|---|---|
| Off | 省略 `movement_policy` | 保留原有评价方式，不创建移动日志 |
| Monitor | `monitor` | 保持原序，仅统计移动。Alert step 超限累计到 `over_limit`，不阻止评价 |
| Distance | `fixed_distance` | 使用 V1.3 严格模式，保留原末行并限制各轴峰值，缩短归一化行程 |
| Direction | `fixed_direction` | 使用 V1.4 的 `axis_5`，在 Distance 的逐轴峰值内减少换向和逆偏好步，至少一轴指定 up 或 down |

离线 Distance、Direction 仅适用于提交可交换矩阵的 ConsMGGPO、ConsMGGPO-SO、MGGPO、MOPSO 和 NSGA-II。逐点反馈任务可以使用 Monitor。程序不会合并批次、预取下一轮候选点或改变参数值。若扫描顺序有物理含义，应保持原顺序。

- 规划和统计使用设定值。电流任务的初值和候选点均用 A，无需 K1 回读。Scale 是正归一化分母，归一化行程按每步各轴绝对变化量除以各自 Scale 后求和。up 和 down 表示有符号设定值增加和减少，either 无偏好。Deadband 只影响方向判定和历史连续性，不放宽步长及回读容差。
- Distance 和 Direction 的 Max step 为正上限，留空不设额外限制。两者均要求原序可行，原序超限时在第一行评价前拒绝整批。Direction 允许单批归一化行程相对 Distance 最多增加 5%，仍不超过原序。每批末点相同且模拟精确到位时，逐轴比较截至每批结束的累计换向和逆偏好次数。失败或独立单点调用后重新建立规划方向历史。
- 预览中的回读确认沿用原开关。关闭后可在没有独立回读通道时配置移动策略。开启后预览要求独立回读通道及容差。原 EPICS 后端在写入并等待后按开关执行一次偏差检查，超差则中止该次采样。关闭写后确认不会取消初始化快照或联动基准读取。移动行程不代表实际电源轨迹。
- 已保存的 V1 配置 `original`、`distance`、`direction` 保持原语义。前者按原序执行硬步长检查，后两者使用可变末点搜索。载入旧配置时对话框保留原选项，显式选择新模式才切换。V1.5 的多死区研究没有接入 GUI。

## 离线任务配置

在 `task_config()` 的 `BackendConfig(type="offline", ...)` 中指定以下 `kwargs`。默认轴名按列从 `x0` 编号。也可以用 `variable_names` 给出有序轴名，与 `axes` 的键一一对应。带约束的函数接受一行候选点并返回目标向量和约束向量，也可以返回带 `objectives` 和 `constraints` 的字典。普通多目标函数返回一个向量。完整任务见 [ConsMGGPO 测试](../tests/test_movement_consmggpo.py)。

```python
kwargs = {
    "func": lambda x: ([x[0] + 2*x[1], 3*x[0] - x[1]], [x[0] - x[1], x[0] + x[1]]),
    "x0": [0.0, 0.0],
    "combine_mode": "vector",
    "movement_log": "offline.movement.jsonl",
    "movement_policy": {
        "order": "fixed_direction",
        "axes": {"x0": {"direction": "down"}, "x1": {"direction": "down"}},
    },
}
```

Studio 归档运行将日志保存在运行目录的 `movement.jsonl`。未归档的 GUI 任务使用工作目录下的 `save/<任务名>.movement.jsonl`。完成时运行控制台显示归一化行程、换向、逆偏好步数及超限次数。程序接口可读取 `run.backend.movement.summary()`，Off 时 `movement` 为 `None`。

## V1.7 HALF VM 联调

[隔离联调脚本与实验结果](../experiments/movement_v17/README.md) 使用临时本机 softIOC、真实 CA 通信和同步 Elegant 跟踪。排序在离线批量函数内进行，负增益联动的 QL09 也参与规划。实验逐点核对 QL07、QL08、QL09 的 K1 设定和 PRF04、PRF06 的四项束斑尺寸，并对比四种模式下开启与关闭写后确认的结果。另检查联动回读冻结与采样超时后的停止和初值恢复。

这组 VM 测试只检查 K1 设定 PV。独立电流反馈与异步诊断时序仍需单独验证。GUI 的在线限制和 EPICS 写入流程保持不变。

## V1.6 集成复核

[端到端测试](../tests/test_movement_consmggpo.py) 将四种模式分别与回读确认开关组合。真实 ConsMGGPO 每组评估 16 行，两个目标、两个约束。所有 PV 操作由内存设备处理，原 EPICS 单点评价由离线任务调用。八组的优化器历史、可行性、最终种群及超体积与独立向量化对照一致。每次开启写后确认时检查主轴和 delta_link 从轴，关闭时没有写后确认读取。下表只统计两条优化轴的指令。该固定算例中两种固定末点排序选中了相同路径。

| 模式 | 归一化行程 | 换向 | 逆偏好步数 |
|---|---:|---:|---:|
| Monitor | 15.170 | 18 | 16 |
| Distance | 10.325 | 14 | 15 |
| Direction | 10.325 | 14 | 15 |

另用模拟设备将从轴投影纳入规划，检查 equal、负增益 delta_link、从轴超限、回读超差和原有初值恢复。equal 测试从主从设定相同的状态开始，恢复沿用主轴值。现有 equal 策略不会单独恢复不同的原从轴值，也未实现 delta_link 式的独立从轴写后校验。测试不能证明设备已经稳定或真机写入安全。

[留档核对脚本](../experiments/movement_v16/verify.py) 使用 V1.2 的 66 条输入，检查集成后的行程、换向、逆偏好、峰值和行号回填。需要本地 HALF 档案及此前研究环境。由于后端工厂变更会改变缓存指纹，脚本默认在 `runs/movement_v16/{currents,k1}` 独立生成轨迹。复跑旧版脚本时也应指定新的缓存目录，保留旧数据。

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" QT_QPA_PLATFORM=offscreen
python -m experiments.movement_v16.verify --half-root ../half_linac
python -m pytest -q
```

## V1 原始端到端复核

固定随机种子 17，两个变量取值范围均为 [−1, 1]，初值为零。两个目标最小化，两个约束分别为 `x0 − x1 ≤ 0.2` 和 `x0 + x1 ≥ −0.6`。真实 ConsMGGPO 先评估 8 行，再拟合目标和约束高斯过程，连续两代各选 4 行。测试把未启用移动策略的向量化函数作为独立对照。

模拟 EPICS 组在离线层调整访问顺序。每次访问调用原有 `EpicsObjective.evaluate_with_constraints`，由内存设备记录实际设定、同步回读，并从该状态产生目标和约束。测试逐批核对计划、设定和采样，再按原行号复算优化器历史、可行性、状态、最终种群和保存结果。三种模式的候选点、目标、约束和超体积历史与对照一致。下表是该固定算例的结果，换向和逆偏好均为两轴合计。

| 模式 | 归一化总行程 | 换向次数 | 逆偏好步数 | 可行点 |
|---|---:|---:|---:|---:|
| 原序 | 15.170 | 18 | 16 | 12/16 |
| 距离优先 | 9.840 | 12 | 14 | 12/16 |
| 方向优先 | 11.547 | 9 | 11 | 12/16 |

以上结果仅描述模拟端点和无记忆目标函数。未建模磁滞、束流响应和电源动态，行程或换向下降不能证明磁滞减小。

## 复盘与边界

- V1 可变末点策略每批从当前模拟位置出发，最多尝试 12 种贪心起点。若原序可行，计划行程和各轴最大步长均不超过同一起点的原序。未找到完整路径时整批拒绝，不截断、不插点。搜索可能漏掉可行路径，也不保证全局最优。
- 日志按 `session` 区分运行。`plan.order` 保存访问顺序对应的原行号，`row` 和 `visit` 从 0 开始，`batch` 从 1 开始。重复点也有独立的行号。逐点调用没有批次编号。
- `request` 和 `arrived` 记录模拟位置更新，`arrived` 发生在计算目标前。目标计算失败可产生 `batch_failed`，因此不能把到位事件当作有效采样。`totals` 仅累计通过检查的移动，`gap_axes` 标记方向历史需要重建的轴。
- V1 补丁中的在线部分只经过静态审查。它将步长和回读校验扩展到手动操作与恢复，可能拒绝恢复。多电源写入可能部分完成，端点回读无法验证瞬态轨迹。当前分支未接入这些逻辑，模拟结果不能用于判定真机写入安全性。

## V1.1 系统性对比

[配对实验说明](../experiments/movement_v11/README.md) 和 [实验报告](../experiments/movement_v11/report/report.md) 覆盖四种离线目标、四种维度、四种批次大小及 30 个随机种子。该组实验使用统一向上偏好，连续保留各代的终点，单独评估最大步长受限时的路径搜索成功率。

## V1.2 HALF 离线回放

[数据来源、复现实验与结果](../experiments/movement_v12/README.md) 分别列出历史相位和时序任务、四极铁电流窗口模拟、对称四极铁 K1 联动模拟。固定每批末点的策略只在实验脚本中使用，用于检验跨代最大步长。没有修改在线写入或移动策略配置。

## V1.3 固定末点距离排序

[离线实验报告](../experiments/movement_v13/README.md) 比较两种逐轴峰值上限，并用精确最短路径核对 16 点批次。实验脚本在搜索过程中保留原批次末点，严格模式还保留 V1.2 已取得的逐轴峰值改善。这些实验选项未接入生产配置或 EPICS。

## V1.4 距离与方向联合优化

[离线实验报告](../experiments/movement_v14/README.md) 对比全轴合计与逐轴方向限制。两者都固定每批末点，保留 V1.3 严格模式的逐轴峰值上限，并在每批结束时核对累计换向和逆偏好步数。实验参数仅在回放脚本中使用。

## V1.5 方向判定与回读噪声

[鲁棒性实验](../experiments/movement_v15/README.md) 对比四种批次规模、轴方向偏好、方向死区和模拟回读噪声。联合检查方案使用同一条路径核对四档死区。噪声仅用于模拟观测，实验参数未接入生产策略或在线写入。
