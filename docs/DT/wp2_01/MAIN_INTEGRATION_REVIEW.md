# WP2-01 与 main 集成审查

2026-11-27（Asia/Shanghai）。Digital Shadow 与 main 的直接文件交集为三处。集成先审查 VM 发布契约和快照兼容，再审查启动器入口及图像算法。现阶段可审阅这些变更与验收条件，候选集成版本仍待构建。

## 基线

| 对象 | 提交 |
| --- | --- |
| 远端 `main` | `b823821a2900b1a6662c6d03c891875f101d3013` |
| 远端与本地 `feature/digital-shadow-poc` | `446598165932877acaf79be47a370c472006d564` |
| 共同祖先 | `0b5051eb873595509e0e9cbc20eecfba7c231c8c` |

相对远端 `main`，功能分支领先 23 个、落后 37 个提交。比 2026-11-26 方案增加的五个主线提交涉及 InfoBAX 自动量测、联合螺线管优化、稀疏 M0 初始化、归档和 README 翻译。按共同祖先计算净变更，功能分支 79 个文件，主线 484 个文件。主线内含 318 个 InfoBAX 运行归档文件，集中在 `6f1e0c0`。审查开始时工作树有 19 个新增 WP2-01 文件，路径均未与该 `main` 重合。[验证方案](../WP2_01_REAL_ELEGANT_VALIDATION_PLAN.md) · [固定提交对照](https://github.com/ustc-zhr/half_linac/compare/b823821a2900b1a6662c6d03c891875f101d3013...446598165932877acaf79be47a370c472006d564)

## 共同文件和接口

| 文件 | 功能分支 | main | 审查要点 |
| --- | --- | --- | --- |
| `src/shared/elegant_backend/publisher.py` | 增加坐标 WATCH 的 `sigx`/`sigy` RMS 发布，异常时发布无效值 | 增加图像写入等待和逐 PV 应答记录 | 两侧都修改 `_publish_one_best_effort` 及其 `caput(..., wait=...)` 调用。保留参数传递、严格成功判定和两类发布。 |
| `src/virtual_machine/common/start_VM.py` | 写入 `publication.rms` | 写入 `publication.screens_acknowledged`、`screen_image_pvs`，并启用图像应答等待 | 同一 `session/calculation/input_version/result_version` 下保留两套记录。评估图像与 RMS 等待叠加后的 Ready 延时。 |
| `src/apps/launcher/main.py` | 新增 HALF 专属、只读的 Digital Shadow 卡片 | 将 RF Phase Tuning 更新为 RF Tuning 并修改搜索词和可用性判定 | 两个修改位于不同定义。验收 HALF Digital Shadow 启动参数及离线默认值，另检查 RF Tuning 搜索与 IRFEL 禁用配置。 |

InfoBAX 的 VM 图像观察器要求屏幕发布成功、收到应答且应答列表含目标图像 PV，并在图像读取前后核对同一次计算。Digital Shadow 的 VM 快照路径要求有 RMS 发布记录，并逐诊断核对存档计算值、时间窗及工作点版本。集成验收应分别覆盖缺字段、目标屏无应答、单项超时、旧值、以及读图期间发生新计算。[InfoBAX VM 观察器](https://github.com/ustc-zhr/half_linac/blob/b823821a2900b1a6662c6d03c891875f101d3013/src/apps/emit_measure/infobax_vm_observation.py) · [Digital Shadow VM 快照](../../../src/shared/digital_shadow/vm_capture.py)

## 跨文件兼容

- **现有快照**。HALF Real 的已映射端点从 1459 到 1479，主线新增 20 个 `kly_forward_power` 端点。VM 端点在功能分支为 303，主线为 301，差异是功能分支的 PRF09 `sigx`、`sigy`。两边共用的端点地址一致，核对的 QT02、PRF06 图像几何及本段 ELEGANT 输入也一致。签名覆盖整个后端端点表，因而 Real 和 VM 签名均不同。旧快照保留原签名及匹配的配置，重放时选择原配置。任何跨版本兼容都需显式核对相关通道与归档证据。[签名生成](../../../src/shared/machine_state.py)
- **图像坐标**。主线为 `fit_beam_image` 增加了 `pixel_centers`，InfoBAX 使用像素边缘定义 extent 并启用新选项，Digital Shadow 和 WP2-01 目前使用默认坐标及半像素窗口。固定各自的 ROI、像素间距与默认参数，用同一个原始数组对照两平面 RMS。RMS、Gaussian σ、VM 粒子 RMS 应继续保有来源标记。[主线相机处理](https://github.com/ustc-zhr/half_linac/blob/b823821a2900b1a6662c6d03c891875f101d3013/src/apps/emit_measure/measurement_service.py) · [WP2-01 图像处理](../../../scripts/wp2_01_evidence.py)
- **冻结产物**。WP2-01 冻结哈希记录 `image_fit.py`、`machine_profile/loader.py` 和 HALF Real 映射，这三处在主线有变更。现有冻结文件、报告和输入作为原版本记录保留。候选集成版本需重新生成合成冻结及报告，核对协议哈希、点位 ID、拟合与验证的隔离以及图像证据门控。[分析入口](../../../scripts/analyze_wp2_01.py)

## 主线提交清单

| 范围 | 提交数 | 提交及审查重点 |
| --- | ---: | --- |
| InfoBAX、发射度与归档 | 17 | `6d27f7f`、`271cab8`、`dabfee4`、`ca2226a`、`9676b95`、`6ee0482`、`ce61da1`、`9a0eeaf`、`41662c4`、`c880ac7`、`6204f92`、`7dc800c`、`205d10b`、`9c18a98`、`3799d79`、`ae14371`、`6f1e0c0`。审查 VM 应答、测量服务的相机坐标与三帧默认值。运行归档留作主线来源记录。 |
| RF Tuning 与数据采集 | 8 | `c4d506c`、`834a728`、`992027c`、`1fcf128`、`ff5815a`、`027c549`、`b2a45d1`、`3c9c200`。审查启动器、Real 端点表和写入授权边界。 |
| RF 电源时序 | 5 | `c3da1d1`、`3cb3e4a`、`f129ebb`、`2553689`、`e2ac07a`。保留时钟步进、读回容差和绘图顺序，并复核 loader 对相关配置的校验。 |
| IRFEL 能量反馈及高压 | 1 | `b6f7de4`。保留 IRFEL 独立保护和应用可用性。 |
| Jitter | 2 | `0c93d5f`、`4d29a68`。保留主线波导温度映射及编辑器搜索。 |
| BBA | 2 | `a994546`、`47aa9a8`。保留 BBA-1 批处理归档与拟合指标。 |
| Magnet Cycle | 1 | `6a81c8e`。保留主线两个端点的编辑行为。 |
| 文档 | 1 | `b823821`。保留英文根 README 和 Digital Shadow 专项文档。 |

## 集成验收顺序

1. [ ] 固定候选版本和上述两侧基线。保留 WP2-01 本地文档、协议、脚本、测试及原始证据，核对新增路径和各自来源。
2. [ ] 先联合验收 publisher 与 VM worker。模拟图像应答成功、单屏失败、RMS 失效和输入版本切换。验证 `test_digital_shadow_vm.py`、`test_digital_shadow_image_comparison.py`、`test_emit_infobax_vm.py`、`test_vm_runtime_logging.py` 所覆盖的两套接口及超时行为。
3. [ ] 独立验收启动器和 profile。以 `bash scripts/check.sh` 检查 HALF/IRFEL 映射，做离线 GUI 冒烟，确认 Digital Shadow 仅在 HALF 提供且默认离线，RF Tuning 保留主线搜索词、工作流和机器禁用状态。
4. [ ] 用原配置重放代表性旧 VM 与合成 Real 归档，并在候选版本用其配置生成新归档。检查预期签名拒绝、相同图像定义下两个平面的 RMS、VM 工作点一致性及快照证据完整性。
5. [ ] 用候选版本重跑 `test_wp2_01*.py` 和 13 点合成盲验。确认验证帧无法改变拟合，证据缺失保留 `insufficient_evidence`，预注册点位与协议身份匹配。

## 本轮复核

- 以固定提交的 MachineProfile 重算签名。选取使用功能分支配置生成的 VM 快照和合成 Real 快照，两者均在原配置通过，换用主线配置后均触发签名拒绝。另核对到 2026-11-17 的旧 VM 快照使用增添 PRF09 束宽前的签名。
- 合成图像复核中，主线默认 RMS 与功能分支结果完全相同，按正确 extent 使用 `pixel_centers=True` 时，两平面结果在相对 `10⁻¹⁴` 内一致。模拟发布返回 `None`、`0`、`1`、`2` 时，主线只接受 `1`，功能分支也接受 `2`。此差异用于审查失败分支。
- 本轮仅在已归档和合成输入上验证上述接口。候选集成版本的联合回归、隔离 VM 时序和 GUI 冒烟仍待执行。

可用以下 Git 命令按固定提交复查。

```bash
git rev-list --left-right --count 4465981...b823821
git diff --name-only 0b5051e 4465981
git diff --name-only 0b5051e b823821
git log --reverse --oneline 4465981..b823821
```
