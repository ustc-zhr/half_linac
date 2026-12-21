# Documentation

这里保留当前维护仍需要的说明。文档按读者任务分层：先看入门与运行，需要改
profile 时看平台与机器，需要 app 细节时进入应用目录，历史长文只放在归档中。
历史日志、单次审查报告和临时测试投递步骤不再进入索引；需要追溯时请查 git
历史。

## 入门与运行

- [getting_started/SETUP_AND_RUN.md](getting_started/SETUP_AND_RUN.md): 完整环境准备、检查和启动方式
- [getting_started/ELEGANT_INSTALL.md](getting_started/ELEGANT_INSTALL.md): `elegant`、SDDS Toolkit 和 Python `sdds` 安装说明

## 平台与配置

- [platform/PLATFORM_POSITIONING.md](platform/PLATFORM_POSITIONING.md): 平台定位、边界和架构分层
- [platform/MACHINE_PROFILE_PRINCIPLES.md](platform/MACHINE_PROFILE_PRINCIPLES.md): machine profile 设计原则
- [platform/APP_WORKFLOW_CONFIG_PRINCIPLES.md](platform/APP_WORKFLOW_CONFIG_PRINCIPLES.md): 应用 workflow JSON 设计原则
- [platform/MODEL_SNAPSHOT_DESIGN.md](platform/MODEL_SNAPSHOT_DESIGN.md): 模型快照和 elegant model backend 契约
- [platform/gui_style.md](platform/gui_style.md): PyQt GUI 风格约定
- [../configs/machines/README.md](../configs/machines/README.md): machine profile 文件结构与配置职责

## 机器接入

- [machines/ADD_SECOND_MACHINE.md](machines/ADD_SECOND_MACHINE.md): 新机器接入最小路径
- [machines/IRFEL_MACHINE_PROFILE.md](machines/IRFEL_MACHINE_PROFILE.md): IRFEL profile 说明

## 应用说明

- [apps/EMIT_INFOBAX.md](apps/EMIT_INFOBAX.md): InfoBAX 标签页、共享测量流程与离线验证
- [HALF 发射度优化论文研究计划](analysis/half_multipoint_bax_paper_plan.md) 涵盖双电荷约束、真机配对实验、物理先验失配研究与下一轮机时安排
- [Twiss Transport 使用与验证](apps/emittance_twiss_transport_plan.md) 涵盖 K₁ 快照、线性光学对比和 VM 粒子跟踪验证
- [HALF 全线 Twiss 与粒子跟踪诊断](analysis/half_twiss_optics_diagnosis.md) 对比色散、RF 尾场、损失和二阶传输
- [HALF 发射度测量链验证](analysis/half_emittance_chain.md) 用逐点跟踪核对 Quad-Scan 和多屏重建，区分视野截断、测宽与反演误差
- [HALF 测量 Twiss 重建粒子验证](analysis/half_twiss_reconstruction.md) 比较原始粒子、六维高斯束及测量重建在独立屏和色散段的表现
- [HALF 测量 Twiss 与 ENY 能谱联合验证](analysis/half_twiss_hybrid.md) 检验 VM 关联、低能尾和相机视野对下游预测的影响
- [HALF ENY 谱形正向验证](analysis/half_twiss_spectrum.md) 用另一组光学和留出的低能侧信号检验粒子重建
- [HALF ENY 多组光学选型与验证](analysis/half_twiss_optics_scan.md) 用独立光学检验能散和横纵向关联的可辨识性
- [HALF Matching 结果的粒子跟踪验证](analysis/half_matching_tracking.md) 检验四种匹配任务的目标达成、包络、投影发射度和传输效率
- [HALF 多轮反推与目标残差修正](analysis/half_matching_feedback.md) 对比相同线性解下的追加调节次数、搜索边界与跨 RF 的损失代价
- [HALF 跨 RF 的 Twiss 黑盒匹配](analysis/half_matching_blackbox.md) 对比响应矩阵、RCDS、BO 和约束 BO，检查损失、投影发射度与峰值包络
- [HALF 跨 RF 匹配的可达性与 Pareto 前沿](analysis/half_matching_pareto.md) 量化六台四极铁的局部响应，以及放宽 Twiss 容差对发射度和损失的影响
- [HALF QL12 与 QT06 出口两级匹配](analysis/half_matching_two_stage.md) 对照四组全线跟踪结果，检查更新入口粒子后的 QT 修正、传输损失和下游包络
- [HALF 从 Quad-Scan 到两级 Matching](analysis/half_matching_scan_workflow.md) 用同次测量 K₁ 反推入口，跟踪验证调节建议，并对照同屏与换屏复测
- [HALF QT06 匹配建议执行前预检](analysis/half_matching_precheck.md) 固定候选 K₁，比较原屏和换屏入口下线性光学与粒子跟踪对恶化的预警能力
- [HALF QT06 匹配停止条件与小步迭代](analysis/half_matching_steps.md) 对照五个起点的全步、半步与四分之一步修正，区分暂停调节和出口达标
- [HALF QDU01＋PRFD 黑盒匹配反馈](analysis/half_matching_dump_feedback.md) 对比下游扫描反推和束宽曲线评分，检验能否选对 QT06 调节步长
- [HALF V1.1 QDU01、QDU02 与 PRFD 少点测量](analysis/half_matching_dump_joint.md) 比较单扫与联合选点、重复采图和动量偏移对黑盒候选排序的影响
- [HALF V1.2 PRFD 模拟测量驱动 QT06 黑盒闭环](analysis/half_matching_dump_loop.md) 对照当前、线性半步和全步附近的 BO 搜索，独立复核最终光学与束流品质
- [HALF V1.3 QT06 候选复测与品质筛选](analysis/half_matching_dump_recheck.md) 在相同取图预算下，比较继续搜索、复测前三名和独立确认的收益与磁铁调整次数
- [HALF V1.4 QT06 黑盒匹配的试探前检查](analysis/half_matching_dump_guard.md) 用带 K₁ 偏差的 Tracking 模型预判束流品质，核对放行的超限点、被拦下的合格点及最终匹配结果
- [HALF V1.5 QT06 匹配的沿线屏幕验证](analysis/half_matching_dump_screens.md) 比较 PRF06～PRF09 对水平峰值的判断，验证原工作点校正、最终复核及逐次检查的代价
- [HALF V1.6 PRF09 水平束宽重复性](analysis/half_matching_prf09_repeatability.md) 回放 849 张真机原图，核对暗场、窗口和重复取图的影响，估算包络复核对读数波动的敏感性
- [HALF V1.7 QT06 黑盒匹配的测量预算与停止条件](analysis/half_matching_dump_budget.md) 比较 30、48、72 张 PRFD 图像下的固定搜索、分阶段复测和最终包络筛选
- [HALF V1.8 QT06 黑盒匹配的试探前包络裕量](analysis/half_matching_dump_preflight.md) 比较每次试探前收紧包络与仅在推荐时筛选，统计停止前超限和全程未超限的匹配成功率
- [HALF 带包络约束的两级匹配](analysis/half_matching_envelope.md) 比较双出口达标时的分段峰值、K₁ 调节范围、损失和单磁铁扰动
- [HALF 两级匹配与 Quad-Scan 反馈可靠性](analysis/half_matching_reliability.md) 对比入口分布、联合磁铁误差和测量方式对出口达标率的影响
- [HALF 从 QT02 入口预测 QT06 出口 Twiss](analysis/half_matching_chromatic.md) 分离水平轨道、动量关联及低能尾对匹配判断的影响
- [HALF 三屏联合反演与 QT06 出口盲测](analysis/half_matching_multiscreen.md) 用 PRF06～08 和 QT02 扫描估计入口束流，检验像素校正、能窗和 K₁ 来源对误判的影响
- [HALF QT06 匹配预测区间与复核条件](analysis/half_matching_uncertainty.md) 在入口分布、束流漂移及能窗变化下比较误放、误拒和复核量
- [HALF QT02 扫描顺序与漂移校正](analysis/half_matching_scan_order.md) 同等采集次数下比较四种扫描对 QT06 出口判断、误放及复核量的影响
- [HALF 低能尾测量与 ENY 视野](analysis/half_matching_spectrum.md) 比较能窗、尾部计数、背景残差及相机投影对 QT06 判断的影响
- [HALF ENY 多视野拼接与 QT06 判断](analysis/half_matching_stitch.md) 比较不同弯铁磁场下的谱覆盖、轨道偏移、跨曝光归一化与误判
- [HALF 固定 BENY 的单视野光学优化](analysis/half_matching_single_frame.md) 比较 QE 光学的非线性标定、低能侧覆盖、沿线包络和 QT06 判断
- [HALF C3 测量误差与孔径截断](analysis/half_matching_c3.md) 检验 QE02 偏差、相机零点、色散标定和低能尾损失对 QT06 判断的影响
- [HALF 能谱段束流清晰区与低能尾](analysis/half_matching_acceptance.md) 按水平 ±25 mm 设计边界逐段跟踪，比较六组光学对能散和 QT06 判断的影响
- [HALF 有限能谱窗口与 QT06 匹配判断](analysis/half_matching_window.md) 比较低能尾假设、三屏拟合及 K₁ 偏差对匹配判断的影响
- [HALF 三屏反演误差来源](analysis/half_matching_attribution.md) 分离 K₁、束宽噪声、像素化与扫描漂移，复查 QT06 误拒并验证新样本
- [HALF QT02 扫描帧数与匹配阈值](analysis/half_matching_budget.md) 在每屏 20 帧下比较五种采样安排，检验帧间相关、K₁ 标定与 QT06 判定的关系
- [HALF QT06 失配对主线下游的影响](analysis/half_matching_downstream.md) 比较五屏束宽、沿线包络与 SEP1 出口投影发射度，检查低动量尾对验收的影响
- [HALF 主线孔径对 QT06 匹配判断的影响](analysis/half_matching_aperture.md) 比较沿线损失、传输束流的投影发射度和不同孔径下的匹配排序
- [HALF QT06 与 SEP1 双出口匹配](analysis/half_matching_joint.md) 用 QT01～06 的 K₁ 比较单点、联合及保留 QT06 上限的方案，并从注入器复核
- [HALF 双出口匹配鲁棒性](analysis/half_matching_robustness.md) 固定四套 K₁，比较跨入口复用、标定偏差、Twiss 读数误判及能谱和轨道变化
- [HALF 双出口闭环修正](analysis/half_matching_closed_loop.md) 比较固定设置、一次修正、三轮迭代和按测量不确定度提前停止，复查 PRF14 束宽变化
- [HALF 带下游约束的闭环匹配](analysis/half_matching_constrained.md) 对比临界复测、PRF14 和五屏束宽约束及 QT06 严格上限，检查 SEP1 代价
- [HALF 下游匹配评价指标](analysis/half_matching_criteria.md) 按粒子编号复查 QT06 到 SEP1 的失配，比较三种束宽参考、孔径余量和损失
- [HALF PRF09 束尾诊断](analysis/half_prf09_tails.md) 用 93 帧真机归档比较积分窗口、成像扩散和双组分传输
- [HALF PRF 测宽与束尾文献导读](analysis/half_prf_literature.md) 六篇论文的阅读顺序、关键图表及对后续验证的启发

- [apps/JOINT_SOLENOID_CENTERING.md](apps/JOINT_SOLENOID_CENTERING.md): 联立螺线管 Centering 的 HALF 试验流程、配置和结果边界
- [apps/BEAM_DYNAMICS_OPERATION_NOTES.md](apps/BEAM_DYNAMICS_OPERATION_NOTES.md): BBA、Twiss 等束流动力学计算的操作边界说明
- [apps/DISPERSION_CORRECTION.md](apps/DISPERSION_CORRECTION.md): 色散校正应用运行边界和 commissioning 信息
- [apps/ENERGY_TUNING_PIPELINE.md](apps/ENERGY_TUNING_PIPELINE.md): Energy Spectrum 与 RF 能量自适应扫描的测量层、亮度寻峰和中心锁定
- [apps/dispersion_correction/](apps/dispersion_correction/): 色散校正的配置、写入路径、能量约定和技术路线细节
- [Combine X/Y 使用说明](apps/emit_measurement/combine_xy.md) 用 QT02＋PRF09 分别测量 X、Y，重建正常工作点的 Twiss 并进行多轮匹配
- [apps/emit_measurement/tupost059.pdf](apps/emit_measurement/tupost059.pdf): 发射度测量参考资料

## 维护清单

- [backlog/PENDING_ISSUES.md](backlog/PENDING_ISSUES.md): 当前仍需跟进的问题和 commissioning 清单

## 归档

- [archive/PROJECT_OVERVIEW_FULL.md](archive/PROJECT_OVERVIEW_FULL.md): 原 README 详细版归档；日常入口以根目录 README 和本索引为准
