# HALF PRF 束流测宽、长尾与 Twiss 反演文献导读

[QT02 → PRF09 束尾诊断与跨 K₁ 验证](half_prf09_tails.md)中，93 帧图像的 Y 向 3–6σ 区域都有正的净信号。把积分窗口从 ±3σ 扩到 ±6σ，反演的几何发射度 εy 增加约 38.5%。这批数据没有独立暗场。外围信号的来源、完整束流的 RMS 束宽和合适的积分窗口仍需验证。

下面六篇文献按建议阅读顺序排列。前两篇讨论图像处理和弱信号，接下来三篇讨论靶材与光学系统，最后一篇讨论如何利用不同光学状态重建相空间。每篇的“对 HALF 的启发”是结合本地数据提出的分析建议。

| 顺序 | 文献与阅读位置 | 主要问题 |
|---|---|---|
| 1 | SwissFEL，2009，图 2 | 如何判断 RMS 是否过度依赖图像阈值？ |
| 2 | Qian 等，2022，图 1、2、4、6、7 | 相机噪声底会漏掉多少低密度束尾？ |
| 3 | SuperKEKB，2019，图 2–4 | 束腰附近的发光饱和会怎样影响测宽？ |
| 4 | Walasek-Höhne 等，2019，图 6–8 | 靶面几何与光学系统如何影响空间分辨率？ |
| 5 | Kube 等，2015，图 3–8 | 如何把闪烁靶和光学系统的响应纳入模型？ |
| 6 | Wolski 等，2020，第 III A–C 节 | 三屏法、四极铁扫描和层析重建各能提供哪些信息？ |

## 一、图像处理与 RMS 测量

### 1. Emittance Measurement Procedures for the SwissFEL 250 MeV Injector

Bolko Beutner，Paul Scherrer Institut，FEL 2009，MOPC36。[原文 PDF，第 2 页](https://proceedings.jacow.org/FEL2009/papers/mopc36.pdf#page=2)

重点读 **Image Analysis** 和图 2。远离质心的亮点在二阶矩中有很大的权重。作者先平滑二维图像，在平滑图像上按阈值划分束流区和背景区，再根据背景区估计本底，回到原始图像扣除本底、屏蔽背景区并计算 RMS。图 2 右下展示了如何在阈值扫描中寻找束宽变化较小的区间。四极铁扫描中束斑形状变化明显时，需要重新检查阈值。

**对 HALF 的启发**　可以把二维掩膜法和现有 Windowed RMS 放到同一批原始帧上对照。分别画出束宽随强度阈值、积分半宽的变化，并检查 ε、α、β 是否也趋于稳定。图中的数值只适用于文中的示例，不能据此指定 PRF09 的固定阈值。

### 2. Analysis of photoinjector transverse phase space in action and phase coordinates

Houjun Qian 等，DESY PITZ，*Physical Review Accelerators and Beams* **25**, 103401 (2022)。[论文主页](https://doi.org/10.1103/PhysRevAccelBeams.25.103401) · [原文 PDF](https://journals.aps.org/prab/pdf/10.1103/PhysRevAccelBeams.25.103401)

建议先看**图 6**。同一研究中，两种相机增益对应不同的噪声底，低密度尾部的可见范围随之改变。再结合图 4 理解可测相空间密度的下限。图 1 讨论去掉部分外围电荷对发射度和亮度的影响，图 2、7 介绍如何在作用量坐标下分析核心分布。

**对 HALF 的启发**　需要同时考虑两个方向的偏差。残余背景会抬高 RMS，噪声底和过强的阈值又会漏掉真实长尾。建议分别记录核心拟合宽度、窗口 RMS 和外围信号占比。文中使用狭缝扫描取得相空间信息，PRF09 单幅图像的 3–6σ 光强占比不能直接解释为相空间中的束晕电荷占比。

## 二、靶材发光与成像响应

### 3. Experimental Tests of Screen Materials for High-Precision Transverse Beam-Size Measurements at the SuperKEKB Injector Linac

F. Miyahara 等，KEK，IBIC 2019，TUPP019。[原文 PDF](https://proceedings.jacow.org/ibic2019/papers/tupp019.pdf)

重点看**图 2–4**。作者比较了 YAG:Ce、LYSO:Ce、BGO、Al₂O₃:Cr 闪烁靶和光学渡越辐射（OTR）靶。图 3 给出了四极铁强度变化时的相对光输出和束宽，图 4 将相对光输出与单位面积电荷量联系起来。在该实验最聚焦的位置，LYSO 靶测得的束宽约为其他闪烁靶和 OTR 结果的 1.2 倍。作者讨论了发光饱和对分辨率的影响。

**对 HALF 的启发**　PRF09 在束腰附近的外围信号占比升高。若核心区域发光效率下降，即使外围光强不变，外围与核心的比值也会升高。需要分别排查相机像素饱和和靶材发光非线性。论文中的 1.2 倍不能作为 HALF 的修正系数。

### 4. Screens for High Precision Measurements

B. Walasek-Höhne、P. Forck、K. Höhne、G. Kube、R. Ischebeck，IBIC 2019，TUBO01。[原文 PDF，第 5 页起](https://proceedings.jacow.org/ibic2019/papers/tubo01.pdf#page=5)

这篇综述介绍闪烁靶的能量沉积、发光过程和成像几何。重点读第 5–6 页的**图 6–8**以及点扩散函数（PSF）部分，理解靶面倾角、观测方向和光学系统如何影响测得的轮廓。

**对 HALF 的启发**　暗场可以估计无束流时的背景。束流产生的光经镜头散射或在靶内扩散后形成的宽分布，仍会留在扣暗场后的图像中。解释拟合出来的扩散宽度之前，需要核对 PRF 的实际成像几何。

### 5. Transverse Beam Profile Imaging of Few-Micrometer Beam Sizes Based on a Scintillator Screen

G. Kube 等，DESY 等机构，IBIC 2015，TUPB012。[原文 PDF](https://proceedings.jacow.org/IBIC2015/papers/tupb012.pdf)

图 3–5 比较实测轮廓与模型。图 6 讨论数值孔径对推算束宽的影响。图 7–8 展示闪烁靶响应对轮廓的贡献，以及不同靶材厚度下响应的变化。

**对 HALF 的启发**　可以从候选粒子分布出发，加入靶材及光学响应后预测屏上轮廓，再与实测图像比较。文中的微米级测量条件与 PRF09 不同，适合借鉴建模和校验方法。当前 PRF09 分析中的高斯扩散核是待验证的近似，拟合宽度不能当作独立标定结果。

## 三、四极铁扫描与多光学状态反演

### 6. Transverse phase space characterization in an accelerator test facility

A. Wolski 等，University of Liverpool、STFC Daresbury Laboratory，*Physical Review Accelerators and Beams* **23**, 032804 (2020)。[论文主页](https://doi.org/10.1103/PhysRevAccelBeams.23.032804) · [原文 PDF](https://journals.aps.org/prab/pdf/10.1103/PhysRevAccelBeams.23.032804)

第 III A、III B、III C 节依次介绍 CLARA 的三屏法、四极铁扫描和相空间层析重建。常规二阶矩反演主要使用不同光学状态下的束宽。层析重建进一步利用完整的投影形状，有助于研究非高斯结构和横向耦合。

**对 HALF 的启发**　应保留每个 K₁ 的原始图像、完整投影和光学快照。在本地 PRF09 研究中，我们能构造一个独立束流组分，几乎完全复现固定扩散带来的附加方差，两种解释推算的 εy 却相差约 49%。这是 [HALF 本地等效性检验](half_prf09_tails.md)的结果。设计下一组光学状态时，应先用传输矩阵检查它能否打破这种等效关系，并保证各组测量可回到同一入口分布。仅增加原扫描区间内的点数，或换用层析算法，都无法保证消除成像响应的不确定性。

## 四、如何用于 HALF 的下一轮验证

在相机处于线性响应区、成像响应可近似为平移不变的条件下，可以用下式组织后续实验。

$$
I_{\mathrm{camera}} =
F_{\mathrm{screen}}(\rho_{\mathrm{beam}}) \otimes \mathrm{PSF} + B + N
$$

其中 $\rho_{\mathrm{beam}}$ 是入射束流的横向密度，$F_{\mathrm{screen}}$ 描述靶材局部发光响应，$\mathrm{PSF}$ 表示有效空间扩散，$\otimes$ 表示卷积，$B$ 为背景，$N$ 为随机噪声。这个模型允许靶材发光随密度非线性变化。若相机自身已饱和，还需单独处理探测器响应。

| 待区分的来源 | 建议记录或比较的量 | 解读时的限制 |
|---|---|---|
| 固定背景与随机噪声 | 扫描前后同设置暗场、逐像素均值与波动、相同积分窗口内的暗场净信号 | 无束流暗场无法测得束流诱发的散射光 |
| 靶材或相机饱和 | 每帧电荷量、峰值、饱和像素数、总光输出与电荷量之比 | 电荷变化也可能改变真实束流分布 |
| 成像扩散 | 靶材厚度、观测几何、镜头参数、独立测得的响应 | 只标定镜头可能漏掉靶内扩散 |
| 真实束流长尾 | 固定入口分布下，不同传输矩阵对应的完整投影与留出预测 | 预测准确仍需检查参数是否能被唯一确定 |

建议先核对 PRF04、PRF08、PRF09 各自的靶材、厚度、安装角度、观测角度、像素标定、曝光和增益。结合暗场与成像响应对照，再评估[现有 Windowed RMS 和 Twiss 匹配流程](../apps/emittance_twiss_matching.md)的测量偏差。
