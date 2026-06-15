# 中文自然阅读中基于 EEG 与眼动信号的语言模型 Surprisal 解码

作者：匿名 CCL 2026 投稿  
单位：双盲审稿阶段隐去作者信息

## 摘要

人类语言理解受到上下文预期的强烈影响：越难预测的文本通常越难加工。本文研究中文自然阅读过程中记录到的脑电与眼动信号，是否能够编码由语言模型刻画的文本可预测性。我们基于 ChineseEEG 数据集开展匿名 CogAlign 实验。该数据集包含 10 名被试的 128 通道 EEG、同步眼动记录以及行级中文文本表示。对每一个呈现的文本行，我们使用冻结的中文因果语言模型计算平均 token surprisal，并训练 EEG-only、Eye-only 与 EEG+Eye 融合模型，在 item-disjoint blocked split 下预测该目标。模型输入严格限制为 EEG epoch 与泄露控制后的眼动特征；subject、book、run、row index、文本长度、原始阅读时长、原始文本和 surprisal 标签均不进入预测分支。7 折 blocked cross-validation 显示，EEG-only 达到 Spearman $\rho=0.192\pm0.031$，EEG+Eye fusion 达到 $\rho=0.192\pm0.030$，所有 fold 均为正相关，surprisal 三分位分类的 macro-F1 约为 0.39，高于 0.33 随机水平。伴随控制实验的 fold 0 中，融合模型达到 $\rho=0.238$（95% CI [0.205, 0.268]），显著高于 shuffled-EEG 与 label-shuffled 控制，并且在 partialling out 文本长度与阅读时长后仍保持 $\rho=0.188$。严格的逐行 EEG/Eye-to-Text 身份检索任务接近随机水平，因此本文仅将其作为负控。结果表明，在严格无泄露协议下，中文自然阅读 EEG 能够稳定但适度地追踪 LLM 派生的文本可预测性，眼动提供较弱的补充信息。

**关键词：** 中文自然阅读；脑电；眼动；surprisal；语言模型；人机语言加工对齐

## 1. 引言

预测性加工是解释人类语言理解的重要理论之一。根据 surprisal 理论，一个词或短语在上下文中的条件概率越低，其加工代价通常越高 [Hale, 2001; Levy, 2008]。这一观点已经与眼动指标和 N400 等神经反应联系起来，但现有计算研究更多集中在英语或词级实验范式上，针对中文自然阅读的多模态神经认知证据仍然有限。

中文自然阅读为人类语言加工与语言模型对齐提供了一个有挑战性的场景。中文没有空格标记词边界，高密度神经认知语料也远小于常见 NLP 基准。ChineseEEG 数据集 [Mou et al., 2024] 提供了 10 名被试阅读两部中文小说时的 128 通道 EEG、同步眼动记录、行级文本以及 BERT-base-Chinese 表示，使我们可以提出一个直接面向语言认知的问题：人脑与眼动信号是否追踪语言模型赋予当前阅读文本的可预测性？

本文使用 CogAlign 框架研究该问题。CogAlign 将 EEG epoch 与眼动特征编码到共享的神经认知表示空间中。此前严格 item-disjoint 条件下的逐行 EEG/Eye-to-Text 身份对齐实验接近随机水平，因此本文不将文本身份检索包装为主贡献。相反，我们将文本侧仅用于构造具有认知意义的目标：冻结中文因果语言模型给出的行级 surprisal。预测分支只接收 EEG 与眼动特征，所有目标构造、标准化、早停和阈值选择都遵守 train/validation/test 分离。

本文贡献如下：

- 将行级 LLM surprisal 解码定义为一个泄露控制的中文自然阅读任务，用于连接计算可预测性与人类神经认知信号。
- 在 7 折 item-disjoint blocked cross-validation 下评估 EEG-only、Eye-only 与 EEG+Eye 融合模型，保证所有文本 item 按连续阅读块划分并互不重叠。
- 提供严格控制实验，包括 shuffled EEG、label-shuffled target、文本长度与阅读时长审计、partial correlation 分析，以及近随机的 exact-row retrieval 负控。
- 给出可复查的实验痕迹，包括指标表、split audit、显著性表和解释性分析，为后续正式英文稿与投稿材料服务。

## 2. 相关工作

### 2.1 Surprisal 与语言加工

Surprisal 将语言单元的加工代价形式化为上下文条件概率的负对数 [Hale, 2001; Levy, 2008]。现代语言模型为估计上下文概率提供了实用工具，使研究者可以检验人类理解难度是否随模型派生的可预测性变化。本文沿用这一思路，但关注中文自然阅读，并从 EEG 与眼动信号预测行级语言模型 surprisal，而不是把语言模型表示作为被评估神经认知回归器的输入。

### 2.2 EEG、眼动与自然阅读语料

ZuCo 等多模态阅读语料 [Hollenstein et al., 2018] 推动了同步 EEG 与眼动的自然句子阅读研究，但主要集中在英语。ChineseEEG [Mou et al., 2024] 提供了互补的中文资源：10 名被试、长文本静默阅读、高密度 EEG、同步眼动和行级文本嵌入。该数据集以 BIDS 兼容形式发布，并建立在 EEG-BIDS 与 MNE-BIDS 等标准之上 [Pernet et al., 2019; Appelhoff et al., 2019]。本文以其行级呈现单元作为基本样本，因为这些单元能够直接与 ROWS/ROWE 事件和眼动时间区间对齐。

### 2.3 脑信号与语言模型对齐

近期 EEG-to-Text 与神经语义对齐研究常使用文本身份、检索或生成目标。这类目标直观但容易受泄露影响，尤其是在文本行较短且跨被试重复的场景中。我们的预实验表明，在严格 item-disjoint 划分与同长度 hard negative 条件下，逐行身份检索仍接近随机。因此，本文将身份检索保留为负控，并转向更具认知解释性的目标：语言模型 surprisal。

## 3. 问题定义

每个样本对应一名被试阅读的一个中文显示行。样本包含 EEG epoch $X^{eeg}_i \in \mathbb{R}^{128 \times 128}$、眼动特征向量 $x^{eye}_i$、仅用于划分和审计的元数据，以及对应文本行 $r_i$。模型输入严格限制为 $X^{eeg}_i$ 与 $x^{eye}_i$。

对每个阅读序列中的唯一文本行，我们使用冻结中文因果语言模型计算行级 surprisal：

$$
s(r_i) = \frac{1}{|T_i|}\sum_{t \in T_i} -\log p_{\theta}(t \mid C_i, T_{i,<t}),
$$

其中 $T_i$ 为当前行的 token 序列，$C_i$ 为同一 book/run 阅读序列中的前文上下文。实验中使用的因果语言模型为 `uer/gpt2-chinese-cluecorpussmall`；实现会缓存模型名、打分方式和上下文 token 设置。

主任务是学习函数 $f(X^{eeg}_i,x^{eye}_i)$，使其预测值在未见文本 item 上与 $s(r_i)$ 保持较高秩相关。我们以 Spearman correlation 为主指标，以 Pearson correlation 为辅指标，并将 low/medium/high surprisal 三分位 macro-F1 作为辅助分类视角。三分位阈值和目标标准化参数只在训练 item 上拟合。

## 4. 方法

### 4.1 泄露控制的样本构造

我们用 book、run、row index 和文本内容构造 item identifier，并将同一 item 的所有被试重复样本分配到同一个 split。主协议对每本书使用 7 个连续阅读顺序块。对 fold $k$，第 $k$ 个块作为 test，第 $k+1$ 个块作为 validation，其余块作为 training。该设计产生 item-disjoint 的 train/validation/test 划分，并保留块内阅读顺序。

泄露控制规则禁止预测分支接收 subject id、book/session id、run id、row index、item id、原始文本、BERT embedding、文本长度、原始阅读时长、眼动采样数或 surprisal 标签。眼动特征只使用训练集统计量标准化，再应用于 validation/test。文本和 BERT 表示仅用于目标构造、表示 warm-up 或分析；surprisal 回归头只消费神经认知嵌入。图 1 概括了任务和模型设计。

> **图 1：CogAlign surprisal 解码的方法/模型总览图位。**  
> 绘图方案：左侧为 ChineseEEG 行级样本，包括 EEG epoch、眼动流、显示文本行和 item-disjoint split 边界；上方文本分支为冻结中文因果 LM 计算行级 surprisal target，以及冻结 BERT projection 用于可选 warm-up，并用醒目边界标注“label only，不进入模型输入”；下方模型分支包含 EEG encoder、Eye encoder、confidence-gated fusion、subject-adversarial nuisance head，以及 EEG-only、Eye-only、fusion 三个 surprisal regression head；右侧为输出和控制实验：Spearman/Pearson、三分位 macro-F1、shuffled EEG、label shuffle、length/duration audit、exact-row retrieval negative control。实线表示模型输入，虚线表示仅用于标签或分析的文本信号。  
> 该图需要突出：文本和语言模型分数只定义目标，而被评估预测器只接收 EEG 与眼动输入，并在 item-disjoint blocked split 下训练和测试。

### 4.2 神经认知编码器

EEG encoder 对 128 通道行级 epoch 应用 channel attention，然后使用 depthwise temporal convolution、pointwise projection、batch normalization、GELU 和一层 Transformer encoder，输出 128 维 EEG embedding。Eye encoder 是作用于 9 个泄露控制眼动特征的两层 MLP。这 9 个特征包括 fixation rate、mean fixation duration、saccade rate、regression rate、gaze dispersion、mean pupil、pupil slope、pupil variability 和 valid ratio。Eye encoder 同时估计 eye-confidence 标量。

融合模块用学习到的 confidence gate 组合 EEG 与 Eye embedding：

$$
z^{fused}_i = g_i z^{eeg}_i + (1-g_i)z^{eye}_i.
$$

在单模态变体中，未使用模态被置零，fused representation 退化为当前有效分支。subject-adversarial head 通过 gradient reversal 作为 nuisance-removal 目标训练，而不是作为预测特征使用。

### 4.3 训练目标

主回归头从 EEG-only、Eye-only 与 fused embedding 预测连续 surprisal。训练目标是有效目标行上的 masked mean squared error，并在 stage 1 使用神经 embedding 与冻结文本 projection 之间的轻量 contrastive warm-up。早停监控 validation Spearman correlation，并恢复最佳 checkpoint。exact-row pair scorer 保留在代码中用于身份检索负控，但不是本文主目标。

## 5. 实验与分析

### 5.1 数据集与实验设置

我们使用 ChineseEEG / OpenNeuro ds004952 [Mou et al., 2024]。本地数据说明显示，该数据集包含 10 名 18--24 岁右利手被试，他们静默阅读《小王子》和《格纳特梦》两部中文文本；呈现行单元不超过 10 个汉字。EEG 使用 0.5--30 Hz filtered derivatives，并根据 ROWS/ROWE 事件切分为行级 epoch，重采样到每行 128 个时间点。眼动特征从 Tobii G3 gaze stream 中解析，并对齐到相同行级时间区间。

经过审计的 fold 0 划分包含 102,500 个样本：73,850 个 train、14,791 个 validation、13,859 个 test。唯一 item 数分别为 7,882、1,577 和 1,578，train/validation、train/test、validation/test 的 item overlap 均为 0。控制性 surprisal 指标使用的有效 test 行数为 13,834。

### 5.2 7 折 blocked cross-validation 主结果

表 1 给出主要 7 折 item-disjoint blocked CV 结果。所有 fold 中各模型的 Spearman correlation 都为正。EEG-only 与 EEG+Eye fusion 基本持平，说明可靠信号主要来自 EEG；Eye-only 较弱但仍为正。图 2 用于展示跨 fold 均值和 fold-level dispersion。

**表 1：主要 7 折 item-disjoint blocked CV 结果。数值为 fold 间均值 ± 标准差。**

| 模型 | Spearman $\rho$ | Pearson | 三分位 macro-F1 |
| --- | ---: | ---: | ---: |
| EEG-only | $0.192 \pm 0.031$ | 0.200 | 0.391 |
| Eye-only | $0.139 \pm 0.032$ | 0.189 | 0.375 |
| EEG+Eye fusion | $0.192 \pm 0.030$ | 0.207 | 0.389 |

> **图 2：主 blocked-CV 结果图位。**  
> 绘图方案：Panel A：EEG-only、Eye-only、EEG+Eye fusion 的 Spearman $\rho$，展示 7 折均值点/柱、标准差 error bar，并叠加每个 fold 的散点和水平零线。Panel B：同三个模型的三分位 macro-F1，加入 0.33 chance 虚线。可选下方小 panel：每个 fold 的 EEG-only 与 fusion 连接线，突出所有 fold 均为正。  
> 数据来源：`results/tables/surprisal_cv_summary.csv` 与 `results/tables/surprisal_cv_per_fold.csv`。该图需要突出 EEG-only 与 fusion 在所有 fold 上稳定高于 0，而 Eye-only 为正但更弱。

跨 fold 看，EEG-only 的 $\rho$ 范围为 0.135--0.232，fusion 的 $\rho$ 范围为 0.138--0.233。对 fold-level $\rho$ 做 one-sample test against zero，EEG-only、Eye-only 与 fusion 均达到 $p<10^{-4}$。因此，我们将该效应表述为稳定但幅度适中的单试次 EEG 可预测性信号。

### 5.3 Fold 0 控制实验

我们还在 fold 0 上运行了伴随控制实验，包括 shuffled controls、subject-bootstrap confidence interval 与 confound audits。表 2 给出结果，图 3 预留用于展示控制与显著性。由于 fold 0 相比 CV 均值更有利，我们将其作为控制分析而非主效应估计。

**表 2：Fold 0 控制实验。可用时置信区间为 subject-bootstrap 95% interval。**

| 模型/控制 | Spearman $\rho$ | 95% CI | 三分位 macro-F1 |
| --- | ---: | --- | ---: |
| EEG+Eye fusion | 0.238 | [0.205, 0.268] | 0.404 |
| EEG-only | 0.228 | [0.191, 0.263] | 0.401 |
| Eye-only | 0.179 | [0.151, 0.208] | 0.382 |
| Label-shuffled | 0.067 | [0.037, 0.095] | 0.354 |
| Shuffled-EEG | 0.008 | [-0.008, 0.026] | 0.335 |
| Duration-only audit | 0.189 | -- | -- |
| Length-only audit | 0.083 | -- | -- |

> **图 3：Fold 0 控制与显著性图位。**  
> 绘图方案：Panel A：EEG-only、Eye-only、fusion、label-shuffled、shuffled-EEG 的 test Spearman $\rho$ 与 95% bootstrap CI；加入零线，控制实验用低饱和颜色。Panel B：paired $\Delta\rho$，展示 Holm-corrected significance；比较包括 fusion vs shuffled-EEG、fusion vs label-shuffled、EEG-only vs shuffled-EEG、fusion vs Eye-only、fusion vs EEG-only、EEG-only vs Eye-only。Panel C 可选：fusion 的 predicted vs true surprisal 分箱单调趋势，避免原始散点过密。  
> 数据来源：`results/tables/surprisal_blocked_fold0_metrics.csv`、`results/tables/surprisal_blocked_fold0_significance.csv` 与 prediction NPZ 文件。该图需要直观看出真实神经认知模型高于 shuffled controls，fusion 并未实质超过 EEG-only，而 Eye-only 较弱。

Holm correction 后的 paired subject-bootstrap test 显示，fusion 显著超过 shuffled EEG（$\Delta\rho=0.230$，$p_{Holm}<0.001$）和 label-shuffled training（$\Delta\rho=0.171$，$p_{Holm}<0.001$）。fusion 也显著超过 Eye-only（$\Delta\rho=0.060$，$p_{Holm}<0.001$），但不显著超过 EEG-only（$\Delta\rho=0.010$，$p_{Holm}=0.484$）。EEG-only 显著超过 shuffled EEG（$\Delta\rho=0.219$，$p_{Holm}<0.001$）。

### 5.4 混杂因素与负控检查

由于行长度和阅读时长都可能与可预测性相关，我们在 rank space 中分别对预测值与真实 surprisal residualize，然后重新计算 Spearman correlation。fusion 的相关从 raw 0.238 下降到控制行长度后的 0.226，控制阅读时长后的 0.171，以及同时控制二者后的 0.188。因此，模型不是一个简单的长度或时间代理，尽管阅读时长本身确实与 surprisal 有关系。

此前 exact-row identity 任务保留为负控。在相同严格 item-disjoint blocked split、exact-length hard negatives 和无元数据泄露条件下，融合模型逐行 pair classification 的 macro-F1 为 0.500，balanced accuracy 为 0.504，ROC-AUC 为 0.507，retrieval Top-1@10 为 0.106。该结果接近随机，不能作为文本身份解码证据；其作用是说明为什么本文转向可解释的 predictability decoding。图 4 为混杂与负控检查预留。

> **图 4：混杂与负控图位。**  
> 绘图方案：Panel A：fusion Spearman $\rho$ 四个柱：raw、partial `n_char`、partial duration、partial `n_char`+duration；标注 `n_char` 和 duration 是 audit 变量，不进入模型输入。Panel B：exact-row pair/retrieval negative control，展示 pair ROC-AUC 接近 0.5、Top-1@10 接近 0.10，并加入 chance reference line。Panel C 可选：split audit 徽章，显示 train/val/test item overlap = 0/0/0。  
> 数据来源：`results/tables/surprisal_blocked_fold0_confound_partial.csv`、`results/tables/full_blocked_fold0_e520_es_metrics.csv`、`results/tables/full_blocked_fold0_e520_es_retrieval.csv` 与 leakage audit JSON。该图需要展示 surprisal decoding 在移除低层混杂后仍然存在，同时 exact-row identity alignment 在相同泄露控制划分下接近随机。

### 5.5 解释性分析

解释性结果显示模型使用了较合理的阅读信号。眼动 feature permutation importance 中，gaze dispersion、saccade rate、regression rate 和 mean fixation duration 排名最高，这些都是经典阅读加工负荷指标。EEG 八个时间窗 occlusion 得到小而分布式的性能下降，其中 96--112 sample window 的下降最大。Channel attention 分布较广，而非集中于单一通道，降低了单个伪迹通道驱动结果的可能性。图 5 为这些诊断可视化预留。

> **图 5：解释性图位。**  
> 绘图方案：Panel A：top-20 EEG channel attention bar plot；如果后续获得 montage 坐标，也可以换成 scalp-layout channel map。Panel B：128-sample epoch 被划分为 8 个时间窗后的 occlusion drop。Panel C：eye-feature permutation importance，按 mean Spearman drop 排序。Panel D 可选：代表性 high-surprisal 与 low-surprisal 行、best/worst prediction cases；原文样例需要简短且适合匿名审稿。  
> 数据来源：`results/tables/surprisal_blocked_fold0_channel_attention.csv`、`results/tables/surprisal_blocked_fold0_time_saliency.csv`、`results/tables/surprisal_blocked_fold0_eye_importance.csv` 和 `results/tables/surprisal_blocked_fold0_cases_*.csv`。该图需要支撑“解码信号分布在 EEG 时间/通道结构上，并伴随合理的眼动加工负荷特征”这一结论。

### 5.6 讨论

主要经验结论是清楚的：LLM surprisal 可以从中文自然阅读 EEG 中以小但稳定的秩相关被解码；眼动单独较弱，fusion 在 cross-validation 中没有稳定超过 EEG-only。这并不支持“高精度神经文本解码”的强声明。更稳妥的表述是：在 item-disjoint blocked evaluation 和多重泄露控制下，人类神经认知信号包含关于语言模型可预测性的可测信息。

本文仍有若干限制。第一，目标是行级的，因为 ChineseEEG 自然对齐到显示行；token-level 或 fixation-locked surprisal 会提供更细粒度分析。第二，当前因果语言模型是较小的 GPT-2-style 中文模型，更大的中文 LLM 可能产生更接近人类预期的目标。第三，fold 0 的 label-shuffled control 略高于 0，虽然远低于真实模型；后续可以加入更严格的 validation/test permutation。第四，当前 fusion gate 较简单，更强的 EEG-gaze temporal coupling 可能提升多模态互补性。

## 6. 结论与未来工作

本文提出了一个泄露控制的 CogAlign 实验，用于从中文自然阅读 EEG 与眼动信号解码 LLM surprisal。在 7 折 item-disjoint blocked CV 中，EEG-only 与 EEG+Eye 模型均达到约 0.19 的稳定 Spearman correlation，所有 fold 均为正。fold 0 控制实验确认模型显著高于 shuffled 与 label-shuffled controls，并且在 partialling out 文本长度和阅读时长后仍保留效应。相比之下，exact-row text identity retrieval 接近随机，仅作为负控报告。整体结果表明，中文自然阅读中存在适度但可复现的人类神经信号与语言模型可预测性对齐。

未来工作可以进一步使用 token-level 或 fixation-level surprisal、更大的中文 LLM、dual-heldout subject/item split，并测试更强的时序 EEG-gaze 融合机制是否能超过当前 EEG-only 信号。

## 作者贡献

双盲审稿阶段隐去。

## 致谢

双盲审稿阶段隐去。

## 参考文献

1. Hale, J. A probabilistic Earley parser as a psycholinguistic model. In: Proceedings of NAACL, pp. 159--166 (2001).
2. Levy, R. Expectation-based syntactic comprehension. *Cognition* 106(3), 1126--1177 (2008).
3. Mou, X., He, C., Tan, L., Yu, J., Liang, H., Zhang, J., Yan, T., Yang, Y.-F., Xu, T., Wang, Q., Cao, M., Chen, Z., Hu, C.-P., Wang, X., Liu, Q., Wu, H. ChineseEEG: A Chinese linguistic corpora EEG dataset for semantic alignment and neural decoding. *Scientific Data* 11, 550 (2024). https://doi.org/10.1038/s41597-024-03398-7
4. Hollenstein, N., Rotsztejn, J., Troendle, M., Pedroni, A., Zhang, C., Langer, N. ZuCo, a simultaneous EEG and eye-tracking resource for natural sentence reading. *Scientific Data* 5, 180291 (2018).
5. Pernet, C.R., Appelhoff, S., Gorgolewski, K.J., Flandin, G., Phillips, C., Delorme, A., Oostenveld, R. EEG-BIDS, an extension to the brain imaging data structure for electroencephalography. *Scientific Data* 6, 103 (2019).
6. Appelhoff, S., Sanderson, M., Brooks, T., Vliet, M., Quentin, R., Holdgraf, C., Chaumon, M., Mikulan, E., Tavabi, K., Hoechenberger, R., Welke, D., Brunner, C., Rockhill, A., Larson, E., Gramfort, A., Jas, M. MNE-BIDS: Organizing electrophysiological data into the BIDS format and facilitating their analysis. *Journal of Open Source Software* 4(39), 1896 (2019).
7. Devlin, J., Chang, M.-W., Lee, K., Toutanova, K. BERT: Pre-training of deep bidirectional transformers for language understanding. In: Proceedings of NAACL-HLT, pp. 4171--4186 (2019).
8. Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., Sutskever, I. Language models are unsupervised multitask learners. OpenAI technical report (2019).
9. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A.N., Kaiser, L., Polosukhin, I. Attention is all you need. In: Advances in Neural Information Processing Systems, pp. 5998--6008 (2017).
10. OpenNeuro. ChineseEEG dataset ds004952, version 1.2.2. https://doi.org/10.18112/openneuro.ds004952.v1.2.2

## 作者简介

双盲审稿阶段隐去。
