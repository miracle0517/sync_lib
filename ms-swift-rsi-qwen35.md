# 递归自我改进（RSI）的业界现状与代表框架

## 1 业界进展

### 1.1 什么是递归自我改进（RSI）

**递归自我改进（recursive self-improvement，RSI）**指一个系统运用现有能力改进自身，再由改进后的系统接手下一轮改进。“递归”体现在改进能力本身也可以成为改进的对象。比如，一个程序原本能提出几种算法并挑出最快的一种。如果它还能改写自己寻找算法的方法，那么下一轮，它就能用新方法继续寻找更好的算法，甚至再次改进这套方法。

STOP 研究把这个想法做成了实验。研究者先写了一个简单的优化器，让它调用语言模型生成多个程序版本，再按评测分数挑选。随后，他们把优化器自己的代码交给它改写，再让新旧优化器分别去优化其他程序。这样就能检验一个具体问题：**经历上一轮改写后，新优化器在后续任务上提出的改法是否更有效？** 这个实验里的变化发生在调用语言模型的优化器代码上，底层模型的权重保持固定。[STOP 论文](https://arxiv.org/abs/2310.02304)

理解相关工作时，可以先问“上一轮留下了什么，下一轮怎样用它”。图 1 列出了三种常见情形。程序演化把较好的代码留给下一轮修改，模型自适应可以把编写训练材料的经验写入权重，代理自修改则可以把改进后的工具交给下一代代理。区分这些变化，才能判断一条上升的曲线记录的是某个程序跑得更快，还是系统逐渐学会了怎样做出更好的改进。[SEAL 论文](https://arxiv.org/html/2506.10943v2) · [DGM 论文](https://arxiv.org/abs/2505.22954)

```mermaid
flowchart TD
    R["评测之后，下一轮继承什么？"]
    R --> P["程序演化"]
    R --> M["模型自适应"]
    R --> A["改进器自修改"]
    P --> P1["候选代码与评测历史"]
    M --> M1["学会生成训练材料的模型权重"]
    A --> A1["改写后的搜索程序或代理工具"]
    P1 --> P2["OpenEvolve、ShinkaEvolve"]
    M1 --> M2["SEAL"]
    A1 --> A2["STOP、DGM"]
```

*图 1　三类研究的分界在于下一轮继承什么。实际系统可以同时修改多种对象。*

### 1.2 从程序优化到递归实验

- **2023 年，研究者开始直接测试“改进器能不能改进自己”。** STOP 把一个很小的程序优化器交给它自己改写，再用新旧两版去优化别的程序。这种实验把“做出一道题”和“改进解题方法”拆成了两个可以分别测量的问题。[STOP 原论文](https://arxiv.org/abs/2310.02304)
- **2025 年出现了三种可复查的实验。** MIT 的 SEAL 用闭卷问答测模型能否学会给自己编写教材。Sakana AI 等团队用 Darwin Gödel Machine（DGM）观察代码代理能否改进自己的编辑工具。Google DeepMind 的 AlphaEvolve 则将程序演化用于 Gemini 训练，一处矩阵乘法内核提速 23%，最终整次训练耗时减少约 1%。这个工业案例尤其说明，算子速度和端到端训练速度是两个量。[SEAL 论文](https://arxiv.org/html/2506.10943v2) · [DGM 论文](https://arxiv.org/abs/2505.22954) · [DeepMind 技术说明](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/)
- **到 2026 年，产业应用和递归实验各有进展。** DeepMind 在一周年回顾中披露，AlphaEvolve 已经常用于下一代训练设备的设计优化。研究界则开始让更新后的系统真正接手下一轮工作。11 月的 RSI-Env 预印本保留了每次模型与代理程序的版本，因此可以区分哪一轮改了程序、哪一轮训练了权重，以及另一项能力是否同时退步。[DeepMind 一周年回顾](https://deepmind.google/blog/alphaevolve-impact/) · [RSI-Env 预印本](https://arxiv.org/html/2611.01736)

## 2 SEAL 与 OpenEvolve

### 2.1 两种反馈回路

```mermaid
flowchart TD
    subgraph SEAL
        S1["模型生成多份自编辑指令"] --> S2["逐份应用，分别微调模型"]
        S2 --> S3["用下游任务评测各份指令"]
        S3 --> S4["用筛出的指令训练生成策略"]
        S4 --> S1
    end
    subgraph OpenEvolve
        O1["从程序库选父代与参考实现"] --> O2["语言模型生成候选代码"]
        O2 --> O3["评测器运行候选并打分"]
        O3 --> O4["把代码和评测结果写回程序库"]
        O4 --> O1
    end
```

*图 2　两者都利用上一轮的结果。OpenEvolve 得知哪段程序表现好，SEAL 得知哪份材料能让接受训练的模型表现好。* [OpenEvolve 机制文档](https://github.com/algorithmicsuperintelligence/openevolve/blob/main/docs/how-it-works.md) · [SEAL 方法](https://arxiv.org/html/2506.10943v2)

### 2.2 SEAL 怎样学习给自己编写训练材料

给模型一段新知识，随后拿走原文，让它闭卷回答问题。MIT 的 SEAL（Self-Adapting Language Models）把中间的学习过程也交给模型参与。它可以从原文推导出几条独立陈述，把这些推论连同原文作为微调材料。论文把模型写给自己的材料或更新指令称为 *self-edit*。在少样本任务中，一条指令还可以指定数据增强方式和学习率。[SEAL 官方实现](https://github.com/Continual-Intelligence/SEAL) · [论文 §3](https://arxiv.org/html/2506.10943v2)

#### 2.2.1 一轮训练中的两次更新

1. **为同一段原文写出多份教材。** 当前模型读到段落后采样多份 self-edit。论文图 5 的原文写到 Trio 部族用手持 GPS 绘制祖地。有的生成材料笼统地说遥感有助于保护土地，有的还写到了 GPS 与绘图。哪一份最能帮助模型记住具体事实，要通过下一步来检验。[SEAL 论文图 5](https://papers.nips.cc/paper_files/paper/2025/file/6b41e04c41726e2a60e456d0a2b961ab-Paper-Conference.pdf#page=8)
2. **内层更新检验每份教材。** 从相同起点出发，为每个候选单独训练一个临时 LoRA 适配器，再拿走原文，让适配后的模型闭卷作答。例如，问“哪个部族用 GPS 绘图”时，图 5 展示的前两个版本都答错了部族，第二轮策略写出的材料让模型答出了 Trio。下游题目的得分就成了教材的反馈。[SEAL 方法 §3.2](https://arxiv.org/html/2506.10943v2#S3.SS2) · [论文图 5](https://papers.nips.cc/paper_files/paper/2025/file/6b41e04c41726e2a60e456d0a2b961ab-Paper-Conference.pdf#page=8)
3. **外层更新训练编写教材的策略。** 知识实验一轮取 50 段，每段生成 5 份候选，每份用 3 个随机种子重复内层实验。每段取平均成绩最高的一份，得到 50 对“原提示、优胜回答”。ReST-EM 用这批样本做监督微调，提高模型下次生成类似材料的概率。进入下一轮的是更新后的生成策略，临时适配器的作用是为这一轮的材料评分。[SEAL 附录 B.2](https://arxiv.org/html/2506.10943v2#A2.SS2)

在官方实现中，可以沿着四个入口追踪这两次更新。`TTT_server` 训练临时适配器并回答问题，`query_server` 提交单段实验，`build_SFT_dataset.py` 将评测结果整理成外层训练样本，`train_SFT.sh` 执行策略更新。这样可以分别检查某份教材的闭卷成绩，以及用优胜教材训练后下一轮写出了什么。[知识学习实现说明](https://github.com/Continual-Intelligence/SEAL/blob/main/general-knowledge/README.md)

#### 2.2.2 SQuAD 闭卷问答与多段知识学习

作者把阅读理解数据集 SQuAD 改成闭卷问答。单段实验为每个段落独立训练适配器，再汇总留出集 200 段、974 道题的答题结果，由 GPT-4.1 对照参考答案判分。图 3 将“增加合成材料”和“训练材料生成策略”这两步的收益分开。[评测设置](https://arxiv.org/html/2506.10943v2#A2.SS4)

```mermaid
xychart-beta
    title "Qwen2.5-7B 单段闭卷问答准确率"
    x-axis ["仅用原文", "初始策略", "外层第一轮", "外层第二轮"]
    y-axis "准确率（%）" 0 --> 50
    bar [33.5, 39.7, 43.7, 47.0]
```

*图 3　仅用原文微调为 33.5%。加入初始策略写的推论后为 39.7%，外层第一轮为 43.7%，第二轮为 47.0%。固定“生成推论”的提示后，策略学习贡献了 7.3 个百分点。* [附录表 10](https://arxiv.org/html/2506.10943v2#A2.T10)

作者也把许多段落及其合成材料合并，对 Qwen2.5-7B 做一次全参数继续预训练，再用这些段落对应的问题进行闭卷评测。下表每列是一种训练与评测设置，数值均为准确率。[SEAL 表 2](https://arxiv.org/html/2506.10943v2#S4.T2)

| 提供给模型的训练材料 | 单段独立适配 | 200 段合并训练 | 2,067 段合并训练 |
| --- | ---: | ---: | ---: |
| 基座模型，未做适配 | 32.7% | 32.7% | 29.0% |
| 仅用原文 | 33.5% | 36.0% | 31.2% |
| 原文与初始 Qwen 策略生成的推论 | 39.7% | 50.6% | 43.4% |
| 原文与 GPT-4.1 生成的推论 | 46.3% | 59.4% | 49.2% |
| 原文与 SEAL 策略生成的推论 | **47.0%** | **58.2%** | **46.4%** |

例如，在 200 段合并训练设置中，每段采样 5 份材料。SEAL 超过初始 Qwen 策略 7.6 个百分点，GPT-4.1 提供材料时又高出 SEAL 1.2 个百分点。单段和多段同时改变了采样方式和参数更新范围，因此比较材料生成方法时应沿同一列读数。[SEAL 结果 §4.2](https://arxiv.org/html/2506.10943v2#S4.SS2)

#### 2.2.3 ARC 实验中模型怎样选择训练方法

ARC 每题给出几对输入、输出网格，要求推断一个新网格的输出。这里的 self-edit 是一份训练配置。Llama-3.2-1B-Instruct 可以选择旋转、翻转等数据增强方式，也可指定学习率、训练轮数，以及只在输出 token 上还是在整个序列上计算损失。系统执行这份配置、用 LoRA 做测试时训练，再检查适配后的模型能否生成正确网格。[SEAL 方法 §3.2](https://arxiv.org/html/2506.10943v2#S3.SS2) · [少样本任务实现](https://github.com/Continual-Intelligence/SEAL/tree/main/few-shot)

作者筛出人工配置可解的 11 道训练题和 8 道留出题。在每道训练题上采样 15 份配置，保留能解对且适配耗用至多 375 个梯度步的配置。评测时，每道留出题独立尝试 5 份配置。SEAL 有 **29/40 份配置成功（72.5%）**，未经外层训练的策略为 20%。单靠上下文示例的基线为 0%，人工选定的配置为 100%。这里的 72.5% 衡量一次配置成功的概率，样本来自这 8 道筛选过的题。[SEAL 表 1](https://arxiv.org/html/2506.10943v2#S4.T1) · [附录 A.2–A.3](https://arxiv.org/html/2506.10943v2#A1.SS2)

#### 2.2.4 评测成本与知识遗忘

知识实验每轮需要 `50 × 5 × 3 = 750` 次内层适配与评测，作者报告这部分在两张 H100 上约耗时 6 小时。它还要求每段训练材料都配有能判分的问题。面对日常文档或交互记录，怎样针对新材料构造可靠的考题，会直接决定这套反馈机制能否运行。[SEAL 附录 B.5](https://arxiv.org/html/2506.10943v2#A2.SS5) · [局限](https://arxiv.org/html/2506.10943v2#S5)

连续学习还涉及知识保留。研究者让模型依次学习新段落，每次更新后重测先前的题目，发现旧段落的表现随之后的编辑退化。要衡量长期自适应，除了记录新段落学会了多少，还应同时记录旧段落在第几轮开始遗忘。[SEAL 图 6](https://arxiv.org/html/2506.10943v2#S5)

### 2.3 OpenEvolve 怎样用实测结果改进程序

OpenEvolve 是社区借鉴 AlphaEvolve 思路开发的开源框架。一项实验从三样东西开始：能运行的初始程序、独立的评测器、描述任务和搜索预算的配置。以推理内核为例，初始程序实现一个已有算子，评测器检查数值正确性并测解码吞吐，配置决定可用模型和迭代次数。语言模型可以全程固定权重，每一轮的经验保存在代码、程序之间的父子关系和实测记录里。[官方仓库](https://github.com/algorithmicsuperintelligence/openevolve) · [MLX 示例](https://github.com/algorithmicsuperintelligence/openevolve/blob/3c51b473eb5abd37c565a30f3cb441025ebede8c/examples/mlx_metal_kernel_opt/README.md)

#### 2.3.1 一轮搜索怎样产生候选程序

1. **选一个父代，另取参考程序。** 父代是本轮要改写的代码。程序库还可取出表现好或写法有差异的实现。提示词把父代、参考实现、已有指标和可用的评测反馈交给模型。于是模型既看得到上轮慢在哪里，也看得到另一条分支尝试过什么。[搜索主循环](https://github.com/algorithmicsuperintelligence/openevolve/blob/3c51b473eb5abd37c565a30f3cb441025ebede8c/openevolve/process_parallel.py) · [提示配置](https://github.com/algorithmicsuperintelligence/openevolve/blob/3c51b473eb5abd37c565a30f3cb441025ebede8c/configs/default_config.yaml)
2. **生成可执行的变体。** 默认让模型输出 `SEARCH/REPLACE` 修改块，系统在父代中找到对应片段并应用修改。配置也可以要求完整重写。每个成功构造的子代都能追溯到它修改的父代，便于事后比较具体哪一处发生了变化。[候选生成实现](https://github.com/algorithmicsuperintelligence/openevolve/blob/3c51b473eb5abd37c565a30f3cb441025ebede8c/openevolve/process_parallel.py)
3. **运行独立评测器。** 评测器接收候选程序的文件路径，返回数值指标，也可以附带错误日志等信息。若实现了分阶段评测，可以先检查能否编译、输出是否正确，通过后再跑耗时的性能基准。实验可用 `combined_score` 对候选排序，同时保留各分项供人和后续模型检查。[评测器实现](https://github.com/algorithmicsuperintelligence/openevolve/blob/3c51b473eb5abd37c565a30f3cb441025ebede8c/openevolve/evaluator.py)
4. **保存结果，开始下一轮。** 程序库记录代码、父代标识、代数和指标。下一轮再次选父代时，成功的修改有机会被继续改进，另一条分支也可能因为保留了不同做法而被选中。[程序库实现](https://github.com/algorithmicsuperintelligence/openevolve/blob/3c51b473eb5abd37c565a30f3cb441025ebede8c/openevolve/database.py)

#### 2.3.2 程序库怎样保留不同的解法

程序库采用 MAP-Elites。可以把它理解为一张按程序特征划分的网格。特征决定候选落在哪个格子，适应度决定谁代表这个格子。若两个候选落在同一格，较好的候选可以替换原有代表。一个整体排名靠后的候选，若占据此前空缺的格子，也有机会留下。默认特征包括代码长度和代码差异，任务作者也可以让评测器返回更贴近问题的特征。[网格更新实现](https://github.com/algorithmicsuperintelligence/openevolve/blob/3c51b473eb5abd37c565a30f3cb441025ebede8c/openevolve/database.py#L604-L635) · [特征与选择配置](https://github.com/algorithmicsuperintelligence/openevolve/blob/3c51b473eb5abd37c565a30f3cb441025ebede8c/openevolve/config.py#L345-L377)

“岛”是另一层组织方式。默认用 5 个子种群分头搜索，再按配置周期迁移部分候选。这样，一种早期得分较低的写法可以先在本岛演化，之后再向其他岛提供参考。对内核优化而言，特征怎么选也会影响保留哪些路线。两段代码长度相近，却可能使用完全不同的访存方式。MLX 案例的作者据此提出用分块策略、向量化宽度等特征来描述候选，这是复盘中的改进建议。[岛与迁移实现](https://github.com/algorithmicsuperintelligence/openevolve/blob/3c51b473eb5abd37c565a30f3cb441025ebede8c/openevolve/database.py) · [MLX 实验复盘](https://github.com/algorithmicsuperintelligence/openevolve/blob/3c51b473eb5abd37c565a30f3cb441025ebede8c/examples/mlx_metal_kernel_opt/EVOLUTION_ANALYSIS.md)

#### 2.3.3 MLX 内核的四场景复测

这项实验在 Apple Silicon 上运行 Qwen3-0.6B-bf16，让候选注意力内核与原生 MLX 实现比较。最初的基准在子进程里运行，父进程替换的内核没有随之载入，导致计时可能测到原生路径。维护者随后在子进程里显式启用候选内核，把正确性校验改成实际推理使用的 bf16，并对齐 16 个查询头、8 个键值头的配置。这些修正使每个速度数字都能对应到真正被测试的代码。[评测修复记录](https://github.com/algorithmicsuperintelligence/openevolve/pull/377)

```mermaid
xychart-beta
    title "候选内核的相对解码吞吐（原生 MLX = 100）"
    x-axis ["短上下文", "代码生成", "长上下文", "长输出", "四场景均值"]
    y-axis "相对吞吐指数" 0 --> 115
    bar [106.9, 99.6, 84.1, 96.6, 96.8]
    line [100, 100, 100, 100, 100]
```

| 推理场景 | 原生 MLX（token/s） | 最佳候选（token/s） | 报告的相对变化 |
| --- | ---: | ---: | ---: |
| 短上下文 | 59.1 | 63.1 | +6.9% |
| 代码生成 | 58.3 | 58.1 | −0.4% |
| 长上下文 | 54.7 | 46.0 | −15.9% |
| 长输出 | 48.0 | 46.4 | −3.4% |
| 四场景均值 | 55.0 | 53.4 | **−3.2%** |

*图 4　横线表示各场景的原生 MLX 吞吐，只有短上下文的柱子超过横线。表中百分比沿用原报告，末列均值按四个场景的相对变化汇总。* [MLX 分场景数据](https://github.com/algorithmicsuperintelligence/openevolve/blob/3c51b473eb5abd37c565a30f3cb441025ebede8c/examples/mlx_metal_kernel_opt/EVOLUTION_ANALYSIS.md)

修正后共评测 25 个候选，其中 8 个在 bf16 下编译失败。初始候选平均落后原生实现 11.5%，第 23 轮找到的最佳候选将差距收窄至 3.2%。最大上下文压力测试因设备内存限制未纳入。这里测的是推理时的解码吞吐，第一节 AlphaEvolve 案例中的 1% 则是训练总耗时的降幅。[MLX 实验记录](https://github.com/algorithmicsuperintelligence/openevolve/blob/3c51b473eb5abd37c565a30f3cb441025ebede8c/examples/mlx_metal_kernel_opt/EVOLUTION_ANALYSIS.md)

#### 2.3.4 怎样判断搜索有没有取得进步

有三种不同的比较。拿候选和父代比，回答“这一步修改有没有用”。拿候选和原生基线比，回答“替换现有实现值不值得”。把候选放到不同负载上复测，回答“收益适用于哪些输入”。MLX 案例在第一种比较中取得进展，在第二种比较中仍整体落后，在第三种比较中暴露出长上下文的退化。聚合分数适合程序库选候选，逐场景的吞吐和正确性记录则让人判断是否值得采用。[实验复盘](https://github.com/algorithmicsuperintelligence/openevolve/blob/3c51b473eb5abd37c565a30f3cb441025ebede8c/examples/mlx_metal_kernel_opt/EVOLUTION_ANALYSIS.md)

这也划出了与 RSI 的关系。固定模型和评测器，仍然可以通过继承程序及其得分优化代码。若要证明生成代码的模型也学会了优化，需要另测它面对新问题时的表现。工程上还要考虑修改范围，常规接口围绕单个候选程序，多文件协同修改需要组织成评测器能运行的整体。[评测接口](https://github.com/algorithmicsuperintelligence/openevolve/blob/3c51b473eb5abd37c565a30f3cb441025ebede8c/openevolve/api.py) · [维护者关于多文件演化的说明](https://github.com/algorithmicsuperintelligence/openevolve/issues/413)

## 3 其他代表框架

### 3.1 ShinkaEvolve 减少重复的程序评测

Sakana AI 的 ShinkaEvolve 同样让语言模型改写程序，工作重点是如何用好有限的评测次数。框架在已有高分程序与探索较少的父代之间分配机会，用代码向量识别近似候选，并根据各提案模型过去的贡献调整调用比例。在单位正方形中放置 26 个互不相交的圆、尽量增大半径总和的实验里，作者报告系统在 150 次程序评测内找到了超过此前记录的构造。[ShinkaEvolve 原论文](https://arxiv.org/html/2509.19349v1) · [开源实现](https://github.com/SakanaAI/ShinkaEvolve)

**优点**在于减少昂贵的重复评测，论文消融实验也观察到新颖性过滤相对无过滤的收益。**局限**在于任务仍依赖人工定义的目标和验证器，探索参数跨任务也需要调整。150 次评测是圆装填问题上的记录，其他任务中一次评测所需的时间和信息量可能相差几个数量级。[ShinkaEvolve §5–6](https://arxiv.org/html/2509.19349v1)

### 3.2 R-Zero 的出题模型与解题模型

R-Zero 从同一基础模型初始化两个角色。出题者从解题者多次作答的分歧中寻找难度适中的数学题，解题者以多数答案作为伪标签进行强化学习。解题者更新以后，原本难度适中的题可能已经变容易，出题者随之调整。它的**优点**是题目难度可以跟着当前能力变化，而且训练题与标签都能在循环中生成。[R-Zero 论文](https://arxiv.org/html/2508.05004v3) · [开源实现](https://github.com/Chengsong-Huang/R-Zero)

```mermaid
---
config:
    theme: base
    themeVariables:
        xyChart:
            plotColorPalette: "#4b82b9"
---
xychart-beta
    title "R-Zero 在 Qwen3-4B-Base 上的数学基准均分"
    x-axis ["基座", "第一轮", "第二轮", "第三轮", "第四轮"]
    y-axis "均分" 40 --> 50
    line [42.58, 48.06, 48.44, 49.07, 46.52]
```

| 训练阶段 | 基座 | 第一轮 | 第二轮 | 第三轮 | 第四轮 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 数学基准均分 | 42.58 | 48.06 | 48.44 | 49.07 | 46.52 |

*图 5　第三轮至第四轮下降了 2.55 分。基座与前三轮取论文表 1，第四轮取表 6。基座采用作者所报 AVG 42.58，按表 1 展示的七项基座分数简单平均则为 39.51。* [R-Zero 表 1、表 6](https://arxiv.org/html/2508.05004v3)

**局限**是多数答案也可能一起出错。题目越来越难时，伪标签未必还能提供可靠的监督。作者在实验后段观察到伪标签准确率和解题表现都下降。图 5 保留了第四轮，这一点很重要：同一组实验既记录了连续三轮的进步，也记录了继续训练后的一次回落。[R-Zero §5](https://arxiv.org/html/2508.05004v3)

### 3.3 STOP 改写自己的搜索程序

微软研究院等团队的 STOP（Self-Taught Optimizer）从一个简短的优化器开始。它会让语言模型生成若干改法，按效用函数为候选打分。研究者把这个优化器本身也作为输入，生成的新版本便可以改变后续的搜索方式，例如尝试不同的候选生成和保留策略。底层语言模型的权重保持固定。[STOP 论文](https://arxiv.org/abs/2310.02304) · [开源实现](https://github.com/microsoft/stop)

这种设计的**优点**是可以直接检验改进方法能否迁移。研究者拿演化后的优化器去做五项新任务，其中一项无噪声奇偶预测任务上，它产生的下游程序平均得分为 81.7%，种子优化器为 59.3%。**局限**是主要演化实验和迁移任务都是能快速打分的小型算法题。论文展示了搜索策略的变化，尚难据此估计它在大型软件项目上的表现。[STOP 表 1](https://arxiv.org/pdf/2310.02304#page=6)

### 3.4 Darwin Gödel Machine 改造代码代理工具

DGM 固定底层模型的权重，把代码代理的工具和工作流程放入可编辑范围。实验中的代理把“读取整个文件”改成按行查看，还演化出多次尝试后复核补丁的流程。每次修改都留下带成绩的代理版本，此后可以从不同祖先继续探索。**优点**是早期版本中即使有暂时拖累分数的改动，后代仍有机会把它发展成有用的工具。作者在 80 轮实验后，把初始代理和找到的最佳代理放到完整 Polyglot 编程基准上重测，解题率从 14.2% 提升到 30.7%。[DGM 论文 §4.4](https://arxiv.org/html/2505.22954v1#S4.SS4) · [开源实现](https://github.com/jennyzzt/dgm)

它的**局限**来自评价对象。Polyglot 测的是代理解决编程题的能力。要进一步测量“它是不是更会改造下一代代理”，还需要让不同版本在相同预算下各自主持下一轮改进。保存整个谱系让研究者看得见分支和退步，但谱系中历代最佳分数的上升，本身回答不了后一个问题。[DGM 实验设计与讨论](https://arxiv.org/html/2505.22954v1)

### 3.5 RSI-Env 让更新后的系统接手下一轮

2026 年 11 月公开的 RSI-Env 是一个研究环境。它允许系统修改代理程序、训练模型，并把实验记录交给下一代。独立控制器负责评测和版本管理。在论文的知识任务中，初始系统在固定的 500 道 SimpleQA 题目上得到 82.0%。第一次只改代理程序，得分升至 85.0%。更新后的系统接着构造了 48 条训练样本、更新权重，得分达到 88.0%。这三个数都是三次作答的平均准确率。[RSI-Env 预印本 §3、图 4](https://arxiv.org/html/2611.01736)

这种设计的**优点**是能追溯每次更新，并观察后继系统是否真的接手了工作。**局限**是进步分布得很不均匀。同一条知识任务实验线上，科学推理基准 GPQA Diamond 的准确率从 65.2% 降到 53.0%。两次接续更新是一个具体的递归案例，其收益能否跨任务保留仍是开放问题。[RSI-Env 表 1](https://arxiv.org/html/2611.01736)

## 4 在 ms-swift 训练中怎样衡量改进

### 4.1 区分训练加速与优化能力提升

以 ms-swift 在 NPU 上对 Qwen3.5-35B-A3B 做纯文本全参数 SFT 为例。程序演化产生的结果可以是一段样本分组代码，观察量是训练语义一致时的非填充 tokens/s、固定任务耗时和 NPU 卡时。模型自适应产生的结果则可能是一份更新后的代码生成模型，观察量变成它在未见过的训练瓶颈上能写出多少正确、有效的补丁。一次训练变快和提出补丁的能力提高，对应两组不同的数据。[ms-swift NPU 支持文档](https://swift.readthedocs.io/zh-cn/v4.6/BestPractices/NPU-support.html) · [SEAL 方法](https://arxiv.org/html/2506.10943v2)

例如，可以给 OpenEvolve 一段初始分组程序，让它搜索不同的样本组合方式。比较时固定数据、训练步数、硬件和精度，核对哪些 token 参与损失计算，再测短序列和长序列上的有效吞吐。若要检验 SEAL 式的策略学习，则需要额外留出一组未参与策略训练的瓶颈，让更新前后的模型用相同的提案数和设备预算逐一产生、测试补丁。前者回答“这个程序省了多少卡时”，后者回答“同样的尝试次数下，新策略能多解决几个瓶颈”。这是可设计的对照实验。

### 4.2 解读 MFU 与端到端收益

**MFU（模型算力利用率）**衡量的是被测训练作业。它将一段时间内完成的有效模型前向、反向计算量，除以同一时间内所有训练设备按相应精度可提供的理论峰值计算量。Qwen3.5-35B-A3B 总参数约 35B，每个 token 约激活 3B，语言层同时包含 Gated DeltaNet 和门控全注意力。把它当作 35B 稠密模型会高估分子，只用激活参数量也会漏掉与序列长度相关的计算。本次查阅的公开材料中，尚无 SEAL 或 OpenEvolve 用于这套模型与框架的端到端 MFU 实测。图中的问答准确率、数学分数和推理吞吐，各自保留了原实验的含义。[MFU 定义](https://arxiv.org/html/2204.02311) · [Qwen 官方模型卡](https://huggingface.co/Qwen/Qwen3.5-35B-A3B)
