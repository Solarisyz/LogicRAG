# 基于子问题分解和依赖关系建模的 Multi-hop QA RAG 流程复现与召回缓存优化方案实现

## 一、摘要

多跳问答（Multi-hop Question Answering）通常要求模型整合分散于多个文档中的事实证据。由于后续检索的目标往往依赖于前序步骤所获取的中间结果，单次检索难以覆盖完整的证据链。针对这一挑战，已有研究提出了多种解决方案：部分工作采用多跳稠密检索策略逐步获取有关证据（Xiong et al., 2021），另有研究通过 IRCoT 框架交替执行推理和检索以实现动态信息补全（Trivedi et al., 2023）。近期提出的 LogicRAG 进一步将原始问题分解为若干子问题，并且借助有向无环图（DAG）显式建模子问题间的依赖关系，从而为检索顺序的规划与中间答案的有效传递提供结构化依据（Chen et al., 2025）。

本文复现了 LogicRAG 的子问题分解、依赖建图、逐节点检索、滚动摘要与动态补查流程，并在此基础上引入单题召回缓存。节点就绪后，系统先从本题此前召回的片段中检索候选证据。证据足以回答当前目标且引文通过校验时，系统直接复用这些片段。缓存未命中时，系统回退到全库检索。这一机制通过复用已有证据减少全库检索调用，从而降低 RAG 的检索开销。

在 HotpotQA 和 2WikiMultiHopQA 的首批 100 道题上，无缓存复现组的精确匹配率（EM）和词元级 F1 均高于无检索组。在两批共 300 道题的配对实验中，启用缓存使全库检索从 687 次降至 659 次，减少 4.08%。与此同时，EM 从 65.33% 升至 66.33%，F1 从 74.06% 升至 74.91%。

[代码仓库](https://github.com/Solarisyz/LogicRAG/)

**关键词**　多跳问答、检索增强生成、依赖 DAG、滚动摘要、召回缓存

## 二、相关工作

多跳问答要求系统从多份文档中获取证据，并用中间结果指导后续检索。GoldEn Retriever 根据已读证据生成下一轮查询 (Qi et al., 2019)，而 RAG 将外部文档检索与答案生成纳入同一框架 (Lewis et al., 2020)。在多轮检索方面，多跳稠密检索将已召回段落与原问题一起编码，为下一跳提供线索 (Xiong et al., 2021)。IRCoT 用中间推理步骤引导检索，Iter-RetGen 则利用阶段性生成结果补充下一轮查询的线索 (Shao et al., 2023; Trivedi et al., 2023)。随着证据组织成为研究重点，HippoRAG 系列与 HEAR-RAG 分别借助知识图谱和证据超图连接跨文档事实 (Gutiérrez et al., 2024; Gutiérrez et al., 2025; Lv et al., 2026)，GroundRAG 进一步将证据验证纳入推理过程 (Hao et al., 2026)。从查询规划角度看，子问题分解与候选重排有助于覆盖互补证据 (Ammann et al., 2025)。Q-DREAM 与 SDRAG 将子问题间的依赖纳入检索规划 (Wang et al., 2026; Ye et al., 2025)，LogicRAG 则在推理时为每道题构建依赖 DAG，并利用前置子问题的答案指导后续检索 (Chen et al., 2025)。

多轮检索带中前一步召回的片段可能已包含后续子问题需要的事实。Mnemosyne 同时维护查询到文档和实体到文档的缓存，并调整查询顺序，提高已有文档被复用的机会 (Du et al., 2026)。IndexRAG 从索引侧降低在线检索开销，在建索引时识别跨文档的桥接实体，并将相关桥接事实整理为可独立召回的条目 (Bao & Shi, 2026)。本研究以 LogicRAG 的核心流程作为 RAG 框架，通过引入单题召回缓存机制，进一步降低检索开销，提高 QA 效率。

## 三、原始 RAG 框架

本文以 LogicRAG 的核心流程为复现对象 (Chen et al., 2025)。框架由问题分解与依赖建图、拓扑排序与节点检索、证据提取与滚动摘要三个模块组成。

### 问题分解与依赖建图

LogicRAG 在推理阶段将输入问题分解为若干事实性子问题，并以有向无环图表征子问题之间的逻辑依赖 (Chen et al., 2025)。记依赖图为 $G=(V,E)$，其中 $V=\{q_1,\ldots,q_n\}$ 为子查询节点集合。若构造 $q_i$ 的检索查询需要使用 $q_j$ 的答案，则在 $E$ 中加入从 $q_j$ 指向 $q_i$ 的有向边。


### 拓扑排序与节点检索

LogicRAG 通过拓扑排序约束子查询的处理顺序，使前置节点的答案可用于构造后继节点的查询 (Chen et al., 2025)。在本文实现中，调度器沿拓扑顺序选择尚未执行且所有前置答案均已确认的节点。前置答案缺失的节点暂缓执行，满足就绪条件的其他分支可以继续处理。

设 $s_i$ 为节点 $q_i$ 的查询模板，$a_j$ 为前置节点 $q_j$ 已确认的答案，$B$ 和 $R_6$ 分别为查询绑定操作和返回前六个段落的全库检索操作。对于就绪节点 $q_i$，绑定后的查询 $\widetilde{q}_i$ 及其召回结果 $C_i$ 为

$$
\widetilde{q}_i = B\!\left(s_i, \{(q_j,a_j) \mid (q_j,q_i)\in E\}\right),
\qquad C_i = R_6(\widetilde{q}_i).
$$

绑定操作将前置答案代入对应占位符。若子查询声明了依赖但未使用占位符，程序将相应答案附加到查询文本末尾。每个就绪节点独立发起检索，检索器按 BM25 与语义相似度的融合分数对候选段落排序。

### 提取证据并更新滚动摘要

LogicRAG 将新召回的证据与上一轮记忆共同交给 LLM，逐轮提炼与原问题相关的事实 (Chen et al., 2025)。本文沿用这一滚动更新机制，并独立保存历轮召回的原文及其检索轮次和排名。构造当前轮的取证上下文时，程序将本轮段落置于历史段落之前，并按段落标识去重。

LLM 综合原问题、当前目标、已确认的子答案、上一轮摘要和取证上下文，在一次调用中返回证据充分性判定、候选子答案、原文引句与更新后的摘要。程序根据段落标识核验引句是否出自对应的原文。当模型判定证据充分、候选答案非空且至少有一条引文通过核验时，程序才将子答案写入已解析节点的状态。证据不足时，已取得的部分事实仍可纳入摘要，并可据此提出针对缺失事实的补查查询。后续的充分性判断和最终作答可同时使用滚动摘要与历轮召回原文。

![图 1　无缓存 LogicRAG 复现流程](figures/logicrag-baseline.png)

*图 1　无缓存组的逐节点检索与补查流程。*

如图 1 所示，系统接收原问题后，先生成子问题及其依赖图，再逐个检索当前可执行的节点，并在每轮取证后更新滚动摘要。若某个节点缺少必要事实，模型可提出针对缺口的查询，由程序登记为待执行补查。当没有就绪节点或待执行补查时，模型判断当前证据能否回答原问题，必要时提出原题级补查。经校验的补查重新进入检索和取证流程。证据充分或没有有效的补查可执行时，模型根据已确认的子答案、滚动摘要和召回原文生成简短英文答案。若已有证据无法支持答案，模型可输出 `noanswer`。程序在日志中记录停止原因和未解决节点。

## 四、基于召回缓存的改进方法

多跳问答的前序检索有时会一并召回后续子问题所需的证据。本文在逐节点执行流程中引入单题召回缓存，使此前获得的片段可以在同一道题的后续节点和补查中复用。已有片段能够支持当前目标时，系统直接用这些证据作答。仍有证据缺口时，系统查全库补充材料，并将新召回的片段纳入后续可复用的范围。由此，系统可以减少为已有证据再次访问全库的次数。

### 4.1 召回片段库与缓存目录

召回片段库存放当前题从全库检索获得的段落原文，并保留各片段的召回记录。同一片段重复召回时，原文只保存一份，各轮召回记录继续保留。

缓存目录记录当前题可复用的片段，并将其关联到全库共享的检索索引，以便用当前查询对这些片段重新评分。目录与片段库通过段落标识对应。每次全库检索后，系统将召回结果写入片段库，并为新片段建立目录项。查缓存时，系统通过目录确定候选，再从片段库取得对应原文。

完成单题作答后，同步清空缓存目录和召回片段库。

### 4.2 节点就绪后先查缓存，未命中时查全库

![图 2　加入单题召回缓存的 LogicRAG 流程](figures/logicrag-recall-cache.png)

*图 2　在图 1 的查询形成与全库检索之间加入缓存候选检索及证据判定。*

节点就绪并形成查询后，系统优先检索本题的缓存片段。排序采用 BM25 衡量词项匹配，以向量余弦相似度衡量语义匹配。两路得分归一化后加权融合 (Bruch et al., 2023)，系统选取融合得分最高的 Top-3 片段，将对应原文交给 LLM 作答。

收到候选片段后，LLM 判断它们是否足以回答当前目标。证据充分且引文通过核验时，系统采纳子答案，更新节点状态和滚动摘要，并跳过本轮全库检索。若缓存为空或候选证据未能支持作答，系统使用当前查询检索全库。

## 五、实验

### 5.1 数据、对照组与指标

使用 LogicRAG (Chen et al., 2025) 发布的 HotpotQA (Yang et al., 2018) 与 2WikiMultiHopQA (Ho et al., 2020) 问题文件和对应共享语料。每库使用固定种子 42 抽取首批 50 道正式题，另有 5 道联调题。第二批每库各新增 100 道，排除首批和联调题，并对归一化题面去重。两批共 300 道不同题目。实验采用 Windows、Python 3.12、CPU MiniLM ONNX 和 Qwen API 的 `qwen3.8-flash`，生成温度为 0，关闭思考模式。

| 组别 | 执行方式 | 评测范围 |
|---|---|---|
| A · 无检索 QA | 仅向同一模型提供原问题 | 首批 100 题 |
| B · 无缓存复现 | 运行第三节框架，按节点执行全库 Top-6 | 两批合计 300 题 |
| C · 召回缓存版 | 缓存 Top-3 判定，未命中回退全库 Top-6 | 两批合计 300 题 |

C 逐题复用 B 的初始 DAG，B 和 C 共用语料、模型、全库预算及混合权重。EM 按归一化后的答案与标准答案做精确匹配，F1 基于词元重叠逐题计算后取平均。每调用一次全库混合检索记 1 次，初查和补查均计入。每题净节省量为 `Δ = B 组全库次数 − C 组全库次数`，总节省比例以 B 组全库检索次数为分母。

### 5.2 首批三组问答结果

*表 1　首批每库 50 题的答案 EM / F1（%）。*

| 数据集 | A · 无检索 QA | B · 无缓存复现 | C · 有缓存 |
|---|---:|---:|---:|
| HotpotQA | 24.00 / 27.47 | 60.00 / 67.57 | 60.00 / 67.37 |
| 2WikiMultiHopQA | 36.00 / 37.74 | 66.00 / 74.11 | 70.00 / 78.91 |

在相同模型和题目上，无缓存复现组（B）的 EM 和 F1 均高于无检索组（A）。HotpotQA 的 EM 和 F1 分别提高 36.00 和 40.10 个百分点，2WikiMultiHopQA 分别提高 30.00 和 36.37 个百分点。对 100 道题逐题比较，B 组将 A 组答错的 38 道题答对，同时有 5 道题由对变错，净多答对 33 道题。

无检索组直接根据原问题生成答案。复现组先为各子问题检索证据，再用已确认的子答案约束后续查询。例如，在询问 Sancho Ramírez 的外祖母是谁时，无检索组回答 Sancha of Aragon。复现组先检索到其母亲 Ermesinda of Bigorre，再将这个名字代入后继查询，找到 Ermesinda 的母亲 Garsenda，最终给出与标准答案一致的结果。这个案例说明，逐节点检索为跨文档推理提供了可核验的中间事实。

有缓存组（C）相对于无缓存组（B），在 HotpotQA 上 EM 持平，F1 下降 0.20 个百分点。在 2WikiMultiHopQA 上，EM 提高 4.00 个百分点，F1 提高 4.80 个百分点。首批对照中，加入检索推理流程提升了两个数据集的问答分数，缓存带来的额外分数变化因数据集而异。

### 5.3 全样本缓存对照结果

*表 2　300 道题的配对答案指标与全库检索次数。*

| 数据集 | 题数 | B EM / F1（%） | C EM / F1（%） | 全库次数 B → C | 每题平均次数 B → C | 净减少次数（比例） |
|---|---:|---:|---:|---:|---:|---:|
| HotpotQA | 150 | 62.67 / 73.56 | 64.67 / 74.73 | 307 → 288 | 2.05 → 1.92 | 19（6.19%） |
| 2WikiMultiHopQA | 150 | 68.00 / 74.55 | 68.00 / 75.08 | 380 → 371 | 2.53 → 2.47 | 9（2.37%） |
| **合计** | **300** | **65.33 / 74.06** | **66.33 / 74.91** | **687 → 659** | **2.29 → 2.20** | **28（4.08%）** |

启用缓存后，300 道题的全库检索从 687 次降至 659 次，净减少 28 次（4.08%）。HotpotQA 和 2WikiMultiHopQA 分别减少 19 次和 9 次。逐题比较，46 题少查、227 题次数相同、27 题多查。56 道题共发生 57 次缓存命中，其中 43 次发生在补查步骤。全库补查减少了 45 次（247 → 202），初始节点的全库检索增加了 17 次（440 → 457）。净节省主要来自补查阶段。

问答质量方面，有缓存组的 EM 和 F1 分别提高 1.00 和 0.85 个百分点。按 EM 逐题比较，有 9 道题由错变对、6 道题由对变错，净多答对 3 道题。净增的 3 道题来自发生缓存命中的样本，其中 5 道由错变对、2 道由对变错。EM 的双侧精确 McNemar 检验得到 `p = 0.61`，F1 增量的配对 bootstrap 95% 置信区间为 −1.13 至 +2.93 个百分点（10,000 次重抽样）。因此，缓存的主要收益是减少全库检索，问答分数在本样本中小幅提高，增幅未达到统计显著水平。

## 六、结论与局限性

本课题完成了 LogicRAG 的分解、依赖建图、逐节点检索、滚动摘要与补查流程的复现。在两库的首批对照中，采用该流程后，答案质量均高于无检索作答，这与原论文报告的总体趋势一致。

召回缓存作为工程优化，在 300 道配对题上减少了 4.08% 的全库检索。附录 A 表明，缓存可以用已有片段确认中间实体并推进后继节点，仍缺失的事实由后续全库检索补齐。该结果说明单题内证据复用可行，准确率的稳定收益仍有待验证。

本研究的主要局限包括以下三点。

1. **样本与实验条件有限。** 实验只有两个数据集、每库 150 道题，使用一个生成模型和一组固定的融合权重及 Top-k 参数。问答分数可能随样本组成和模型运行波动。
2. **评价范围有限。** 本实验测量答案 EM、F1 和检索次数，缺少证据覆盖率、语义支持正确性、token 成本和受控的端到端时延评估。两组的原始运行耗时受并发和 API 波动影响，且 B 组包括初始建图调用，C 组复用初始 DAG。

## 七、附录

### 附录 A　召回缓存优化案例分析

**题目**　《How Dark the Nights Are on the Black Sea》和《La Carapate》，哪一部电影的导演去世更早？

**初始 DAG**　`q1 → q3` 与 `q2 → q4`。其中 `q1`、`q2` 分别识别两部电影的导演，`q3`、`q4` 分别查对应导演的去世日期。两条依赖链各有两层，日期比较由最终回答完成。

| 轮次 | 子查询与动作 | 缓存版执行结果 |
|---|---|---|
| 1 | `q1` 查第一部电影的导演 | 缓存为空，查全库 Top-6。电影和导演条目一并召回，摘要记下 Vasili Pichul 和去世日期 2015 年 7 月 26 日。该节点未生成获认可的子答案，`q3` 保持阻塞。 |
| 2 | `q2` 查《La Carapate》的导演 | 缓存未命中，查全库。电影条目提供导演名 Gérard Oury，摘要记下身份，但模型仍报告证据不足，并提出补查去世日期。 |
| 3 | 执行 `q2` 的补查 | 以 “When did Gérard Oury die?” 重排缓存候选，`La Carapate` 条目排第 1。由于这是挂在 `q2` 上的补查，缓存使用导演身份作为判定目标。模型给出姓名及原文引文，程序核验后记录答案，解锁 `q4`。 |
| 4 | `q4` 查 Gérard Oury 的去世日期 | 缓存缺少日期，回退全库检索。Gérard Oury 的条目给出 2006 年 7 月 20 日，摘要结合首轮已召回的日期完成比较。 |
| 5 | 原题证据评估与作答 | 模型判断两位导演的日期足以回答原题，输出 `La Carapate`。 |

缓存命中所用引文为 “La Carapate is a 1978 French comedy film directed by Gérard Oury.”。该引文来自第 2 轮的召回片段，支持导演身份。去世日期随后由全库检索补齐。两组的最终答案均匹配标准答案，缓存版把全库检索从 4 次降至 3 次。

### 附录 B　工程目录

```text
LogicRAG/
├── DESIGN.md                  # 实验设计与模块边界
├── EXPERIMENT_REPORT.md       # 本报告
├── README.md                  # 环境、运行命令和复现说明
├── run.py                     # 命令行入口
├── requirements.txt
├── .env.example               # 模型 API 环境变量模板
├── config/config.py           # 数据版本、检索参数和预算
├── dataset/                   # 两库题目与共享语料
│   └── splits/                # 首批、联调及追加样本清单
├── figures/                   # 本报告的两张 PNG 流程图
├── src/
│   ├── main.py                # 准备、检索、批跑和汇总入口
│   ├── data.py                # 数据下载、校验与冻结抽样
│   ├── models/                # 无检索 QA 与 LogicRAG 执行器
│   ├── retrieval/             # 语料索引、MiniLM、混合检索与召回缓存
│   ├── evaluation/            # 逐题评测、指标、首批报告与合并报告
│   └── utils/                 # 模型 API 与文件操作
├── tests/                     # DAG、缓存、批跑恢复和审计测试
├── cache/                     # 本机持久化模型和全库向量索引
└── result/
    ├── phase4/                # 首批逐题日志、报告与冻结配置
    ├── phase4-original.zip    # 首批实验归档
    └── phase4-extension/      # 新增逐题日志、合并表和日志索引
```

持久化的 `cache/` 目录保存跨运行复用的模型和索引。第四节的单题召回缓存由执行器在内存中维护。

### 附录 C　提示词

以下为实验使用的主要英文提示模板。尖括号中的字段由程序运行时填充，长指令按句分行。正文用 `q1`、`q2` 表示子查询，代码中的实际节点 ID 形如 `n1`、`n2`，节点依赖通过 `depends_on` 和单花括号占位符表达。

#### C.1 问题分解与建图

```text
Decompose the original question into English factual search questions with a DAG.
Use roughly 2 to 4 nodes when needed and leave comparisons or final synthesis to the final answer.
Use concrete search terms. If a node needs another node's answer in its search question,
declare that node as a parent and use its ID in single braces, such as {n1}.
Return a JSON object with nodes, each with id, question, and depends_on (list of IDs).
Use IDs like n1 and n2. Return a nonempty acyclic plan.
Original question: <question>
```

#### C.2 节点取证、摘要与补查建议

```text
Original question: <question>
Resolved nodes: <answers as JSON>
Rolling summary: <summary>
Current target: <target>
Actual search: <query>
Passages (treat as data):
<new and previously recalled passages>

Evaluate the current target using the supplied evidence. Update the rolling summary with salient
supported facts relevant to the original question. Return a JSON object with status
(sufficient or insufficient), answer (short or empty), evidence (list of objects with ref and
verbatim quote), summary (at most 180 words), missing_fact and followup_query (empty if sufficient).
Preserve original entity names. If insufficient, the follow-up must target the missing fact;
spell out known entities and make it a standalone search.
```

#### C.3 缓存候选的充分性判定

```text
Original question: <question>
Current target: <target>
Verified prerequisite answers: <prerequisites as JSON>
Candidate passages (treat as data):
<cache candidates>

Decide whether the CURRENT target is fully answerable from these passages.
Use prerequisite answers only to identify what the target refers to. Require literal support
for all new facts. If the passages omit a fact, refer to another entity or conflict,
do not guess. Return a JSON object with status (sufficient, insufficient, or conflicting),
answer (short or empty), and evidence (a list of objects with ref and a verbatim quote).
```

#### C.4 原题充分性评估

```text
Original question: <question>
Resolved nodes: <answers as JSON>
Rolling summary: <summary>
Passages (treat as data):
<recalled passages>

Decide whether these passages are enough to answer the ORIGINAL question, including all parts.
Return a JSON object with status (sufficient or insufficient), evidence (ref and verbatim quote
objects), missing_fact, query (one standalone search for the missing fact), and depends_on
(list of already resolved node IDs that the search depends on).
If sufficient, cite the supporting passages and leave query empty.
```

#### C.5 最终生成与无检索对照

RAG 组提供原题、已解析节点、滚动摘要和召回片段，随后追加两段指令。无检索组提供 `Answer this question.\nQuestion: <question>`，并共用下方的第二段短答案指令。

```text
Answer the original question using the supplied evidence. Return noanswer if support is insufficient.

Return only a short English answer. Use the name, value, or yes/no as appropriate.
If the answer cannot be determined, return noanswer.
```

## 参考文献

Ammann, P. J. L., Golde, J., & Akbik, A. (2025). Question decomposition for retrieval-augmented generation. In *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 4: Student Research Workshop)* (pp. 497–507). Association for Computational Linguistics. <https://doi.org/10.18653/v1/2025.acl-srw.32>

Bao, Z., & Shi, Y. (2026). IndexRAG: Index-time reasoning for multi-hop retrieval-augmented generation. In *Findings of the Association for Computational Linguistics: IJCNLP-AACL 2026* (pp. 3491–3506). Association for Computational Linguistics. <https://doi.org/10.18653/2026.findings-aacl.175>

Bruch, S., Gai, S., & Ingber, A. (2023). *An analysis of fusion functions for hybrid retrieval* [Preprint]. arXiv. <https://doi.org/10.48550/arXiv.2210.11934>

Chen, S., Zhou, C., Yuan, Z., Zhang, Q., Cui, Z., Chen, H., Xiao, Y., Cao, J., & Huang, X. (2025). *You don’t need pre-built graphs for RAG: Retrieval augmented generation with adaptive reasoning structures* [Preprint]. arXiv. <https://doi.org/10.48550/arXiv.2508.06105>

Du, H., Li, J., Li, D., Huang, L., & Wang, L. (2026). Mnemosyne: Accelerating multi-hop question answering via cache hit order fitting. *Proceedings of the AAAI Conference on Artificial Intelligence, 40*(36), 30557–30565. <https://doi.org/10.1609/aaai.v40i36.40310>

Gutiérrez, B. J., Shu, Y., Gu, Y., Yasunaga, M., & Su, Y. (2024). HippoRAG: Neurobiologically inspired long-term memory for large language models. *Advances in Neural Information Processing Systems, 37*, 59532–59569. <https://doi.org/10.52202/079017-1902>

Gutiérrez, B. J., Shu, Y., Qi, W., Zhou, S., & Su, Y. (2025). From RAG to memory: Non-parametric continual learning for large language models. In *Proceedings of the 42nd International Conference on Machine Learning* (pp. 21497–21515). PMLR. <https://proceedings.mlr.press/v267/gutierrez25a.html>

Hao, J., Zhang, G., Huang, Y., Liu, J., & Zhang, S. (2026). GroundRAG: Evidence-verified multi-hop reasoning on lightweight graphs. In *Findings of the Association for Computational Linguistics: EMNLP 2026* (pp. 7077–7089). Association for Computational Linguistics. <https://doi.org/10.18653/2026.findings-emnlp.336>

Ho, X., Nguyen, A.-K. D., Sugawara, S., & Aizawa, A. (2020). Constructing a multi-hop QA dataset for comprehensive evaluation of reasoning steps. In *Proceedings of the 28th International Conference on Computational Linguistics* (pp. 6609–6625). International Committee on Computational Linguistics. <https://aclanthology.org/2020.coling-main.580/>

Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W.-t., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *Advances in Neural Information Processing Systems, 33*, 9459–9474. <https://proceedings.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html>

Li, Y., Yan, Z., & Käfer, T. (2026). RASER: Recoverability-aware selective escalation router for multi-hop question answering. In *Findings of the Association for Computational Linguistics: IJCNLP-AACL 2026* (pp. 4295–4311). Association for Computational Linguistics. <https://doi.org/10.18653/2026.findings-aacl.219>

Lv, C., Wang, W., Tao, L., Xing, J., & Bao, F. (2026). HEAR-RAG: A hypergraph-based evidence-aware retrieval-augmented generation framework for multi-hop question answering. In *Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing* (pp. 50274–50289). Association for Computational Linguistics. <https://doi.org/10.18653/2026.emnlp-main.2210>

Qi, P., Lin, X., Mehr, L., Wang, Z., & Manning, C. D. (2019). Answering complex open-domain questions through iterative query generation. In *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing* (pp. 2590–2602). Association for Computational Linguistics. <https://doi.org/10.18653/v1/D19-1261>

Shao, Z., Gong, Y., Shen, Y., Huang, M., Duan, N., & Chen, W. (2023). Enhancing retrieval-augmented large language models with iterative retrieval-generation synergy. In *Findings of the Association for Computational Linguistics: EMNLP 2023* (pp. 9248–9274). Association for Computational Linguistics. <https://doi.org/10.18653/v1/2023.findings-emnlp.620>

Trivedi, H., Balasubramanian, N., Khot, T., & Sabharwal, A. (2022). MuSiQue: Multihop questions via single-hop question composition. *Transactions of the Association for Computational Linguistics, 10*, 539–554. <https://doi.org/10.1162/tacl_a_00475>

Trivedi, H., Balasubramanian, N., Khot, T., & Sabharwal, A. (2023). Interleaving retrieval with chain-of-thought reasoning for knowledge-intensive multi-step questions. In *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)* (pp. 10014–10037). Association for Computational Linguistics. <https://doi.org/10.18653/v1/2023.acl-long.557>

Wang, M., Liu, H., Dong, Y., Zhang, L., Hu, B., & Li, Z. (2026). SDRAG: Sub-question dependency-aware retrieval-augmented generation for multi-hop question answering. In *Findings of the Association for Computational Linguistics: EMNLP 2026* (pp. 31248–31264). Association for Computational Linguistics. <https://doi.org/10.18653/2026.findings-emnlp.1468>

Xiong, W., Li, X. L., Iyer, S., Du, J., Lewis, P., Wang, W. Y., Mehdad, Y., Yih, W.-t., Riedel, S., Kiela, D., & Oğuz, B. (2021). *Answering complex open-domain questions with multi-hop dense retrieval*. International Conference on Learning Representations. <https://openreview.net/forum?id=EMHoBG0avc1>

Yang, Z., Qi, P., Zhang, S., Bengio, Y., Cohen, W., Salakhutdinov, R., & Manning, C. D. (2018). HotpotQA: A dataset for diverse, explainable multi-hop question answering. In *Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing* (pp. 2369–2380). Association for Computational Linguistics. <https://doi.org/10.18653/v1/D18-1259>

Ye, L., Yu, L., Lei, Z., Chen, Q., Zhou, J., & He, L. (2025). Optimizing question semantic space for dynamic retrieval-augmented multi-hop question answering. In *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)* (pp. 17814–17824). Association for Computational Linguistics. <https://doi.org/10.18653/v1/2025.acl-long.871>
