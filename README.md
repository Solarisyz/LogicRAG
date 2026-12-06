# LogicRAG

阶段 1 提供固定数据抽样、CPU 混合检索和模型 API 联通检查。完整框架与后续实验见 [设计文档](DESIGN.md)。

## Windows 环境

在 PowerShell 进入项目目录，用 Python 3.12 创建虚拟环境。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

检索使用作者发布的 MiniLM ONNX 权重，由 ONNX Runtime 的 CPU 执行器加载。分词截断到 256 个 token，按 attention mask 做均值池化，再对向量做 L2 归一化。模型版本与抽样参数已固定在 `config/config.py`。 [MiniLM 模型卡](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

## 准备数据与检索

```powershell
.\.venv\Scripts\python.exe run.py prepare --download --model
.\.venv\Scripts\python.exe run.py index
.\.venv\Scripts\python.exe run.py search --dataset hotpotqa
.\.venv\Scripts\python.exe run.py search --dataset 2wikimultihopqa
```

`prepare` 下载固定提交的题库和语料。两套清单分别保存 50 道正式题、5 道独立联调题及源文件 SHA-256。`index` 按语料指纹和模型版本保存向量矩阵。`search` 默认用清单中的首道联调题，输出 Top‑6 的段落 ID、标题、原文和三路分数。也可以用 `--query "…"` 指定查询。BM25 的词项索引随语料在内存构建，BM25 和语义分数归一化后各占 0.50。

题库文件、虚拟环境、模型和向量缓存保存在本地。抽样清单和代码纳入 Git。

## 检查模型 API

把 `.env.example` 复制成项目根目录的 `.env`，在该文件中配置一个供应商。DeepSeek 用 `DEEPSEEK_API_KEY`，Qwen 用 `DASHSCOPE_API_KEY`，并将 `LOGICRAG_LLM_PROVIDER` 设为 `deepseek` 或 `qwen`。若百炼账号使用工作空间专属端点，按控制台设置 `LOGICRAG_LLM_BASE_URL`。可用 `LOGICRAG_LLM_MODEL` 固定账户支持的模型版本。 [DeepSeek 接口](https://api-docs.deepseek.com/) · [Qwen 兼容接口](https://www.alibabacloud.com/help/en/model-studio/compatibility-of-openai-with-dashscope.md)

```powershell
.\.venv\Scripts\python.exe run.py smoke-api
```

该命令发送两次小请求，分别验收短答案和 JSON 对象。输出包含供应商及 API 返回的模型标识。

## 阶段 2 问答联调

两组共用 `.env` 中的模型。`direct-qa` 只给模型原问题。`logic-rag` 将问题分解成有向无环图，验证后按拓扑顺序逐节点检索，绑定前置答案，维护带原文引句的证据记录与滚动摘要。证据不足时安排补查。全库检索固定 Top‑6，初始检索和补查共用每题 5 次的上限。

```powershell
foreach ($dataset in @('hotpotqa', '2wikimultihopqa')) {
    foreach ($variant in @('direct-qa', 'logic-rag')) {
        .\.venv\Scripts\python.exe run.py evaluate --dataset $dataset --variant $variant --split smoke
    }
}
```

`smoke` 使用每库 5 道独立联调题。逐题 JSONL 包含初始 DAG、每轮查询和召回段落 ID、证据引句、摘要快照、停止原因与答案得分，旁边保存汇总 JSON。运行失败的题会记录错误，批次有失败时进程返回非零。答案 EM 和 token F1 使用两个数据集官方脚本的归一化口径。 [HotpotQA 评测](https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py) · [2WikiMultiHopQA 评测](https://github.com/Alab-NII/2wikimultihop/blob/main/2wikimultihop_evaluate.py)

## 阶段 3 单题召回缓存

在现有 `logic-rag` 执行器上使用 `--cache` 和 `--no-cache` 切换。每题维护自己的召回片段库和缓存目录。目录按段落 ID 指向语料索引的行号，直接复用该行的语义向量和全库 BM25 倒排表。重复召回只追加轮次和排名，原文保留一份。

节点就绪后，缓存侧按同一套 BM25 与语义融合规则选 Top‑3。模型只用候选段落为新事实提供引文，程序核对原文后才接受缓存子答案。有冲突、证据缺失或引文校验失败时，以同一个查询向量查全库 Top‑6。每题最多进行 5 次全库检索，缓存命中不消耗这笔预算。逐题轨迹分别记录缓存候选、命中判定、全库召回和原文引用。

日志分别统计缓存查找、全库检索、LLM 逻辑调用与整题耗时。LLM 调用数按执行器发起次数统计，底层 HTTP 重试计入耗时。

联调时，可以复用关缓存的 JSONL 中已验证的初始 DAG。开启与关闭使用相同的语料、模型和检索权重。

```powershell
.\.venv\Scripts\python.exe run.py evaluate --dataset hotpotqa --variant logic-rag --split smoke --no-cache --output result/cache-off-hotpotqa.jsonl
.\.venv\Scripts\python.exe run.py evaluate --dataset hotpotqa --variant logic-rag --split smoke --cache --reuse-plans result/cache-off-hotpotqa.jsonl --output result/cache-on-hotpotqa.jsonl
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

## 阶段 4 正式实验

正式实验使用两个数据集各自冻结的 50 道题。每库运行无检索 QA、无缓存 LogicRAG 和缓存版，共 300 次单题运行。缓存版逐题复用无缓存组的初始 DAG。将 Qwen 的 Key 和 Base URL 保存在本机 `.env`，并使用同一个模型配置运行三组。

```powershell
$python = '.\.venv\Scripts\python.exe'
$env:LOGICRAG_LLM_PROVIDER = 'qwen'
$env:LOGICRAG_LLM_MODEL = 'qwen3.8-flash'
$runDir = 'result/phase4'
foreach ($dataset in @('hotpotqa', '2wikimultihopqa')) {
    $direct = Join-Path $runDir "$dataset-direct-qa.jsonl"
    $baseline = Join-Path $runDir "$dataset-logic-rag.jsonl"
    $cached = Join-Path $runDir "$dataset-cache-rag.jsonl"
    & $python run.py evaluate --dataset $dataset --variant direct-qa --split evaluation --output $direct
    if ($LASTEXITCODE -ne 0) { throw "Direct QA did not complete for $dataset" }
    & $python run.py evaluate --dataset $dataset --variant logic-rag --split evaluation --no-cache --workers 3 --output $baseline
    if ($LASTEXITCODE -ne 0) { throw "LogicRAG did not complete for $dataset" }
    & $python run.py evaluate --dataset $dataset --variant logic-rag --split evaluation --cache --workers 3 --reuse-plans $baseline --output $cached
    if ($LASTEXITCODE -ne 0) { throw "Cached LogicRAG did not complete for $dataset" }
}
& $python run.py report --directory $runDir
```

单题结束即写入 JSONL，便于保留已完成结果。需要恢复失败或中断的批次时，保留原参数，将旧 JSONL 作为 `--resume-from`，并用新的 `--output` 文件名，例如 `hotpotqa-logic-rag-retry.jsonl`。复用 DAG 时，缓存组的 `--reuse-plans` 指向无缓存组最终完整的 JSONL。

`report` 验证正式题目、答案指标、初始 DAG 配对、缓存候选、引文出处和全库计数，生成 `REPORT.md`、`summary.json` 与 `frozen-config.json`。其中耗时按每题记录，受并发及 API 波动影响。

## 追加实验与两批汇总

`prepare --extension` 为每库再冻结 100 题，排除原正式题和联调题，按题目 ID 与归一化后的题面去重。追加实验沿用阶段 4 的模型与检索设置，输出到单独的目录，缓存版逐题复用这一批无缓存版的 DAG。

```powershell
$python = '.\.venv\Scripts\python.exe'
$env:LOGICRAG_LLM_PROVIDER = 'qwen'
$env:LOGICRAG_LLM_MODEL = 'qwen3.8-flash'
$runDir = 'result/phase4-extension'
& $python run.py prepare --extension
if ($LASTEXITCODE -ne 0) { throw 'Extension sample could not be prepared' }
foreach ($dataset in @('hotpotqa', '2wikimultihopqa')) {
    $baseline = Join-Path $runDir "$dataset-logic-rag.jsonl"
    $cached = Join-Path $runDir "$dataset-cache-rag.jsonl"
    & $python run.py evaluate --dataset $dataset --variant logic-rag --split extension --no-cache --workers 3 --output $baseline
    if ($LASTEXITCODE -ne 0) { throw "Extension baseline did not complete for $dataset" }
    & $python run.py evaluate --dataset $dataset --variant logic-rag --split extension --cache --workers 3 --reuse-plans $baseline --output $cached
    if ($LASTEXITCODE -ne 0) { throw "Extension cache run did not complete for $dataset" }
}
& $python run.py report --directory result/phase4 --extension-directory $runDir
```

`COMBINED-REPORT.md` 汇总每库 150 道题及 300 道题的总计。`combined-summary.json` 记录分批结果、抽样清单和原始日志校验值。
