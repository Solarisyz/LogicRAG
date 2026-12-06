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
