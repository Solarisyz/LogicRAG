from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"
CACHE_DIR = ROOT / "cache"
DATASETS = ("hotpotqa", "2wikimultihopqa")
DATA_REPOSITORY = "chensyCN/LogicRAG"
DATA_REVISION = "72a298c95ffd75890c7f9c28fd1c094201f669a7"
SAMPLE_SEED = 42
EVALUATION_SIZE = 50
EXTENSION_SIZE = 100
SMOKE_SIZE = 5

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
EMBEDDING_MODEL_DIR = CACHE_DIR / "models" / EMBEDDING_REVISION
EMBEDDING_SIZE = 384
EMBEDDING_MAX_LENGTH = 256
EMBEDDING_BATCH_SIZE = 32

FULL_TOP_K = 6
CACHE_TOP_J = 3
MAX_FULL_SEARCHES = 5
SPARSE_WEIGHT = 0.50
DENSE_WEIGHT = 0.50
BM25_K1 = 1.2
BM25_B = 0.75

LLM_PROVIDERS = {
    "deepseek": ("DEEPSEEK_API_KEY", "https://api.deepseek.com", "deepseek-flash"),
    "qwen": ("DASHSCOPE_API_KEY", "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen3.8-flash"),
}
