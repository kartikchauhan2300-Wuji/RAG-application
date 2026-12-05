import os
from functools import lru_cache

EMBED_BACKEND = os.getenv("EMBED_BACKEND", "onnx")   # "ollama" for local dev


@lru_cache(maxsize=1)
def _onnx_model():
    from fastembed import TextEmbedding
    return TextEmbedding(model_name="nomic-ai/nomic-embed-text-v1.5")


def embed_query(query: str) -> list[float]:
    if EMBED_BACKEND == "ollama":
        import ollama
        return ollama.embeddings(model="nomic-embed-text", prompt=query)["embedding"]
    return next(iter(_onnx_model().embed([query]))).tolist()