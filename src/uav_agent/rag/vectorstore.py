"""
RAG 向量库封装

ChromaDB 持久化向量库, 用于:
  1. PX4 MAVSDK API 参考检索
  2. 安全规程检索
  3. 历史任务经验检索

Embedding 模型配置在 config/agent_config.yaml 的 embedding 段。
支持自动 fallback: v1 → v3 → v2。
"""
import os
import sys
import yaml
import logging
from pathlib import Path
from typing import List, Optional

import chromadb
from chromadb.config import Settings

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════
# 全局单例
# ═══════════════════════════════════════════════
_vectorstore: Optional["UAVVectorStore"] = None

# 默认 Embedding 模型 fallback 链
DEFAULT_EMBEDDING_MODEL = "text-embedding-v1"
DEFAULT_FALLBACK_MODELS = ["text-embedding-v3", "text-embedding-v2"]


def _load_embedding_config() -> tuple:
    """从 agent_config.yaml 读取 embedding 配置"""
    config_path = Path(__file__).resolve().parents[3] / "config" / "agent_config.yaml"
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
        emb = config.get("embedding", {})
        model = emb.get("model", DEFAULT_EMBEDDING_MODEL)
        fallbacks = emb.get("fallback_models", DEFAULT_FALLBACK_MODELS)
        return model, fallbacks
    except Exception:
        return DEFAULT_EMBEDDING_MODEL, list(DEFAULT_FALLBACK_MODELS)


def get_vectorstore(persist_dir: Optional[str] = None) -> "UAVVectorStore":
    """获取全局向量库单例"""
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = UAVVectorStore(persist_dir=persist_dir)
    return _vectorstore


def reset_vectorstore():
    """重置向量库单例 (用于测试)"""
    global _vectorstore
    _vectorstore = None


class UAVVectorStore:
    """
    UAV 知识库向量存储

    底层使用 ChromaDB (轻量, Python 原生), 配合 DashScope Embedding。
    支持多模型自动 fallback。
    """

    def __init__(self, persist_dir: Optional[str] = None,
                 embedding_model: Optional[str] = None):
        if persist_dir is None:
            persist_dir = os.path.join(
                Path(__file__).resolve().parents[3],
                "uav_rag_db"
            )

        os.makedirs(persist_dir, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_or_create_collection(
            name="uav_knowledge",
            metadata={"description": "UAV Agent RAG Knowledge Base"}
        )

        self._embedding_fn = None
        self._embedding_model = embedding_model

    @property
    def embedding_fn(self):
        """延迟初始化 Embedding, 支持模型 fallback (v1/v2/v3/v4 均可)"""
        if self._embedding_fn is not None:
            return self._embedding_fn

        api_key = os.getenv("DASHSCOPE_API_KEY")
        if not api_key:
            raise RuntimeError("DASHSCOPE_API_KEY 环境变量未设置")

        # 确定候选模型列表
        primary_model, fallback_models = _load_embedding_config()
        if self._embedding_model:
            candidates = [self._embedding_model] + fallback_models
        else:
            candidates = [primary_model] + fallback_models

        last_error = None
        for model in candidates:
            try:
                logger.info(f"尝试 Embedding 模型: {model}")
                # 使用 dashscope 原生 SDK (兼容所有模型 v1~v4)
                fn = _DashScopeNativeEmbedding(
                    model=model,
                    api_key=api_key,
                )
                # 快速验证连通性
                fn.embed_query("test")
                logger.info(f"Embedding 模型就绪: {model}")
                self._embedding_fn = fn
                self._embedding_model = model
                return fn
            except Exception as e:
                msg = str(e)
                if "FreeTier" in msg or "AllocationQuota" in msg:
                    logger.warning(f"  模型 {model} 免费配额用尽, 尝试下一个...")
                else:
                    logger.warning(f"  模型 {model} 不可用: {msg[:80]}")
                last_error = e
                continue

        raise RuntimeError(
            f"所有 Embedding 模型均不可用 (试了 {len(candidates)} 个). "
            f"最后一个错误: {last_error}"
        )

    def add_texts(self, texts: List[str], metadatas: Optional[List[dict]] = None) -> List[str]:
        """添加文本到向量库"""
        if not texts:
            return []

        embeddings = self.embedding_fn.embed_documents(texts)

        ids = [f"doc_{abs(hash(t))}_{i}" for i, t in enumerate(texts)]

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas or [{"source": "unknown"} for _ in texts],
        )
        return ids

    def similarity_search(self, query: str, k: int = 5,
                          filter: Optional[dict] = None) -> List:
        """
        相似度检索。

        Returns:
            List of Document-like objects with .page_content and .metadata
        """
        query_embedding = self.embedding_fn.embed_query(query)

        where_filter = filter or {}
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            where=where_filter if where_filter else None,
            include=["documents", "metadatas", "distances"],
        )

        docs = []
        if results["documents"] and results["documents"][0]:
            for i in range(len(results["documents"][0])):
                doc = type("Document", (), {
                    "page_content": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                })()
                docs.append(doc)

        return docs

    def count(self) -> int:
        """返回文档数量"""
        return self.collection.count()


# ═══════════════════════════════════════════════
# DashScope 原生 Embedding 封装
# ═══════════════════════════════════════════════
class _DashScopeNativeEmbedding:
    """
    DashScope Embedding 封装, 自动适配模型类型:

    - text-embedding-* → TextEmbedding API (input: list[str])
    - tongyi-embedding-vision-* / qwen3-vl-embedding → MultiModalEmbedding API (input: list[dict])
    """

    def __init__(self, model: str, api_key: str):
        self.model = model
        self.api_key = api_key
        self._is_multimodal = any(prefix in model for prefix in [
            "tongyi-embedding-vision", "qwen3-vl-embedding",
        ])
        import dashscope
        dashscope.api_key = api_key

    def embed_query(self, text: str) -> list:
        return self.embed_documents([text])[0]

    def embed_documents(self, texts: List[str]) -> List[list]:
        batch_size = 25
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]

            if self._is_multimodal:
                resp = self._call_multimodal(batch)
            else:
                resp = self._call_text(batch)

            if resp.status_code != 200:
                msg = resp.message or ""
                if resp.code == "AllocationQuota.FreeTierOnly":
                    msg = "AllocationQuota.FreeTierOnly"
                raise RuntimeError(f"DashScope Embedding error: {resp.code} - {msg}")

            embeddings = resp.output.get("embeddings", [])
            if embeddings:
                sorted_embs = sorted(embeddings, key=lambda e: e.get("text_index", 0))
                all_embeddings.extend([e["embedding"] for e in sorted_embs])
            else:
                raise RuntimeError("DashScope Embedding returned empty embeddings")

        return all_embeddings

    def _call_text(self, batch):
        from dashscope import TextEmbedding
        return TextEmbedding.call(model=self.model, input=batch)

    def _call_multimodal(self, batch):
        from dashscope import MultiModalEmbedding
        return MultiModalEmbedding.call(
            model=self.model,
            input=[{"text": t} for t in batch],
        )
