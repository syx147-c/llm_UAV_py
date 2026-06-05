#!/usr/bin/env python3
"""
RAG 知识库灌入脚本

将 knowledge_docs/ 下的 Markdown 文档分块嵌入并存入 ChromaDB。
首次运行后，Agent 即可检索 PX4 MAVSDK API 参考和安全规程。

用法:
  python3 scripts/ingest_rag_docs.py
  python3 scripts/ingest_rag_docs.py --clear  # 清空后重新灌入
"""
import sys
import os
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uav_agent.rag.vectorstore import get_vectorstore


def chunk_markdown(text: str, chunk_size: int = 500, overlap: int = 100) -> list:
    """简单按段落+行切分 Markdown 文本"""
    paragraphs = text.split("\n\n")
    chunks = []
    current = ""
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        if len(current) + len(para) < chunk_size:
            current += para + "\n\n"
        else:
            if current.strip():
                chunks.append(current.strip())
            current = para + "\n\n"
            # 如果单个段落超过 chunk_size，按句子切分
            if len(current) > chunk_size:
                sentences = current.replace("\n", " ").split("。")
                sub = ""
                for s in sentences:
                    if len(sub) + len(s) < chunk_size:
                        sub += s + "。"
                    else:
                        if sub.strip():
                            chunks.append(sub.strip())
                        sub = s + "。"
                if sub.strip():
                    current = sub
    if current.strip():
        chunks.append(current.strip())
    return chunks


def ingest_docs(clear: bool = False):
    """灌入所有知识文档"""
    docs_dir = Path(__file__).resolve().parents[1] / "src" / "uav_agent" / "rag" / "knowledge_docs"
    vs = get_vectorstore()

    if clear:
        print("清空现有向量库...")
        vs.client.delete_collection("uav_knowledge")
        # 重新创建 collection
        vs.collection = vs.client.get_or_create_collection(
            name="uav_knowledge",
            metadata={"description": "UAV Agent RAG Knowledge Base"}
        )

    current_count = vs.count()
    print(f"当前向量库文档数: {current_count}")

    doc_files = sorted(docs_dir.glob("*.md"))
    if not doc_files:
        print("未找到知识文档 (.md)")
        return

    total_chunks = 0
    for doc_path in doc_files:
        print(f"\n处理: {doc_path.name}")
        with open(doc_path, "r", encoding="utf-8") as f:
            content = f.read()

        chunks = chunk_markdown(content)
        print(f"  切分为 {len(chunks)} 个片段")

        metadatas = [{"source": doc_path.name, "chunk": i} for i in range(len(chunks))]
        ids = vs.add_texts(chunks, metadatas)
        total_chunks += len(ids)

    final_count = vs.count()
    print(f"\n灌入完成: {total_chunks} 个新片段, 向量库总数: {final_count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG Knowledge Ingestion")
    parser.add_argument("--clear", action="store_true", help="清空后重新灌入")
    args = parser.parse_args()

    GREEN = '\033[0;32m'
    RED = '\033[0;31m'
    NC = '\033[0m'

    try:
        ingest_docs(clear=args.clear)
        print(f"\n{GREEN}[OK] RAG 知识库灌入完成{NC}")
    except Exception as e:
        print(f"\n{RED}[FAIL] 灌入失败: {e}{NC}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
