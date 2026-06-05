"""
RAG 检索节点

在意图提取前检索相关知识:
  - PX4 MAVSDK API 参考
  - 飞行安全规程
  - 历史任务经验
"""
from ..state import UAVAgentState
from ...rag.vectorstore import get_vectorstore


async def rag_retrieve_node(state: UAVAgentState, llm=None) -> UAVAgentState:
    """
    从向量库检索与用户输入相关的知识。

    检索结果注入 State.rag_context，供后续节点参考。
    llm 参数保留以兼容图节点签名, 本节点不使用。
    """
    messages = state.get("messages", [])
    if not messages:
        return {"rag_context": "", "rag_sources": []}

    user_msg = messages[-1].content if hasattr(messages[-1], "content") else str(messages[-1])

    try:
        vectorstore = get_vectorstore()
        docs = vectorstore.similarity_search(user_msg, k=5)

        context_parts = []
        sources = []
        for doc in docs:
            context_parts.append(doc.page_content)
            src = doc.metadata.get("source", "unknown")
            if src not in sources:
                sources.append(src)

        rag_context = "\n---\n".join(context_parts)
    except Exception:
        rag_context = ""
        sources = []

    return {
        "rag_context": rag_context,
        "rag_sources": sources,
    }
