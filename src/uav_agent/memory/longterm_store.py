"""
长期记忆存储

任务完成后, 将语义摘要存入向量数据库。
用户可通过"像上次一样"检索历史任务。
"""
from typing import Dict, Optional, List
from datetime import datetime


def save_mission_to_longterm(mission_summary: Dict) -> bool:
    """
    任务完成后, 将摘要存入向量库 (长期记忆)。

    Args:
        mission_summary: {
            "timestamp": "2026-05-23T16:00:00",
            "intent": "search_then_track",
            "target": "红色车辆",
            "location": "仓库区",
            "trajectory_summary": "起飞20m→飞往仓库→扩展方形搜索→锁定目标→跟踪5min→返航",
            "key_events": ["发现目标@32m", "目标停车", "跟踪丢失1次恢复"],
            "user_feedback": "满意"
        }
    """
    summary_text = f"""
任务时间: {mission_summary.get('timestamp', 'unknown')}
意图: {mission_summary.get('intent', 'unknown')}
目标: {mission_summary.get('target', '')}
位置: {mission_summary.get('location', '')}
飞行轨迹: {mission_summary.get('trajectory_summary', '')}
关键事件: {', '.join(mission_summary.get('key_events', []))}
用户反馈: {mission_summary.get('user_feedback', '')}
"""

    try:
        from ..rag.vectorstore import get_vectorstore
        vectorstore = get_vectorstore()
        vectorstore.add_texts(
            [summary_text],
            metadatas=[{
                "type": "mission_history",
                "timestamp": mission_summary.get("timestamp", datetime.now().isoformat()),
                "intent": mission_summary.get("intent", ""),
            }]
        )
        return True
    except Exception:
        return False


def recall_similar_missions(query: str, k: int = 3) -> List[Dict]:
    """
    从长期记忆检索相似历史任务。

    Args:
        query: 检索查询 (如 "红色车辆 跟踪")
        k: 返回数量

    Returns:
        [{"content": "...", "metadata": {...}}, ...]
    """
    try:
        from ..rag.vectorstore import get_vectorstore
        vectorstore = get_vectorstore()
        docs = vectorstore.similarity_search(
            query, k=k,
            filter={"type": "mission_history"}
        )
        return [{"content": doc.page_content, "metadata": doc.metadata} for doc in docs]
    except Exception:
        return []
