from abc import ABC, abstractmethod

from tavily import TavilyClient

from environment.environment import Env, SearchMode


class Search(ABC):
    """
    搜索服务抽象基类（接口定义）
    """

    @abstractmethod
    def search(
            self,
            query: str,
            max_results: int = 3,
            include_answer: bool = True
    ) -> str:
        """
        根据原始问题进行联网搜索，并返回清洗格式化后的字符串报告
        :param query: 用户的原始问题
        :param max_results: 期望返回的结果数量
        :param include_answer: 包含AI提炼的结果
        :return: 格式化后的搜索上下文文本
        """
        pass


class NoopImpl(Search):
    def search(
            self,
            query: str,
            max_results: int = 3,
            include_answer: bool = True
    ) -> str:
        return ""


class TavilyImpl(Search):
    _client: TavilyClient

    def __init__(self, env: Env):
        self._client = TavilyClient(api_key=env.tavily_api_key)

    def search(
            self,
            query: str,
            max_results: int = 3,
            include_answer: bool = True
    ) -> str:
        """
        纯粹执行网络搜索，不做任何特定业务的关键词魔改
        """
        if not query.strip():
            return ""

        try:
            # 1. 触发官方原生搜索
            response = self._client.search(
                query=query,
                max_results=max_results,
                include_answer=include_answer
            )

            # 2. 优先提取智能提炼好的答案
            if include_answer:
                answer = response.get("answer")
                if answer:
                    return answer

            # 3. 降级解析网页片段
            results = response.get("results", [])
            formatted_chunks = []
            for r in results:
                title = r.get("title", "未知网页")
                content = r.get("content", "")
                formatted_chunks.append(f"【来源: {title}】\n内容: {content}")
            return "\n\n".join(formatted_chunks)

        except Exception as e:
            return f"(网络搜索暂时不可用: {str(e)})"


def new(env: Env) -> Search:
    if env.search_mode is SearchMode.TAVILY:
        return TavilyImpl(env)

    return NoopImpl()
