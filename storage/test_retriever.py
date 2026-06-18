import unittest

from environment.environment import get as get_env, Env
from llm.embedding import new as new_embedding
from logger.logger import new as new_logger
from storage.retriever import Retriever
from storage.retriever import new as new_retriever


class MyTestCase(unittest.IsolatedAsyncioTestCase):
    retriever: Retriever

    async def asyncSetUp(self):
        env: Env = get_env()
        embedding = new_embedding(env)
        logger = new_logger(env)
        self.retriever = await new_retriever(env, embedding, logger)

    async def test_retriever(self):
        query = "测试"
        top_k = 3
        docs = await self.retriever.search_documents(query, top_k)
        print(len(docs))


if __name__ == '__main__':
    unittest.main()
