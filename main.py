import asyncio

import uvicorn
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from agent.calculator import CalculatorAgent
from agent.scout import ScoutAgent
from agent.summarizer import SummarizerAgent
from agent.verdict import VerdictAgent
from environment.environment import get as get_env
from llm.embedding import new as new_embedding
from logger.logger import new as new_logger
from rest.handler import new as new_handler
from rest.rest import new as new_rest
from storage.retriever import new as new_retriever
from storage.storage import new as new_storage
from tool.mcp import new as new_mcp
from workflow.workflow import new as new_workflow


async def main():
    ## init environment variables & logger
    env = get_env()
    logger = new_logger(env)

    ## init db connection pool
    pool = AsyncConnectionPool(
        env.dsn,
        min_size=2,
        max_size=10,
        open=False,  # 延迟打开
        kwargs={
            "autocommit": True,
            "row_factory": dict_row,
        }
    )
    await pool.open()

    ## init mcp and load mcp tools
    mcp = new_mcp(env)
    await mcp.load_tools()
    logger.info("💡 mcp tools loaded")

    ## init retriever
    embedding = new_embedding(env)
    retriever = await new_retriever(env, embedding, logger)
    logger.info("💡 retriever loaded")

    ## init agents
    scout = ScoutAgent(env, mcp.get_tools(), retriever)
    calculator = CalculatorAgent(env)
    verdict = VerdictAgent(env)
    summarizer = SummarizerAgent(env)
    logger.info("💡 agents loaded")

    ## init langgraph workflow
    wf = new_workflow(
        env,
        pool,
        scout,
        calculator,
        verdict,
        summarizer,
    )
    agent = await wf.compile()
    logger.info("💡 workflow loaded")

    ## init storage and rest handler
    storage = await new_storage(env, pool)
    handler = new_handler(env, agent, storage)
    rest = new_rest(env, handler)

    config = uvicorn.Config(
        rest.app,
        host=env.rest_host,
        port=env.rest_port,
        reload=False,
    )
    server = uvicorn.Server(config)
    try:
        await server.serve()
    finally:
        await pool.close()
        logger.info("💡 server shutdown")


# 4. 运行测试
if __name__ == "__main__":
    asyncio.run(main())
