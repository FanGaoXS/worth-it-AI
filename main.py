import asyncio

import uvicorn
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from agent.calculator import CalculatorAgent
from agent.scout import ScoutAgent
from agent.summarizer import SummarizerAgent
from agent.verdict import VerdictAgent
from environment.environment import get as get_env
from rest.handler import new as new_handler
from rest.rest import new as new_rest
from storage.storage import new as new_storage
from tool.mcp import new as new_mcp
from workflow.workflow import new as new_workflow


async def main():
    env = get_env()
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

    mcp = new_mcp(env)
    await mcp.load_tools()
    storage = await  new_storage(env, pool)

    wf = new_workflow(
        env,
        pool,
        ScoutAgent(env, mcp.get_tools()),
        CalculatorAgent(env),
        VerdictAgent(env),
        SummarizerAgent(env),
    )
    agent = await wf.compile()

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
        print("💡 server shutdown")


# 4. 运行测试
if __name__ == "__main__":
    asyncio.run(main())
