import uvicorn

from agent.calculator import CalculatorAgent
from agent.scout import ScoutAgent
from agent.summarizer import SummarizerAgent
from agent.verdict import VerdictAgent
from environment.environment import get as get_env
from rest.handler import new as new_handler
from rest.rest import new as new_rest
from tool.search import new as new_search
from workflow.workflow import new as new_workflow


def main():
    env = get_env()
    search = new_search(env)

    wf = new_workflow(
        env,
        ScoutAgent(env, search),
        CalculatorAgent(env),
        VerdictAgent(env),
        SummarizerAgent(env),
    )
    agent = wf.compile()

    handler = new_handler(env, agent)
    rest = new_rest(env, handler)

    uvicorn.run(
        rest.app,
        host=env.rest_host,
        port=env.rest_port,
        reload=False,
    )

    wf.close()


# 4. 运行测试
if __name__ == "__main__":
    main()
