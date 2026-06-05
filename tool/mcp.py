from langchain_mcp_adapters.client import MultiServerMCPClient

from environment.environment import Env


class MCPManager:
    _client: MultiServerMCPClient
    _tools: list

    def __init__(self, env: Env):
        self._client = MultiServerMCPClient({
            "duckduckgo-search": {
                "command": "uvx",
                "args": ["duckduckgo-mcp-server"],
                "transport": "stdio"
            },
            "fetch": {
                "command": "uvx",
                "args": ["mcp-server-fetch"],
                "transport": "stdio"
            }
        })
        self._tools = []

    async def load_tools(self):
        """唯一需要的异步初始化：去各大底层微服务‘盘点’工具"""
        self._tools = await self._client.get_tools()
        print("💡 mcp tools loaded")

    def get_tools(self) -> list:
        return self._tools


def new(env: Env):
    return MCPManager(env)
