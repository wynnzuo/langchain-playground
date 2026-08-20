import asyncio
import os
from pathlib import Path

from deepagents import create_deep_agent
from dotenv import load_dotenv
from langchain.agents.middleware import TodoListMiddleware
from langchain_mcp_adapters.client import MultiServerMCPClient


load_dotenv()

project_dir = Path(__file__).resolve().parent


def format_content(content) -> str:
    """Convert a message's content into readable text."""
    if isinstance(content, str):
        return content

    text_parts = []
    for block in content or []:
        if isinstance(block, dict):
            if block.get("type") == "text":
                text_parts.append(block.get("text", ""))
        elif isinstance(block, str):
            text_parts.append(block)
    return "\n".join(part for part in text_parts if part)


def show_agent_process(result: dict) -> None:
    """Display observable agent steps and the final answer in order."""
    messages = result.get("messages", [])
    if not messages:
        print("没有收到模型回复。")
        return

    print("=== 执行过程 ===")
    for message in messages:
        message_type = getattr(message, "type", "")
        tool_calls = getattr(message, "tool_calls", [])

        if message_type == "human":
            continue
        if message_type == "ai" and tool_calls:
            for tool_call in tool_calls:
                print(f"[调用工具] {tool_call['name']}")
                print(f"参数：{tool_call.get('args', {})}")
        elif message_type == "tool":
            print(f"[工具结果] {message.content}")
        elif message_type == "ai":
            content = format_content(message.content)
            if content:
                print("[助手处理结果]")
                print(content)

    final_message = messages[-1]
    final_answer = format_content(final_message.content)
    print("\n=== 最终回答 ===")
    print(final_answer or "没有可显示的回答。")


async def main():
    mcp_url = os.environ.get("BAILIAN_WEBSEARCH_URL", "").strip()
    if not mcp_url or "百炼MCP" in mcp_url or "地址" in mcp_url:
        raise RuntimeError(
            "BAILIAN_WEBSEARCH_URL 未配置有效的 MCP Server URL。"
            "请从百炼控制台复制 MCP 地址。"
        )

    client = MultiServerMCPClient(
        {
            "bailian_tavily": {
                "transport": "streamable_http",
                "url": mcp_url,
                "headers": {
                    "Authorization": f"Bearer {os.environ['DASHSCOPE_API_KEY']}"
                },
                "timeout": 20,
            }
        }
    )
    mcp_tools = await client.get_tools()
    print(f"可用 MCP 工具: {[tool.name for tool in mcp_tools]}")

    agent = create_deep_agent(
        model="deepseek-v4-flash",
        tools=mcp_tools,
        middleware=[TodoListMiddleware()],
        skills=[str(project_dir / "skills")],
        memory={"type": "file", "path": str(project_dir / "AGENTS.md")},
        system_prompt=(
            "You are a helpful research assistant. "
            "Use the Bailian MCP search tool for current or online information."
        ),
    )

    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": "搜索今天的人工智能新闻"}]}
    )
    show_agent_process(result)


if __name__ == "__main__":
    asyncio.run(main())
