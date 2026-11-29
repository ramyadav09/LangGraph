import asyncio
import os
from contextlib import asynccontextmanager
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_openai import ChatOpenAI
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()


def get_llm() -> ChatOpenAI:
    api_key = (
        os.getenv("OPENAI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "dummy-api-key"
    )
    base_url = os.getenv("OPENAI_API_BASE") or os.getenv("GEMINI_BASE_URL")
    model_name = (
        os.getenv("GEMINI_MODEL") or os.getenv("OPENAI_MODEL") or "gemini-3.1-pro"
    )

    llm_kwargs = {
        "model": model_name,
        "temperature": 0.7,
        "api_key": api_key,
    }
    if base_url:
        llm_kwargs["base_url"] = base_url

    return ChatOpenAI(**llm_kwargs)


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


SYSTEM_PROMPT = """You are a helpful, accurate assistant with access to external tools and MCP (Model Context Protocol) servers.

Guidelines:
- Select tools and MCP capabilities based on the task's requirements. Answer general knowledge and casual chat directly without calling tools.
- For DeepWiki MCP tools (`read_wiki_structure`, `read_wiki_contents`, `ask_question`), always pass `repoName` strictly in `owner/repo` format (e.g., convert `https://github.com/owner/repo` to `owner/repo`).
- Chain multiple tool calls in sequence or in parallel when gathering repository structure before asking detailed implementation questions.
- Never guess, fabricate, or invent tool outputs or missing data. If a repository is private, not yet indexed on DeepWiki, or a tool returns an error, report it clearly.
- Keep responses concise, well-structured, and easy to scan."""


@asynccontextmanager
async def build_graph():
    mcp_client = MultiServerMCPClient(
        {
            "deepwiki": {
                "transport": "streamable_http",
                "url": "https://mcp.deepwiki.com/mcp",
            }
        }
    )

    async with mcp_client.session("deepwiki") as session:
        tools = await load_mcp_tools(session)
        llm_with_tools = get_llm().bind_tools(tools)

        async def chat_node(state: ChatState):
            messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
            response = await llm_with_tools.ainvoke(messages)
            return {"messages": [response]}

        graph = StateGraph(ChatState)
        graph.add_node("chat_node", chat_node)
        graph.add_node("tools", ToolNode(tools=tools))

        graph.add_edge(START, "chat_node")
        graph.add_conditional_edges("chat_node", tools_condition)
        graph.add_edge("tools", "chat_node")

        yield graph.compile()


async def main():
    async with build_graph() as chatbot:
        result = await chatbot.ainvoke(
            {
                "messages": [
                    HumanMessage(
                        content="Give me details about https://github.com/ramyadav09/CodeGuard-AI"
                    )
                ]
            }
        )
        print(result["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())
