import asyncio
from pydantic import BaseModel
from typing import Sequence, Annotated, Optional
from langgraph.graph import add_messages, END, StateGraph
from dotenv import load_dotenv
from langchain_google_genai.chat_models import ChatGoogleGenerativeAI
from langgraph.prebuilt import ToolNode
from langchain_core.messages import BaseMessage, AIMessage

from tool.tool_math import tools

load_dotenv()
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
llm_with_tools = llm.bind_tools(tools)

class AgentState(BaseModel):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    answer: Optional[str] = None


def entry_node(state: AgentState) -> AgentState:
    """"
    Initial entry point for the agent. The function will combine user message with the chat history.
    As return it will either update the messages in the state or return a final answer.
    """
    prompt = "You are a helpful assistant that answers questions from humans. " \
        "Try to answer the question with provided tools, if no tool can be found to answer the question, " \
        "return message - I don't know."

    response = llm_with_tools.invoke([prompt] + state.messages)

    if isinstance(response, AIMessage) and response.tool_calls:
        return {"messages": [response]}
    else:
        return {"answer": response.content}


def routing(state: AgentState) -> str:
    """
    Routing node for the agent. The function will check if there is a final answer,
    if not it will continue to process the tool calls.
    """
    if state.answer:
        return END
    else:
        return "tool_node"
    
tool_node = ToolNode(tools)
graph = StateGraph(AgentState)

graph.add_node("entry_node", entry_node)
graph.add_node("tool_node", tool_node)

graph.set_entry_point("entry_node")
graph.add_conditional_edges("entry_node", routing, {"tool_node": "tool_node", END: END})
graph.add_edge("tool_node", "entry_node")
app = graph.compile()


async def print_stream(stream):
    async for event in stream:
        print(event)


async def main():
    from langchain_core.messages import HumanMessage
    state = {"messages": [HumanMessage(content="What (12**2.5 / 23.5478) * 2315.4")]}
    stream = app.astream(state)
    await print_stream(stream)


if __name__ == "__main__":
    asyncio.run(main())
