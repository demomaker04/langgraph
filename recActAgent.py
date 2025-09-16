from typing import Annotated , Sequence , TypedDict
from langchain_core.messages import BaseMessage , ToolMessage , SystemMessage
# from langchain_ollama import OllamaLLM as Ollama
from langchain_community.llms import Ollama
from langchain_core.tools import tool
from langgraph.graph.message import add_messages   #reducer function 
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
import time


class AgentState(TypedDict):
    messages : Annotated[Sequence[BaseMessage],add_messages]


@tool
def add(a: int, b: int):
    """Add two numbers."""
    return a + b

tools = [add]

model = Ollama(model="phi3").bind_tools(tools)

def model_call(state: AgentState) -> AgentState:
    system_prompt = SystemMessage(content="You are a helpful AI assistant.")
    response = model.invoke([system_prompt] + state["messages"])
    return {"messages":[response]} # this update the state["messages"]


def should_continue(state:AgentState)->AgentState:
    last_message = state["messages"][-1]
    if not last_message.tool_calls:
        return "end"
    else:
        return "continue"
    

graph = StateGraph(AgentState)
graph.add_node("our_agent",model_call)

tool_node = ToolNode(tools=tool)
graph.add_node("tools",tool_node)
graph.set_entry_point("our_agent")

graph.add_conditional_edges(
    "our_agent",
    should_continue,
    {
        "continue": "tools",
        "end": END
    }
)

graph.add_edge("tools","our_agent")
app = graph.compile()


def print_stream(stream):
    for s in stream:
        msg = s["message"][-1]
        if isinstance(msg, tuple):
            print(msg)
        else:
            msg.pretty_print()

inputs = {"messages":["user", "add 12 , 13"]}
print_stream(app.stream(inputs,stream_mode="values"))