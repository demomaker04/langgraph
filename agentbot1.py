from typing import TypedDict, List
from langchain_core.messages import HumanMessage
from langchain_ollama import OllamaLLM as Ollama
from langgraph.graph import StateGraph, START, END
import time

class AgentState(TypedDict):
    messages: List[HumanMessage]

llm = Ollama(model="phi3")
# llm = Ollama(model="gpt-oss")
def process(state: AgentState) -> AgentState:
    starttime = time.time()
    response = llm.invoke(state["messages"])
    print(f"\nAI: {response}")
    print(f"Response time: {time.time() - starttime:.2f} seconds")
    return state

graph = StateGraph(AgentState)
graph.add_node("process", process)
graph.add_edge(START, "process")
graph.add_edge("process", END) 
agent = graph.compile()

user_input = input("Enter: ")
while user_input != "exit":
    agent.invoke({"messages": [HumanMessage(content=user_input)]})
    user_input = input("Enter: ")