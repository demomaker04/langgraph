from typing import TypedDict, List ,Union
from langchain_core.messages import HumanMessage , AIMessage
from langchain_ollama import OllamaLLM as Ollama
from langgraph.graph import StateGraph, START, END
import time

class AgentState(TypedDict):
    messages: List[Union[HumanMessage|AIMessage]]

llm = Ollama(model="phi3")
# llm = Ollama(model="gpt-oss") too slow

def process(state: AgentState) -> AgentState:
    starttime = time.time()

    response = llm.invoke(state["messages"])

    state["messages"].append(AIMessage(content=response))

    print(f"AI: {response}\n Response time: {time.time() - starttime:.2f} seconds\n")
    print(f"Conversation so far: {[state['messages']]}")


    if(len(state["messages"])>5):
        state["messages"] = state["messages"][-5:]
    return state

graph = StateGraph(AgentState)
graph.add_node("process", process)
graph.add_edge(START, "process")
graph.add_edge("process", END) 
agent = graph.compile()

conversation_history = []

while True:
    user_input = input("Enter: ")
    if user_input == "exit":
        break
    conversation_history.append(HumanMessage(content=user_input))
    results = agent.invoke({"messages": conversation_history})
    conversation_history = results["messages"]


with open("conversation_log.txt", "w") as f:
        for msg in conversation_history:
            if isinstance(msg, HumanMessage):
                f.write(f"User: {msg.content}\n")
            elif isinstance(msg, AIMessage):
                f.write(f"AI: {msg.content}\n")
        f.write("end of conversation\n")
print(f"Conversation logged to conversation_log.txt")