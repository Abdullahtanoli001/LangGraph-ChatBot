from langgraph.graph import StateGraph, MessagesState, END, START
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from tools import calculator, search_duckduckgo
import os
from dotenv import load_dotenv

load_dotenv()

# Initialize LLM (without tool binding)
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    groq_api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)

# System prompt with tool instructions
SYSTEM_PROMPT = """You are a helpful AI assistant with access to these tools:

1. calculator(expression: str) - Calculate math expressions
   Example: calculator("25 * 14")

2. search_duckduckgo(query: str) - Search the web
   Example: search_duckduckgo("latest news Pakistan")

When you need to use a tool, respond in this exact format:
TOOL: tool_name
INPUT: input_value

When you have the final answer, respond normally without using tools.

Be helpful and concise."""

class AgentState(MessagesState):
    """Extended state to track tool usage"""
    pass

def chatbot_node(state: AgentState):
    """Main chatbot logic"""
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}

def parse_tool_call(text: str):
    """Parse tool call from LLM response"""
    if "TOOL:" not in text or "INPUT:" not in text:
        return None, None
    
    try:
        lines = text.strip().split("\n")
        tool_name = None
        tool_input = None
        
        for line in lines:
            if line.startswith("TOOL:"):
                tool_name = line.replace("TOOL:", "").strip()
            elif line.startswith("INPUT:"):
                tool_input = line.replace("INPUT:", "").strip()
        
        return tool_name, tool_input
    except:
        return None, None

def tool_node(state: AgentState):
    """Execute tools based on LLM response"""
    last_message = state["messages"][-1]
    
    # Parse tool call
    tool_name, tool_input = parse_tool_call(last_message.content)
    
    if not tool_name:
        return {"messages": []}
    
    # Execute tool
    try:
        if tool_name == "calculator":
            result = calculator.invoke({"expression": tool_input})
        elif tool_name == "search_duckduckgo":
            result = search_duckduckgo.invoke({"query": tool_input})
        else:
            result = f"Unknown tool: {tool_name}"
        
        # Add tool result as a message
        tool_message = HumanMessage(
            content=f"Tool Result ({tool_name}):\n{result}"
        )
        
        return {"messages": [tool_message]}
    
    except Exception as e:
        error_message = HumanMessage(
            content=f"Tool Error: {str(e)}"
        )
        return {"messages": [error_message]}

def should_continue(state: AgentState):
    """Check if we need to call tools or finish"""
    last_message = state["messages"][-1]
    
    # Check if it's a tool call
    if isinstance(last_message, AIMessage):
        tool_name, _ = parse_tool_call(last_message.content)
        if tool_name:
            return "tools"
    
    return END

# Build graph
graph = StateGraph(AgentState)

graph.add_node("chatbot", chatbot_node)
graph.add_node("tools", tool_node)

graph.set_entry_point("chatbot")

graph.add_conditional_edges(
    "chatbot",
    should_continue,
    {
        "tools": "tools",
        END: END
    }
)

graph.add_edge("tools", "chatbot")

# Compile
agent = graph.compile()