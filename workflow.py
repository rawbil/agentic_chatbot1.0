from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt, Command
import sqlite3
from pathlib import Path
from pydantic import BaseModel, Field
from typing import Annotated, TypedDict
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from dotenv import load_dotenv
load_dotenv()

from langgraph.prebuilt import ToolNode, tools_condition
from langchain_tavily import TavilySearch
from langchain_core.tools import tool
import requests, math, os

model = ChatGroq(
    model="openai/gpt-oss-120b"
)
# model = ChatOpenAI(
#     model='gpt-4o-mini'
# )

database_path = Path(__file__).with_name("checkpoint.db")
conn = sqlite3.connect(database=database_path, check_same_thread=False)


checkpoint = SqliteSaver(conn)


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    
    
graph = StateGraph(ChatState)

#* Tools

#! Tavily Search Tool
tavily = TavilySearch(
        topic='general',
        max_results=5,
        search_depth="advanced"
    
)

#! Calculator tool
@tool
def calculator_tool(expression: str):
    """Perform mathematical calculations"""
    
    try:
      allowed = {
          "math": math,
          "abs": abs,
          "round": round,
          "min": min,
          "max": max,
          "sum": sum
      }
      
      result = eval(expression, {"__builtin__"}, allowed)
      return str(result)
      
    except Exception as e:
      return f"Calculation error: {str(e)}"
  
  
#! Weather tool
weatherstack_api_key = os.environ['WEATHERSTACK_API_KEY']
@tool
def get_weather(city: str):
    """
    Fetch current weather information of a city
    """
    
    url = f"http://api.weatherstack.com/current?access_key={weatherstack_api_key}&query={city}"
    
    r = requests.get(url)
    
    data = r.json()
    if "current" not in data:
        return f"Could not fetch weather data for {city}"
    
    
    return (
        f"City: {city}",
        f"Temperature: {data["current"]["temperature"]} degrees celcius",
        f"Weather: {data["current"]["weather_descriptions"][0]}",
        f"Humidity: {data["current"]["humidity"]}%"
        )

#! Stock Purchasing tool
@tool
def purchase_stock(symbol: str, amount: int):
  """
  Stock Buying tool.
  Anytime the user wants to purchase a stock, invoke this tool.
  It uses Human-In-The-Loop to interrupt the user and ask them if they want to continue.
  If yes, we purchase the stock, else we stop execution.
  NOTE: This is a mockup and not a real stock tool.
  """

  decision = interrupt({
      "action": "purchase_stock",
      "symbol": symbol,
      "amount": amount,
      "question": f"Approve purchase of {amount} shares of {symbol}?",
  })

  if decision is True or str(decision).lower() in {"yes", "approve", "approved"}:
    return {
        "Symbol": symbol,
        "Amount": amount,
        "message": f"Purchased {amount} of {symbol}"
    }

  return {
      "Symbol": None,
      "Amount": None,
      "message": f"Purchase of {amount} of {symbol} Cancelled"
  }


tools = [tavily, calculator_tool, get_weather, purchase_stock]

llm_with_tools = model.bind_tools(tools)

# define chat node
def chat_node(state: ChatState):
    messages = state['messages']
    response = llm_with_tools.invoke([
        SystemMessage(
            content=(
                "For stock purchase requests, call the purchase_stock tool as soon "
                "as the user has specified a stock and quantity. Do not ask for "
                "confirmation in chat; the application will show a Yes/No dialog "
                "before the purchase is completed. If the stock or quantity is "
                "missing, ask only for the missing detail."
            )
        ),
        *messages,
    ])
    
    return {
        'messages': [response]
    }

# define tool node
tool_node = ToolNode(tools)
    
graph.add_node(chat_node)
graph.add_node(tool_node)

graph.add_edge(START, 'chat_node')

# if the llm asked for a tool, go to the tool_node, else finish
graph.add_conditional_edges('chat_node', tools_condition)

graph.add_edge('tools', 'chat_node')

graph.add_edge('chat_node', END)

workflow = graph.compile(checkpointer=checkpoint)

# Get List of all threads
def get_all_threads():
    all_threads = set()
    for chk in checkpoint.list(None):
        all_threads.add(chk.config['configurable']['thread_id'])
        
    return list(all_threads)


def get_thread_messages(thread_id: str):
    snapshot = workflow.get_state(
        {"configurable": {"thread_id": thread_id}}
    )
    return snapshot.values.get("messages", [])
