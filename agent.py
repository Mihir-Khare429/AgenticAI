import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain_core.tools import tool

# 1. Setup your Google API Key
os.environ["GOOGLE_API_KEY"] = "your api key here"  # Replace with your actual API key

# 2. Define a Tool
# This is a simple custom tool. You could also use pre-built tools like TavilySearch.
@tool
def get_weather(city: str):
    """Get the current weather for a specific city."""
    # In a real app, you would call a weather API here.
    # We will return dummy data for demonstration.
    if "new york" in city.lower():
        return "It is cloudy and 55 degrees in New York."
    elif "london" in city.lower():
        return "It is rainy and 40 degrees in London."
    else:
        return "Weather data not available for this location."

# 3. Initialize the Gemini Model
# We use Gemini 1.5 Flash as it is fast and cheap for agentic tasks.
llm = ChatGoogleGenerativeAI(
    model="models/gemini-2.5-flash",
    temperature=0
)

# 4. Create the Agent
# This automatically binds the tools to the model and sets up the execution loop.
tools = [get_weather]
agent_executor = create_agent(llm, tools)

# 5. Run the Agent
query = "What is the weather in New York? And is it colder than London?"

# The agent receives messages and returns a stream or final state
response = agent_executor.invoke({"messages": [("user", query)]})

# Print the final response from the AI
print(response["messages"][-1].content)