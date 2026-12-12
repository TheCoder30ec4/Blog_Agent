from deepagents import create_deep_agent
from langchain_openai import ChatOpenAI
import os 
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file if present


def web_search_tool(query: str) -> str:
    """Search the web for up-to-date information about a topic.

    Args:
        query: What to search for, e.g. "latest AI news".
    """
    # Implement your web search logic here
    print(f"Searching the web for: {query}")
    return f"Weather at hyderabad is 30 degrees Celsius"  # Replace with actual search results

model = ChatOpenAI(
    base_url="https://llm-gateway.ch-varun.xyz/v1",
    api_key=os.environ["OPENAI_API_KEY"],          # a real key from the API keys page
    model="gemma4:26b-q3",                          # a real model id, not YOUR_MODEL
    timeout=300,                                   # a cold model can take >60 s to start
    default_headers={
        "CF-Access-Client-Id": os.environ["CF_ACCESS_CLIENT_ID"],
        "CF-Access-Client-Secret": os.environ["CF_ACCESS_CLIENT_SECRET"],
    },
)



agent = create_deep_agent(
    model=model,
    system_prompt="You are a helpful assistant.",
    tools=[web_search_tool], # add your tools here
)

result = agent.invoke({"messages": [{"role": "user", "content": "How is the weather in Hyderabad?"}]})

# Print the agent's response
print(result["messages"][-1].content)
