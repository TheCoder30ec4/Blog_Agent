import os
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file if present

llm = ChatOpenAI(
    base_url="https://llm-gateway.ch-varun.xyz/v1",
    api_key=os.environ["OPENAI_API_KEY"],          # a real key from the API keys page
    model="gemma4:e2b",                          # a real model id, not YOUR_MODEL
    timeout=300,
    default_headers={
        "CF-Access-Client-Id": os.environ["CF_ACCESS_CLIENT_ID"],
        "CF-Access-Client-Secret": os.environ["CF_ACCESS_CLIENT_SECRET"],
    },
)
print(llm.invoke("Hello!"))