

from langchain_openai import ChatOpenAI


def call_llm(model:str)-> ChatOpenAI:
    """Call the LLM model with the specified model name."""
    