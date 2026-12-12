from langchain.agents import create_agent
from langchain.chat_models import ChatOpenAI
from .tools.read_tool import list_files, read_file, read_file_lines



model = ChatOpenAI(
    model=
)