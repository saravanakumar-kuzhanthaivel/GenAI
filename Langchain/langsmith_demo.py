import sys
from pathlib import Path
from dotenv import load_dotenv

# Need to use this code block for all the programs that use langsmith, so that the environment variables are set up correctly.
GENAI_ROOT = Path(__file__).resolve().parent.parent  # D:\AI Projects\GenAI
if str(GENAI_ROOT) not in sys.path:
    sys.path.insert(0, str(GENAI_ROOT))

from common.langsmith_env import configure_langsmith_env
from os import environ,getenv

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv(GENAI_ROOT / ".env")
configure_langsmith_env(GENAI_ROOT / ".env")

environ["LANGSMITH_PROJECT"] = "Langsmith_Demo"
#print(environ.get("LANGSMITH_PROJECT"))

prompt = ChatPromptTemplate.from_template("Explain {topic} in one simple sentence.")
model = ChatOpenAI(model="gpt-4o-mini")
chain = prompt | model | StrOutputParser()

# This run is automatically recorded in LangSmith.
print(chain.invoke({"topic": "Oracle goldengate cloud service"}))

