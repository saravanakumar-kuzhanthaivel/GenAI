import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Output format rules: numbered list from 1 to 5, strictly one line per item, "
            "include dish name, key local protein source, approximate calories, and protein grams, "
            "no preamble, no intro text, no extra notes, and no closing remarks.",
        ),
        (
            "human",
            "Suggest 5 healthy Tamil Nadu breakfast ideas made strictly with ingredients "
            "easily available in local Tamil Nadu provision stores, vegetable markets, or bakeries. "
            "Each must have balanced nutrition (carbs, healthy fats, fiber, and protein), "
            "at most {max_calories} calories, and {protein_min} to {protein_max} grams of protein.",
        ),
    ]
)

GENAI_ROOT = Path(__file__).resolve().parent.parent 
load_dotenv(GENAI_ROOT / ".env")

def main() -> None:
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.3,
        api_key=os.environ.get("OPENAI_API_KEY"),
    )

    # LCEL chain: prompt -> model -> string parser
    chain = PROMPT | llm | StrOutputParser()

    reply_text: str = chain.invoke(
        {
            "max_calories": 600,
            "protein_min": 25,
            "protein_max": 30,
        }
    )
    print(reply_text)


if __name__ == "__main__":
    main()
