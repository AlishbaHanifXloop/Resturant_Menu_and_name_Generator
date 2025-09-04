import os
from dotenv import load_dotenv

from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain, SequentialChain
from langchain_google_genai import ChatGoogleGenerativeAI

# Load API key
load_dotenv()
google_key = os.getenv("GEMINI_API_KEY")

if not google_key:
    raise ValueError("❌ GEMINI_API_KEY not found. Please add it in .env")

def load_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=google_key,
        temperature=0.6,
    )

def generate_restaurant_name_and_items(llm, country: str):
    # Restaurant Name
    prompt_template_name = PromptTemplate(
        input_variables=["country"],
        template="I want to open a restaurant in {country}. Give me 1 unique name suggestion."
    )
    name_chain = LLMChain(prompt=prompt_template_name, llm=llm, output_key="restaurant_name")

    # Menu Items
    prompt_template_items = PromptTemplate(
        input_variables=["restaurant_name", "country"],
        template="List 5 authentic menu items for a restaurant named '{restaurant_name}' in {country}'. Only return a clean, comma-separated list of dish names. Do not include descriptions."
    )

    item_chain = LLMChain(prompt=prompt_template_items, llm=llm, output_key="menu_items")

    # Sequential Chain
    chain = SequentialChain(
        chains=[name_chain, item_chain],
        input_variables=["country"],
        output_variables=["restaurant_name", "menu_items"],
        verbose=True,
    )

    return chain.invoke({"country": country})
