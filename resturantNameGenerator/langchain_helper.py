import os
os.environ["OMP_NUM_THREADS"] = "1"

from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain, SequentialChain
from langchain_community.llms import LlamaCpp

# ⚠️ No Streamlit imports here

# Load model function
def load_llm(model_path="/home/alishba/Desktop/langchain/Mistral-7B-Instruct-v0.3.Q2_K.gguf"):
    llm = LlamaCpp(
        model_path=model_path,
        n_ctx=512,
        temperature=0.6,
        n_gpu_layers=0
    )
    return llm

# Generate restaurant name and menu items
def generate_restaurant_name_and_items(llm, country):
    # 1. Name Chain
    prompt_template_name = PromptTemplate(
        input_variables=["country"],
        template="[INST]I want to open a restaurant in {country}. Give me 1 name suggestion.[/INST]"
    )
    name_chain = LLMChain(prompt=prompt_template_name, llm=llm, output_key="resturant_name")
    
    # 2. Item Chain
    prompt_template_items = PromptTemplate(
        input_variables=["resturant_name", "country"],
        template="[INST]Suggest a comma-separated list of authentic menu items for a restaurant named '{resturant_name}' in {country}[/INST]"
    )
    item_chain = LLMChain(prompt=prompt_template_items, llm=llm, output_key="menu_items")
    
    # 3. Sequential Chain
    chain = SequentialChain(
        chains=[name_chain, item_chain],
        input_variables=["country"],
        output_variables=["resturant_name", "menu_items"],
        verbose=True
    )
    
    response = chain.invoke({"country": country})
    return response
