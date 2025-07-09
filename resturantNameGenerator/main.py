import streamlit as st
from langchain_helper import load_llm, generate_restaurant_name_and_items

st.title("🍽️ Restaurant Name & Menu Generator")

@st.cache_resource
def cached_llm():
    return load_llm()

llm = cached_llm()

country_input = st.text_input("Enter country name", "Italy")

if st.button("Generate"):
    try:
        with st.spinner("Generating restaurant name and menu items..."):
            result = generate_restaurant_name_and_items(llm, country_input)
            st.success("✅ Generation Complete")
            st.subheader("Restaurant Name")
            st.write(result["resturant_name"])
            st.subheader("Menu Items")
            st.write(result["menu_items"])
    except Exception as e:
        st.error(f"Error: {e}")
