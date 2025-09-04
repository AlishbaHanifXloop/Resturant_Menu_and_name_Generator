import streamlit as st
from langchain_helper import load_llm, generate_restaurant_name_and_items

# Streamlit page config
st.set_page_config(page_title="Restaurant Generator", page_icon="🍽️", layout="centered")
st.title("🍽️ Restaurant Name & Menu Generator")

# Cache LLM for faster reruns
@st.cache_resource
def cached_llm():
    return load_llm()

llm = cached_llm()

# Input
country_input = st.text_input("Enter country name", "Italy")

if st.button("Generate"):
    try:
        with st.spinner("Generating restaurant name and menu items..."):
            result = generate_restaurant_name_and_items(llm, country_input)
            st.success("✅ Generation Complete")

            # -------------------------------
            # Restaurant Name (first line bold)
            # -------------------------------
            st.subheader("Restaurant Name")
            restaurant_parts = result["restaurant_name"].split("\n", 1)
            st.markdown(f"**{restaurant_parts[0].strip()}**")
            if len(restaurant_parts) > 1:
                st.write(restaurant_parts[1].strip())  # description below name

            # -------------------------------
            # Menu Items (bullet list with stars)
            # -------------------------------
            st.subheader("Menu Items")
            items = result["menu_items"]
            if isinstance(items, str):
                items = items.split(",")
            for item in items:
                st.markdown(f"- ⭐ {item.strip()}")

    except Exception as e:
        st.error(f"❌ Error: {e}")
