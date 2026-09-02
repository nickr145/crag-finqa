import requests
import streamlit as st

st.set_page_config(page_title="Financial CRAG Engine", page_icon="\U0001F4B9")

st.title("Financial CRAG Engine")
st.caption("Corrective RAG for Financial Data using LangGraph & Claude")

API_URL = "http://localhost:8000/v1/query"

query = st.text_input("Enter a financial query:", "What was the net revenue in 2018?")

if st.button("Submit Query"):
    with st.spinner("Processing..."):
        try:
            res = requests.post(API_URL, json={"query": query}, timeout=60)
            res.raise_for_status()
            data = res.json()
        except requests.exceptions.ConnectionError:
            st.error(f"Could not reach the CRAG API at {API_URL}. Is `python app.py` running?")
        except requests.exceptions.RequestException as e:
            st.error(f"Request failed: {e}")
        else:
            st.subheader("System Execution Trace")

            action = data["action"]
            action_box = {"CORRECT": st.success, "INCORRECT": st.error, "AMBIGUOUS": st.warning}.get(
                action, st.info
            )
            action_box(f"**Action Triggered:** {action}")

            st.write(f"**Confidence Scores:** {data['confidence_scores']}")

            st.subheader("Generated Response")
            # Financial answers are full of literal "$" amounts, which
            # Streamlit's markdown renderer otherwise treats as LaTeX math
            # delimiters (e.g. "$705.4 million) and 2017 ($" gets rendered
            # as a formula). Escape them so the answer displays as plain text.
            st.write(data["final_answer"].replace("$", "\\$"))
