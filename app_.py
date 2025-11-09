# app_streamlit.py
import streamlit as st
import tempfile
from ocr_backend import ocr_pdf, pages_to_text
from dotenv import load_dotenv
load_dotenv()

st.set_page_config(page_title="PDF OCR (Groq)", layout="wide")
st.title("PDF OCR using Groq (vision-capable model)")

uploaded = st.file_uploader("Upload a PDF (text or scanned)", type=["pdf"])
if uploaded is not None:
    st.info("Processing — this will send image pages to Groq if needed.")
    with st.spinner("Running OCR..."):
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(uploaded.read())
            tmp_name = tmp.name

        pages = ocr_pdf(tmp_name)
        text = pages_to_text(pages)

        # show per-page
        for i, p in enumerate(pages):
            st.subheader(f"Page {i+1}")
            if "|" in p and "---" in p:
                st.markdown(p, unsafe_allow_html=False)
            else:
                st.code(p[:2000] + ("..." if len(p) > 2000 else ""), language="text")
        st.download_button("Download full text (.txt)", text, file_name=f"{uploaded.name}.txt")
        st.sidebar.success("✅ Using local Ollama model: llama3.2-vision")
        st.success("Done.")
