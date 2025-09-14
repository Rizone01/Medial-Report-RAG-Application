# app.py
import os
import io
import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader

from src.ingestion import make_docs, index_into_chroma
from src.retrieval import get_store, build_where_filter, retrieve
from src.summarization import answer_with_citations

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_db")

st.set_page_config(page_title="MedRAG Assistant", page_icon="🩺", layout="wide")
st.title("🩺 MedRAG — Medical Report Q&A")
st.caption("Upload clinical PDFs and ask grounded questions. No diagnoses. Educational use only.")

tabs = st.tabs(["Upload Reports", "Ask Questions"])

with tabs[0]:
    st.subheader("Upload medical PDFs")
    redact = st.toggle("Redact obvious PII (simple regex)", value=True, help="Lightweight, not HIPAA-grade.")
    col1, col2 = st.columns(2)
    with col1:
        patient_id = st.text_input("Patient ID (optional)", "")
        doc_type   = st.selectbox("Document type", ["Lab Report","Radiology Report","Discharge Summary","Prescription","Other"])
        facility   = st.text_input("Facility / Hospital", "")
    with col2:
        doc_date   = st.date_input("Document date")
        test_type  = st.text_input("Lab/Test type (e.g., CBC, LFT, CT Chest)", "")

    files = st.file_uploader("PDF files", type=["pdf"], accept_multiple_files=True)
    if st.button("Process Documents") and files:
        raw_texts = []
        for f in files:
            pdf = PdfReader(io.BytesIO(f.read()))
            pages = [p.extract_text() or "" for p in pdf.pages]
            raw_texts.append("\n\n".join(pages))

        base_md = {
            "patient_id": patient_id or "",
            "doc_type": doc_type,
            "facility": facility or "",
            "doc_date": str(doc_date),
            "test_type": test_type or "",
            # optional IDs for traceability; not stored if you want stricter privacy
            "source": "uploaded_pdf"
        }

        docs = make_docs(raw_texts, base_md, redact_pii=redact)
        index_into_chroma(docs, persist_dir=PERSIST_DIR, openai_api_key=OPENAI_API_KEY)
        st.success(f"Indexed {sum(t.count('\\n\\n')+1 for t in raw_texts)} chunks into Chroma.")

with tabs[1]:
    st.subheader("Ask about the uploaded medical records")
    q = st.text_input("Your question", placeholder="e.g., What were the abnormal lab findings on the latest CBC?")
    colf1, colf2, colf3, colf4 = st.columns(4)
    with colf1:
        f_patient = st.text_input("Filter: Patient ID", "")
    with colf2:
        f_doc_type = st.selectbox("Filter: Doc type", ["Any","Lab Report","Radiology Report","Discharge Summary","Prescription","Other"])
    with colf3:
        f_start = st.text_input("Filter: Start date (YYYY-MM-DD)", "")
    with colf4:
        f_end   = st.text_input("Filter: End date (YYYY-MM-DD)", "")
    f_facility = st.text_input("Filter: Facility", "")

    k = st.slider("Results to retrieve", min_value=2, max_value=12, value=6, step=1)

    if st.button("Search & Answer") and q:
        store = get_store(PERSIST_DIR, OPENAI_API_KEY)
        where = build_where_filter(
            patient_id=f_patient or None,
            doc_type=None if f_doc_type=="Any" else f_doc_type,
            facility=f_facility or None,
            start_date=f_start or None,
            end_date=f_end or None
        )
        docs = retrieve(store, q, k=k, where=where)
        if not docs:
            st.warning("No matching context found. Try widening filters or uploading more reports.")
        else:
            out = answer_with_citations(OPENAI_API_KEY, q, docs)
            st.markdown(out)
            with st.expander("Show retrieved chunks"):
                for i, d in enumerate(docs):
                    st.code(f"[{d.metadata.get('doc_id','doc')}:{i}] {d.page_content[:1000]}")
