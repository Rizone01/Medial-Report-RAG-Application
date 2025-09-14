# src/ingestion.py
import re
from typing import List, Dict, Optional
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain.docstore.document import Document

PII_PATTERNS = [
    # VERY simple patterns to avoid new deps; adjust as needed
    (r"\b\d{13,16}\b", "[REDACTED_ID]"),          # generic long IDs / MRNs
    (r"\b\d{4}-\d{2}-\d{2}\b", "[REDACTED_DATE]"),# ISO dates
    (r"\b\d{3}-\d{2}-\d{4}\b", "[REDACTED_SSN]"), # US-style SSN if present in studies
    (r"\b(\+?\d{1,3}[-.\s]?)?\d{3}[-.\s]?\d{7}\b", "[REDACTED_PHONE]"),
    (r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", "[REDACTED_EMAIL]"),
]

def maybe_redact(text: str, enable: bool) -> str:
    if not enable: 
        return text
    out = text
    for pat, repl in PII_PATTERNS:
        out = re.sub(pat, repl, out, flags=re.IGNORECASE)
    return out

def build_text_splitter():
    # Medical reports benefit from slightly smaller overlap for tables & findings
    return RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=150,
        separators=["\n\n", "\n", " ", ""]
    )

def make_docs(raw_texts: List[str], base_metadata: Dict, redact_pii: bool) -> List[Document]:
    splitter = build_text_splitter()
    docs: List[Document] = []
    for text in raw_texts:
        text = maybe_redact(text, redact_pii)
        for chunk in splitter.split_text(text):
            docs.append(Document(page_content=chunk, metadata=base_metadata.copy()))
    return docs

def index_into_chroma(docs: List[Document], persist_dir: str, openai_api_key: str):
    embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key)
    Chroma.from_documents(
        docs,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name="medical_reports"
    )
