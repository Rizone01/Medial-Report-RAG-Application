# src/retrieval.py
from typing import Optional, Dict, Any
from datetime import datetime
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

def get_store(persist_dir: str, openai_api_key: str):
    return Chroma(
        persist_directory=persist_dir,
        collection_name="medical_reports",
        embedding_function=OpenAIEmbeddings(openai_api_key=openai_api_key)
    )

def build_where_filter(
    patient_id: Optional[str],
    doc_type: Optional[str],
    facility: Optional[str],
    start_date: Optional[str],
    end_date: Optional[str],
) -> Dict[str, Any]:
    filters = []
    if patient_id:
        filters.append({"patient_id": patient_id})
    if doc_type:
        filters.append({"doc_type": doc_type})
    if facility:
        filters.append({"facility": facility})
    if start_date or end_date:
        rng = {}
        if start_date:
            rng["$gte"] = start_date
        if end_date:
            rng["$lte"] = end_date
        filters.append({"doc_date": rng})
    if not filters:
        return {}  # No filter
    if len(filters) == 1:
        return filters[0]
    return {"$and": filters}

def retrieve(store, query: str, k: int, where: Dict[str, Any]):
    # Chroma supports metadata filtering via where=
    retriever = store.as_retriever(search_kwargs={"k": k, "filter": where})
    return retriever.get_relevant_documents(query)
