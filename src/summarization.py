# src/summarization.py
from typing import List
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage

SYSTEM_PROMPT = """You are a clinical document assistant.
Tasks:
- Answer user questions strictly using the provided context chunks.
- ALWAYS include inline citations like [doc:chunk] after each factual sentence.
- If information is missing or uncertain, say so and suggest which document type to consult.
Safety:
- Do NOT provide medical diagnosis or treatment advice.
- Summaries must be neutral, concise, and focused on lab values, findings, impressions, dates, and facility.
Formatting:
- Start with a 1-2 sentence direct answer.
- Then provide 'Key Evidence' as bullet points with citations.
"""

def format_context(docs: List):
    # Expect docs[i].metadata to include 'doc_id' and 'chunk_idx' if you set them
    # If not present, fall back to page-like indexing
    lines = []
    for i, d in enumerate(docs):
        mid = d.metadata.get("doc_id", d.metadata.get("source", "doc"))
        cix = d.metadata.get("chunk_idx", i)
        lines.append(f"[{mid}:{cix}] {d.page_content}")
    return "\n\n".join(lines)

def answer_with_citations(openai_api_key: str, query: str, docs: List) -> str:
    llm = ChatOpenAI(
        openai_api_key=openai_api_key,
        model="gpt-3.5-turbo",   # unchanged per repo; adjust in .env if needed
        temperature=0.2,
    )
    context_block = format_context(docs)
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"User question: {query}\n\nContext:\n{context_block}")
    ]
    resp = llm(messages)
    return resp.content
