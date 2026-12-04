import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

ROOT = Path(__file__).parent
DOCS_DIR = ROOT / "documents"
MODEL = "openai/gpt-oss-20b"
load_dotenv(ROOT / ".env")

st.set_page_config(page_title="JRU Student Handbook Assistant", page_icon="📚")
st.title("JRU Student Handbook Assistant")
st.caption("Ask questions about the uploaded JRU handbooks and guides. Answers are grounded in the indexed documents.")

@st.cache_resource(show_spinner="Reading and indexing handbook documents…")
def make_retriever():
    documents = []
    for path in sorted(DOCS_DIR.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".pdf", ".txt", ".md"}:
            continue
        try:
            loaded = PyPDFLoader(str(path)).load() if path.suffix.lower() == ".pdf" else TextLoader(str(path), encoding="utf-8").load()
            for doc in loaded:
                if doc.page_content.strip():
                    doc.metadata["source"] = path.name
                    documents.append(doc)
        except Exception as exc:
            st.warning(f"Could not read {path.name}: {exc}")
    if not documents:
        raise RuntimeError(f"No readable PDF, TXT, or MD files found in {DOCS_DIR}.")
    chunks = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100).split_documents(documents)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2", encode_kwargs={"normalize_embeddings": True})
    return Chroma.from_documents(chunks, embeddings).as_retriever(search_kwargs={"k": 4})

key = os.getenv("GROQ_API_KEY")
if not key:
    try:
        key = st.secrets.get("GROQ_API_KEY")
    except Exception:
        key = None
if not key or key == "your_groq_api_key_here":
    st.error("Set GROQ_API_KEY in your local .env file or your hosting provider's secrets.")
    st.stop()

try:
    retriever = make_retriever()
except Exception as exc:
    st.error(f"Could not prepare the document search index: {exc}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask about JRU policies, calendars, or student guides…")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the handbooks and preparing an answer…"):
            try:
                docs = retriever.invoke(question)
                context = "\n\n".join(f"[Source: {d.metadata.get('source', 'document')}, page {int(d.metadata.get('page', 0)) + 1}]\n{d.page_content}" for d in docs)
                response = Groq(api_key=key).chat.completions.create(
                    model=MODEL,
                    temperature=0,
                    max_completion_tokens=700,
                    messages=[
                        {"role": "system", "content": "You are a JRU student handbook assistant. Answer using only the supplied context. If the answer is not supported by it, clearly say you could not find it in the available documents. Include source filenames and page numbers when possible."},
                        {"role": "user", "content": f"Question: {question}\n\nRetrieved context:\n{context}"},
                    ],
                )
                answer = response.choices[0].message.content or "I could not produce an answer from the available documents."
                sources = sorted({f"{d.metadata.get('source', 'document')} (page {int(d.metadata.get('page', 0)) + 1})" for d in docs})
                answer += "\n\n**Sources:** " + "; ".join(sources)
            except Exception as exc:
                answer = f"Request failed: {exc}"
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})


