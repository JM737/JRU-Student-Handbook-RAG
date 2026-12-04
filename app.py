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
LEVELS = ("All handbooks", "Elementary", "Junior High School", "Senior High School", "College")
LEVEL_TAGS = {
    "Elementary": ("ESD", "ELEMENTARY"),
    "Junior High School": ("JHS", "JUNIOR HIGH"),
    "Senior High School": ("SHS", "SENIOR HIGH"),
    "College": ("COL", "COLLEGE", "HANDBOOK"),
}
load_dotenv(ROOT / ".env")

st.set_page_config(page_title="JRU Handbook Assistant", page_icon="📚", layout="centered")
st.markdown("""
<style>
:root { --jru-navy: #102a56; --jru-gold: #e2b53f; }
[data-testid="stAppViewContainer"] { background: #f5f7fb; }
[data-testid="stHeader"] { background: rgba(245,247,251,.9); }
.block-container { max-width: 900px; padding-top: 2rem; padding-bottom: 6rem; }
.hero { background: linear-gradient(120deg,#102a56,#1b477b); color:white; padding:1.6rem 1.8rem; border-radius:18px; border-bottom:5px solid #e2b53f; margin-bottom:1.1rem; }
.hero h1 { color:white; font-size:2rem; margin:0 0 .35rem 0; }
.hero p { color:#e4ebf7; margin:0; }
[data-testid="stChatMessage"] { background:white; border:1px solid #e3e8f0; border-radius:14px; padding:.9rem 1rem; }
[data-testid="stChatInput"] { border-color:#cbd5e1; }
[data-testid="stSidebar"] { background:#eef2f8; }
button[kind="secondary"] { border-color:#d7dee9; }
.source-note { color:#43536a; font-size:.88rem; border-left:3px solid #e2b53f; padding:.35rem .65rem; margin:.3rem 0; background:#f8fafc; border-radius:4px; }
</style>
<div class="hero"><h1>📚 JRU Student Handbook Assistant</h1><p>Get clear answers from JRU handbooks, guides, and academic calendars.</p></div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## Find answers")
    selected_level = st.selectbox("Search in", LEVELS)
    st.markdown("---")
    st.markdown("### How it works")
    st.caption("Your question is matched with relevant handbook passages. The assistant answers from those passages and shows the source pages.")
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.markdown("---")
    st.caption("For important decisions, confirm details against the cited official handbook.")

@st.cache_resource(show_spinner="Preparing the handbook search index…")
def make_vectorstore():
    documents = []
    if not DOCS_DIR.exists():
        raise RuntimeError(f"Document folder not found: {DOCS_DIR}")
    for path in sorted(DOCS_DIR.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".pdf", ".txt", ".md"}:
            continue
        try:
            loaded = PyPDFLoader(str(path)).load() if path.suffix.lower() == ".pdf" else TextLoader(str(path), encoding="utf-8").load()
            upper = path.name.upper()
            level = next((name for name, tags in LEVEL_TAGS.items() if any(tag in upper for tag in tags)), "Other")
            for doc in loaded:
                if doc.page_content.strip():
                    doc.metadata["source"] = path.name
                    doc.metadata["level"] = level
                    documents.append(doc)
        except Exception as exc:
            st.warning(f"Could not read {path.name}: {exc}")
    if not documents:
        raise RuntimeError("No readable PDF, TXT, or MD files found in documents/.")
    chunks = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100).split_documents(documents)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2", encode_kwargs={"normalize_embeddings": True})
    return Chroma.from_documents(chunks, embeddings)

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
    vectorstore = make_vectorstore()
except Exception as exc:
    st.error(f"Could not prepare the document search index: {exc}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    st.markdown("### What would you like to know?")
    st.caption("Choose a question to get started, or type your own below.")
    prompts = [
        "When does the Christmas break begin?",
        "What are the enrollment requirements?",
        "Can I pay on the same day I enroll?",
        "Where can I find the academic calendar?",
    ]
    cols = st.columns(2)
    for i, prompt in enumerate(prompts):
        if cols[i % 2].button(prompt, use_container_width=True, key=f"suggestion_{i}"):
            st.session_state.pending_question = prompt

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask about enrollment, calendars, or student policies…")
if not question and st.session_state.get("pending_question"):
    question = st.session_state.pop("pending_question")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching JRU documents…"):
            try:
                search_filter = None if selected_level == "All handbooks" else {"level": selected_level}
                docs = vectorstore.similarity_search(question, k=4, filter=search_filter)
                if not docs:
                    answer = "I couldn't find relevant passages in the selected handbook. Try another document filter or choose All handbooks."
                else:
                    context = "\n\n".join(f"[Source: {d.metadata.get('source', 'document')}, page {int(d.metadata.get('page', 0)) + 1}]\n{d.page_content}" for d in docs)
                    response = Groq(api_key=key).chat.completions.create(
                        model=MODEL, temperature=0, max_completion_tokens=700,
                        messages=[
                            {"role": "system", "content": "You are a JRU student handbook assistant. Answer using only the supplied context. If unsupported, say you could not find the answer in the available documents. Be clear and concise."},
                            {"role": "user", "content": f"Question: {question}\n\nRetrieved context:\n{context}"},
                        ],
                    )
                    answer = response.choices[0].message.content or "I could not produce an answer from the available documents."
                    sources = sorted({f"{d.metadata.get('source', 'document')} · page {int(d.metadata.get('page', 0)) + 1}" for d in docs})
                    answer += "\n\n**Sources**\n" + "\n".join(f"- {source}" for source in sources)
            except Exception as exc:
                answer = f"The request could not be completed: {exc}"
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
