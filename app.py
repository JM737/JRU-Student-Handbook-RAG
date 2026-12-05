import os
import time
import uuid
from html import escape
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

st.set_page_config(page_title="JRU Student Handbook Assistant", page_icon="JRU", layout="centered")

if "conversations" not in st.session_state:
    first_chat_id = uuid.uuid4().hex
    st.session_state.conversations = [{
        "id": first_chat_id,
        "title": "New chat",
        "messages": [],
        "updated_at": time.time(),
    }]
    st.session_state.current_chat_id = first_chat_id

def active_conversation():
    return next(
        chat for chat in st.session_state.conversations
        if chat["id"] == st.session_state.current_chat_id
    )

st.markdown("""
<style>
:root { --navy: #8fb7f0; --navy-dark: #071629; --gold: #e2b43b; --ink: #e8eef8; --muted: #b8c5d8; --line: #2a3c54; }
[data-testid="stAppViewContainer"] { background: #0b1220; color: var(--ink); }
[data-testid="stHeader"] { background: rgba(11,18,32,.94); }
.block-container { max-width: 940px; padding-top: 1.6rem; padding-bottom: 6rem; }
[data-testid="stSidebar"] { background: #111c2d; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] * { color: var(--ink); }
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { color: var(--navy); }
/* Keep the handbook controls readable while reducing the sidebar's vertical footprint. */
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: .55rem; }
[data-testid="stSidebar"] .block-container { padding-top: .8rem; padding-bottom: .8rem; }
[data-testid="stSidebar"] h2 { margin: .2rem 0 .1rem; font-size: 1.15rem; }
[data-testid="stSidebar"] h3 { margin: .15rem 0 0; font-size: 1rem; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { margin-bottom: .25rem; line-height: 1.45; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { margin: 0; }
[data-testid="stSidebar"] hr { margin: .35rem 0; }
[data-testid="stSidebar"] [data-testid="stButton"] button { min-height: 2.55rem; padding: .45rem .7rem; }
[data-testid="stSidebar"] [data-testid="stButton"] button { text-align:left; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.handbook-list { display:grid; gap:.38rem; margin:.05rem 0 .2rem; color:#b8c5d8; font-size:.82rem; line-height:1.35; }
.handbook-list div { overflow-wrap:anywhere; }
.hero { position:relative; overflow:hidden; background:linear-gradient(115deg,#071629 0%,#12345d 58%,#1e4774 100%); color:#fff; padding:2rem 1.9rem 1.5rem !important; border-radius:14px; border:1px solid #35577e; border-bottom:4px solid var(--gold); margin:0 0 1.5rem; box-shadow:0 12px 28px rgba(0,0,0,.22); }
.hero:before { content:""; position:absolute; right:-35px; top:-70px; width:220px; height:220px; border:1px solid rgba(255,255,255,.12); border-radius:50%; box-shadow:0 0 0 24px rgba(255,255,255,.025),0 0 0 48px rgba(255,255,255,.02); }
.hero-brand { color:#e6bd58; text-transform:uppercase; letter-spacing:.16em; font-size:.72rem; line-height:1.5; display:block; font-weight:700; margin:.5rem 0 .55rem; }
.hero h1 { color:#fff !important; font-size:clamp(1.55rem,3vw,2.05rem); margin:0 0 .4rem; letter-spacing:-.02em; }
.hero p { color:#e7eef9 !important; margin:0; font-size:1rem; }
h2, h3 { color:var(--navy); }
p, label, [data-testid="stCaptionContainer"] { color:var(--muted); }
[data-testid="stChatMessage"] { background:#152235; color:var(--ink); border:1px solid var(--line); border-radius:16px; padding:.85rem 1rem; box-shadow:0 3px 12px rgba(21,41,71,.04); transition:border-color .22s ease, box-shadow .22s ease; }
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li { color:var(--ink); }
[data-testid="stChatInput"] { background:#152235; border:1px solid #bdcadd; border-radius:14px; transition:border-color .22s ease, box-shadow .22s ease; }
[data-testid="stChatInput"] textarea { color:var(--ink) !important; }
[data-testid="stChatInput"]:focus-within { border-color:#8fb7f0; box-shadow:0 0 0 3px rgba(143,183,240,.14); }
[data-testid="stChatInput"] textarea::placeholder { color:#68778b !important; opacity:1; }
[data-testid="stSelectbox"] div[data-baseweb="select"] > div { background:#152235; border-color:#3b506b; color:var(--ink); }
[data-testid="stSelectbox"] input { color:var(--ink); }
[data-testid="stButton"] button { background:#17263b; color:#e8eef8; border:1px solid #3b506b; border-radius:12px; min-height:3.2rem; font-weight:600; transition:background-color .24s cubic-bezier(.2,.8,.2,1), border-color .24s cubic-bezier(.2,.8,.2,1), color .24s cubic-bezier(.2,.8,.2,1), box-shadow .24s cubic-bezier(.2,.8,.2,1), transform .24s cubic-bezier(.2,.8,.2,1); }
[data-testid="stButton"] button:hover { background:#233a59; border-color:#8fb7f0; color:#fff; transform:translateY(-2px); box-shadow:0 5px 14px rgba(0,0,0,.18); }
[data-testid="stButton"] button:active { transform:translateY(0); box-shadow:0 2px 6px rgba(0,0,0,.14); }
[data-testid="stButton"] button:focus-visible { box-shadow:0 0 0 3px rgba(143,183,240,.22); }
[data-testid="stAlert"] p { color:inherit; }
@media (prefers-reduced-motion: reduce) { [data-testid="stButton"] button, [data-testid="stChatInput"], [data-testid="stChatMessage"] { transition:none !important; } [data-testid="stButton"] button:hover, [data-testid="stButton"] button:active { transform:none; } }
@media (max-width:640px) { .block-container { padding:1rem 1rem 5rem; } .hero { padding:1.2rem; border-radius:14px; } }
</style>
<div class="hero"><div class="hero-brand">JOSE RIZAL UNIVERSITY | STUDENT SERVICES</div><h1>Student Handbook Assistant</h1></div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## Chats")
    if st.button("＋  New chat", use_container_width=True, type="primary", key="new_chat"):
        chat_id = uuid.uuid4().hex
        st.session_state.conversations.append({
            "id": chat_id,
            "title": "New chat",
            "messages": [],
            "updated_at": time.time(),
        })
        st.session_state.current_chat_id = chat_id
        st.rerun()

    previous_chats = sorted(
        (chat for chat in st.session_state.conversations if chat["messages"]),
        key=lambda chat: chat["updated_at"],
        reverse=True,
    )
    if previous_chats:
        for chat in previous_chats:
            label = chat["title"]
            if len(label) > 34:
                label = label[:31].rstrip() + "..."
            if chat["id"] == st.session_state.current_chat_id:
                label = "* " + label
            if st.button(label, key=f"open_chat_{chat['id']}", use_container_width=True):
                st.session_state.current_chat_id = chat["id"]
                st.rerun()
    else:
        st.caption("Your previous chats will appear here.")
    st.markdown("---")
    st.markdown("## Find answers")
    selected_level = st.selectbox("Search in", LEVELS, index=0)
    st.markdown("### Available handbooks")
    visible_docs = sorted(p.name for p in DOCS_DIR.glob("*.pdf")) if DOCS_DIR.exists() else []
    if visible_docs:
        handbook_items = "".join(f"<div>• &nbsp;{escape(doc_name)}</div>" for doc_name in visible_docs)
        st.markdown(f'<div class="handbook-list">{handbook_items}</div>', unsafe_allow_html=True)
    else:
        st.caption("No handbook PDFs found in the deployed documents folder.")
    st.markdown("---")
    st.markdown("### How it works")
    st.caption("Your question is matched with relevant handbook passages. Answers include the source document and page when available.")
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

conversation = active_conversation()
messages = conversation["messages"]

if not messages:
    st.markdown("### What would you like to know?")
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

for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask about enrollment, calendars, or student policies…")
if not question and st.session_state.get("pending_question"):
    question = st.session_state.pop("pending_question")

if question:
    messages.append({"role": "user", "content": question})
    if conversation["title"] == "New chat":
        conversation["title"] = " ".join(question.split())
    conversation["updated_at"] = time.time()
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching JRU documents…"):
            try:
                if selected_level == "All handbooks":
                    # A global top-4 search can let repeated passages from one
                    # handbook crowd out useful evidence in another. Search each
                    # source independently to preserve the coverage users get when
                    # they select handbooks one at a time.
                    handbook_sources = sorted(
                        path.name
                        for path in DOCS_DIR.rglob("*")
                        if path.is_file() and path.suffix.lower() in {".pdf", ".txt", ".md"}
                    )
                    docs = []
                    for source in handbook_sources:
                        docs.extend(
                            vectorstore.similarity_search(
                                question, k=4, filter={"source": source}
                            )
                        )
                else:
                    docs = vectorstore.similarity_search(
                        question, k=4, filter={"level": selected_level}
                    )
                if not docs:
                    answer = "I couldn't find relevant passages in the selected handbook. Try another document filter or choose All handbooks."
                else:
                    context = "\n\n".join(f"[Source: {d.metadata.get('source', 'document')}, page {int(d.metadata.get('page', 0)) + 1}]\n{d.page_content}" for d in docs)
                    response = Groq(api_key=key).chat.completions.create(
                        model=MODEL, temperature=0, max_completion_tokens=700,
                        messages=[
                            {"role": "system", "content": "You are a JRU student handbook assistant. Answer using only the supplied context. For questions about who holds a role, check administration or officer lists and pair each title with the adjacent person's name. If the context supports an answer, answer directly; if unsupported, say you could not find the answer in the available documents. Be clear and concise."},
                            {"role": "user", "content": f"Question: {question}\n\nRetrieved context:\n{context}"},
                        ],
                    )
                    answer = response.choices[0].message.content or "I could not produce an answer from the available documents."
                    sources = sorted({f"{d.metadata.get('source', 'document')} · page {int(d.metadata.get('page', 0)) + 1}" for d in docs})
                    answer += "\n\n**Sources**\n" + "\n".join(f"- {source}" for source in sources)
            except Exception as exc:
                answer = f"The request could not be completed: {exc}"
        st.markdown(answer)
    messages.append({"role": "assistant", "content": answer})
    conversation["updated_at"] = time.time()
    st.rerun()







