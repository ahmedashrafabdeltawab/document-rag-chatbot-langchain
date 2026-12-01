import os
import tempfile
import streamlit as st
import PyPDF2

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

from langchain_core.prompts import PromptTemplate
from langchain.chains.retrieval_qa.base import RetrievalQA

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CV RAG Assistant",
    page_icon="📄",
    layout="centered",
)

st.title("📄 CV RAG Assistant")
st.markdown("Upload a CV (PDF), configure your API settings, and ask anything about it.")

# ── Session state ───────────────────────────────────────────────────────────────
if "vdb" not in st.session_state:
    st.session_state.vdb = None
if "rag_pipeline" not in st.session_state:
    st.session_state.rag_pipeline = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ── Sidebar – configuration ─────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")

    api_key = st.text_input(
        "OpenRouter API Key",
        type="password",
        placeholder="sk-or-v1-...",
        help="Your OpenRouter API key. Get one at openrouter.ai",
    )

    model_name = st.text_input(
        "Model",
        value="openai/gpt-4o-mini",
        help="Any model available on OpenRouter, e.g. openai/gpt-4o-mini",
    )

    temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.05)

    st.divider()
    st.header("📂 Upload CV")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

    sections_input = st.text_area(
        "CV Section Headers (one per line)",
        value="\n".join([
            "Education",
            "Profile Summary",
            "Training and Courses",
            "Projects",
            "Technical  Skills",
            "Personal Skills",
            "Languages",
            "Additional Experience",
        ]),
        help="List the exact section headings that appear in the CV.",
    )

    build_btn = st.button("🔨 Build Knowledge Base", use_container_width=True)

# ── Helper functions ────────────────────────────────────────────────────────────

def extract_text_from_pdf(file_bytes: bytes) -> str:
    reader = PyPDF2.PdfReader(file_bytes)
    return "".join(page.extract_text() or "" for page in reader.pages)


def chunk_by_sections(text: str, sections: list[str]) -> list[Document]:
    current_header = "Header"
    content = ""
    documents = []
    for word in text.split():
        word = word.strip()
        if word in sections:
            if content.strip():
                documents.append(
                    Document(page_content=content, metadata={"section": current_header})
                )
            current_header = word
            content = ""
        else:
            content += word + "\n"
    if content.strip():
        documents.append(
            Document(page_content=content, metadata={"section": current_header})
        )
    return documents


def build_rag(documents: list[Document], api_key: str, model: str, temp: float):
    with st.spinner("Loading embedding model (first run may take a minute)…"):
        embedding = HuggingFaceEmbeddings(model_name="intfloat/e5-large-v2")

    with st.spinner("Building vector database…"):
        tmpdir = tempfile.mkdtemp()
        vdb = Chroma.from_documents(
            documents=documents,
            embedding=embedding,
            persist_directory=tmpdir,
        )

    llm = ChatOpenAI(
        base_url="https://openrouter.ai/api/v1",
        model=model,
        temperature=temp,
        api_key=api_key,
    )

    prompt = PromptTemplate(
        template="""Use the following document to answer the question:
{context}

Question: {question}
Answer:""",
        input_variables=["context", "question"],
    )

    rag_pipeline = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vdb.as_retriever(search_kwargs={"k": 5}),
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt},
    )
    return vdb, rag_pipeline


# ── Build knowledge base ────────────────────────────────────────────────────────
if build_btn:
    if not uploaded_file:
        st.sidebar.error("Please upload a PDF first.")
    elif not api_key:
        st.sidebar.error("Please enter your OpenRouter API key.")
    else:
        sections = [s.strip() for s in sections_input.strip().splitlines() if s.strip()]
        text = extract_text_from_pdf(uploaded_file)
        documents = chunk_by_sections(text, sections)

        if not documents:
            st.sidebar.warning("No sections found. Check that your section headers match the PDF exactly.")
        else:
            st.sidebar.success(f"Found {len(documents)} section(s) in the CV.")
            vdb, rag = build_rag(documents, api_key, model_name, temperature)
            st.session_state.vdb = vdb
            st.session_state.rag_pipeline = rag
            st.session_state.chat_history = []
            st.sidebar.success("✅ Knowledge base ready! Start chatting below.")

# ── Chat interface ──────────────────────────────────────────────────────────────
st.divider()

if st.session_state.rag_pipeline is None:
    st.info("👈 Upload a CV and click **Build Knowledge Base** to get started.")
else:
    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # New question
    query = st.chat_input("Ask something about the CV…")
    if query:
        st.session_state.chat_history.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                result = st.session_state.rag_pipeline.invoke({"query": query})
                answer = result.get("result", "No answer returned.")
            st.markdown(answer)

        st.session_state.chat_history.append({"role": "assistant", "content": answer})

    # Clear chat button
    if st.session_state.chat_history:
        if st.button("🗑️ Clear chat"):
            st.session_state.chat_history = []
            st.rerun()
