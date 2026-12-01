import streamlit as st
import PyPDF2
from langchain.schema import Document
from langchain_chroma import Chroma
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
import tempfile
import os
import shutil

# Page configuration
st.set_page_config(
    page_title="Document Q&A with RAG",
    page_icon="📚",
    layout="wide"
)

# Initialize session state
if 'vdb' not in st.session_state:
    st.session_state.vdb = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'document_processed' not in st.session_state:
    st.session_state.document_processed = False

def extract_text_from_pdf(pdf_file):
    """Extract text from uploaded PDF file"""
    text = ''
    pdf_reader = PyPDF2.PdfReader(pdf_file)
    for page in pdf_reader.pages:
        text += page.extract_text()
    return text

def chunk_text(text, chunk_size=500):
    """Split text into chunks for better retrieval"""
    words = text.split()
    chunks = []
    current_chunk = []
    current_size = 0
    
    for word in words:
        current_chunk.append(word)
        current_size += 1
        
        if current_size >= chunk_size:
            chunks.append(' '.join(current_chunk))
            current_chunk = []
            current_size = 0
    
    if current_chunk:
        chunks.append(' '.join(current_chunk))
    
    return chunks

def create_vector_db(text):
    """Create vector database from document text"""
    # Chunk the text
    chunks = chunk_text(text)
    
    # Create Document objects
    documents = [Document(page_content=chunk, metadata={"chunk_id": i}) 
                 for i, chunk in enumerate(chunks)]
    
    # Create embeddings
    embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # Create temporary directory for vector database
    temp_dir = tempfile.mkdtemp()
    
    # Create vector database
    vdb = Chroma.from_documents(
        documents=documents,
        embedding=embedding,
        persist_directory=temp_dir
    )
    
    return vdb, temp_dir

def setup_rag_pipeline(vdb, api_key, model_choice):
    """Setup RAG pipeline with LLM"""
    # Create prompt template
    template = """Use the following document context to answer the question. 
    If you cannot find the answer in the context, say so.
    
    Context: {context}
    
    Question: {question}
    
    Answer:"""
    
    prompt = PromptTemplate(template=template, input_variables=['context', 'question'])
    
    # Setup LLM based on user choice
    if model_choice == "OpenRouter (Free)":
        llm = ChatOpenAI(
            base_url="https://openrouter.ai/api/v1",
            model="openai/gpt-3.5-turbo",
            temperature=0,
            api_key=api_key,
        )
    else:
        llm = ChatOpenAI(
            temperature=0,
            api_key=api_key,
        )
    
    # Create retriever
    retriever = vdb.as_retriever(search_kwargs={'k': 5})
    
    # Create RAG pipeline
    rag_pipeline = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff"
    )
    
    return rag_pipeline

# Sidebar for configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # API Key input
    model_choice = st.selectbox(
        "Select LLM Provider",
        ["OpenRouter (Free)", "OpenAI"]
    )
    
    if model_choice == "OpenRouter (Free)":
        api_key = st.text_input(
            "OpenRouter API Key",
            type="password",
            help="Get your free API key from https://openrouter.ai/"
        )
    else:
        api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            help="Enter your OpenAI API key"
        )
    
    st.divider()
    
    # File upload
    st.header("📤 Upload Document")
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=['pdf'],
        help="Upload a PDF document to query"
    )
    
    if uploaded_file and api_key:
        if st.button("Process Document", type="primary"):
            with st.spinner("Processing document..."):
                try:
                    # Extract text
                    text = extract_text_from_pdf(uploaded_file)
                    
                    # Create vector database
                    vdb, temp_dir = create_vector_db(text)
                    
                    # Store in session state
                    st.session_state.vdb = vdb
                    st.session_state.temp_dir = temp_dir
                    st.session_state.document_processed = True
                    st.session_state.chat_history = []
                    st.session_state.api_key = api_key
                    st.session_state.model_choice = model_choice
                    
                    st.success("✅ Document processed successfully!")
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"Error processing document: {str(e)}")
    
    if st.session_state.document_processed:
        st.divider()
        if st.button("Clear Document"):
            if 'temp_dir' in st.session_state and os.path.exists(st.session_state.temp_dir):
                shutil.rmtree(st.session_state.temp_dir)
            st.session_state.vdb = None
            st.session_state.document_processed = False
            st.session_state.chat_history = []
            st.rerun()

# Main content area
st.title("📚 Document Q&A with RAG")
st.markdown("Upload a PDF document and ask questions about its content using AI-powered retrieval.")

if not st.session_state.document_processed:
    st.info("👈 Please upload a document and enter your API key in the sidebar to get started.")
    
    # Display instructions
    st.markdown("""
    ### How to use:
    1. **Get an API Key**: 
       - For free option: Sign up at [OpenRouter](https://openrouter.ai/)
       - For OpenAI: Get key from [OpenAI Platform](https://platform.openai.com/)
    2. **Enter your API key** in the sidebar
    3. **Upload a PDF document** using the file uploader
    4. **Click "Process Document"** to analyze the document
    5. **Ask questions** about the document content
    
    ### Features:
    - 📄 PDF document support
    - 🤖 Multiple LLM providers
    - 💬 Chat-like interface
    - 🔍 Intelligent retrieval
    """)
else:
    # Chat interface
    st.success("✅ Document is ready! Ask your questions below.")
    
    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Query input
    query = st.chat_input("Ask a question about your document...")
    
    if query:
        # Add user message to chat
        st.session_state.chat_history.append({"role": "user", "content": query})
        
        with st.chat_message("user"):
            st.markdown(query)
        
        # Generate response
        with st.chat_message("assistant"):
            try:
                # Setup RAG pipeline with streaming
                rag_pipeline = setup_rag_pipeline(
                    st.session_state.vdb,
                    st.session_state.api_key,
                    st.session_state.model_choice
                )
                
                # Get response
                result = rag_pipeline.invoke({"query": query})
                answer = result['result']
                
                # Stream the response
                def stream_response():
                    for word in answer.split():
                        yield word + " "
                
                response = st.write_stream(stream_response())
                
                # Add to chat history
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer
                })
                
            except Exception as e:
                error_msg = f"Error generating response: {str(e)}"
                st.error(error_msg)
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": error_msg
                })
