import os
import json
import logging
from langchain.schema import Document
from langchain_chroma import Chroma
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_huggingface import HuggingFacePipeline
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import torch

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# CONFIGURATION
JSON_PATH = "universities.json"
CHROMA_DIR = "chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
READER_MODEL_NAME = "HuggingFaceH4/zephyr-7b-beta"  # Generative model for better responses (requires GPU for efficiency)

logger.info("🚀 Starting RAG application...")

# STEP 1: LOAD EXISTING SCRAPED DATA
def load_scraped_data(file_path=JSON_PATH):
    try:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"❌ The file '{file_path}' was not found. Please run the scraping script first.")
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        logger.info(f"📄 Loaded {len(data)} universities from '{file_path}'")
        return data
    except Exception as e:
        logger.error(f"⚠️ Failed to load scraped data: {e}")
        raise

# STEP 2: BUILD OR LOAD VECTOR DATABASE
def build_vector_database():
    try:
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        persist_dir = CHROMA_DIR

        if os.path.exists(persist_dir) and os.listdir(persist_dir):
            logger.info("✅ Chroma DB already exists. Loading it...")
            db = Chroma(persist_directory=persist_dir, embedding_function=embeddings)
        else:
            logger.info("🧠 Building Chroma DB from stored data (universities.json)...")
            data = load_scraped_data()

            # Create documents consistent with the scraping script
            documents = [
                Document(
                    page_content=f"Name: {uni['title']}\nURL: {uni['url']}\n\n{uni['content']}",
                    metadata={"title": uni["title"], "url": uni["url"]}
                )
                for uni in data
            ]

            db = Chroma.from_documents(documents, embeddings, persist_directory=persist_dir)
            logger.info("✅ Chroma DB created and saved successfully!")
        
        return db
    except Exception as e:
        logger.error(f"⚠️ Failed to build/load vector database: {e}")
        raise

# STEP 3: SETUP GENERATIVE LLM FOR RAG
def setup_llm():
    try:
        if torch.cuda.is_available():
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            model = AutoModelForCausalLM.from_pretrained(READER_MODEL_NAME, quantization_config=bnb_config)
        else:
            model = AutoModelForCausalLM.from_pretrained(READER_MODEL_NAME)
        
        tokenizer = AutoTokenizer.from_pretrained(READER_MODEL_NAME)
        
        qa_pipeline = pipeline(
            model=model,
            tokenizer=tokenizer,
            task="text-generation",
            do_sample=True,
            temperature=0.2,
            repetition_penalty=1.1,
            return_full_text=False,
            max_new_tokens=300,
        )
        return HuggingFacePipeline(pipeline=qa_pipeline)
    except Exception as e:
        logger.error(f"⚠️ Failed to setup LLM: {e}. Falling back to lightweight extractive model.")
        # Fallback to lightweight QA model if generative fails
        fallback_pipeline = pipeline("question-answering", model="distilbert-base-uncased-distilled-squad")
        return HuggingFacePipeline(pipeline=fallback_pipeline)

# STEP 4: RAG APPLICATION
def run_rag_app():
    logger.info("\n🎓 Egyptian Universities Chatbot")
    logger.info("""
About this step:
The app is now connecting to the Chroma Vector Database,
which stores scraped data about Egyptian universities from Wikipedia.
This database contains vector embeddings created from university information.
When you ask a question, the system retrieves the most relevant documents
to help the model generate an accurate and contextual answer.
    """)

    try:
        # Load vector database
        db = build_vector_database()
        retriever = db.as_retriever(search_kwargs={"k": 5})  # Increased to 5 for better context

        # Setup LLM
        llm = setup_llm()

        # Prompt template for generative model
        prompt_template = """
Using the information contained in the context,
give a comprehensive answer to the question.
Respond only to the question asked, response should be concise and relevant to the question.
Provide the source URL when relevant.
If the answer cannot be deduced from the context, say "I don't have enough information."

Context:
{context}

Question: {question}
"""

        qa = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": prompt_template} if "zephyr" in READER_MODEL_NAME.lower() else {}
        )

        while True:
            query = input("\n🔍 Ask your question about Egyptian universities (or type 'exit'): ").strip()
            if query.lower() == "exit":
                logger.info("Exiting chatbot.")
                break
            if not query:
                logger.warning("Empty query provided. Please ask a question.")
                continue

            try:
                result = qa({"query": query})
                answer = result["result"]
                sources = result["source_documents"]

                logger.info(f"\n✅ Answer:\n{answer}\n")
                logger.info("📚 Sources:")
                for i, doc in enumerate(sources, 1):
                    logger.info(f"{i}. {doc.metadata['title']} ({doc.metadata['url']})")
                    logger.info(f"   Content: {doc.page_content[:200]}...")  # Truncated for brevity
            except Exception as e:
                logger.error(f"⚠️ Error processing query '{query}': {e}")
                print("❌ An error occurred. Please try again.")

    except Exception as e:
        logger.error(f"⚠️ RAG application failed: {e}")
        print("❌ Failed to initialize the chatbot. Please check the logs for details.")

# MAIN
if __name__ == "__main__":
    try:
        run_rag_app()
    except KeyboardInterrupt:
        logger.info("Chatbot terminated by user.")
    except Exception as e:
        logger.error(f"Script failed: {e}")
        print("❌ Script failed. Please check the logs for details.")