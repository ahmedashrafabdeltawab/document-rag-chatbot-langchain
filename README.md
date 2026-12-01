# 📚 Document RAG Chatbot (LangChain + ChromaDB)

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-RetrievalQA-1C3C3C)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector%20store-FF6B6B)
![Hugging Face](https://img.shields.io/badge/🤗-embeddings%20%26%20Zephyr--7B-FFD21E)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

**Retrieval-Augmented Generation** apps for chatting with your own documents. They cover three deployment styles: a hosted LLM through OpenRouter or OpenAI, a section-aware CV assistant, and a **fully local** quantized open-source LLM.

## Apps

| App | Retrieval | Generation | Highlights |
|---|---|---|---|
| [`apps/document_qa_rag.py`](apps/document_qa_rag.py) | PDF → 500-char chunks → `all-MiniLM-L6-v2` → Chroma | OpenRouter **or** OpenAI (selectable) | Chat history, streaming responses, source chunks |
| [`apps/cv_rag_assistant.py`](apps/cv_rag_assistant.py) | **Section-aware chunking** (Education, Projects, Skills, …) → `intfloat/e5-large-v2` → Chroma | Any OpenRouter model (configurable, temperature slider) | Chunks follow the document's own structure instead of fixed sizes, which retrieves better on CVs |
| [`apps/local_llm_rag_zephyr.py`](apps/local_llm_rag_zephyr.py) | Scraped JSON → HF embeddings → Chroma | **Zephyr-7B-β**, 4-bit (bitsandbytes) via `HuggingFacePipeline` | No API cost; falls back to an extractive DistilBERT-SQuAD reader if the GPU/LLM is unavailable |
| [`notebooks/rag_langchain_walkthrough.ipynb`](notebooks/rag_langchain_walkthrough.ipynb) | Step-by-step | `gpt-oss-20b` (OpenRouter) | PDF → sections → embeddings → retriever (k=5) → prompt → `RetrievalQA` |

## Architecture

```
PDF / JSON ─► text extraction ─► chunking (fixed-size or section-aware) ─► embeddings ─► ChromaDB
                                                                                         │ top-k
question ─────────────────────────────────────────────────────────────► retriever ──────┘
                                       prompt(context + question) ─► LLM ─► grounded answer + sources
```

## Setup

```bash
git clone https://github.com/ahmedashrafabdeltawab/document-rag-chatbot-langchain.git
cd document-rag-chatbot-langchain
pip install -r requirements.txt
cp .env.example .env            # keys can also be entered in the Streamlit sidebar
streamlit run apps/document_qa_rag.py
```

The local Zephyr app needs a CUDA GPU for reasonable speed (the model is loaded in 4-bit with bitsandbytes).

## Design decisions

- **Embeddings run locally** (sentence-transformers / e5), so only generation calls an API.
- **Section-aware chunking** keeps semantically complete units together for structured documents.
- **Provider-agnostic generation:** OpenRouter's OpenAI-compatible endpoint makes switching models a one-line change.
- **Graceful degradation:** the local app falls back to extractive QA instead of failing.

## Future improvements

Hybrid BM25 + vector retrieval · re-ranking · citation highlighting · RAGAS evaluation (faithfulness, answer relevance)

## Author

**Ahmed Ashraf AbdelTawab**, AI Engineer · [LinkedIn](https://www.linkedin.com/in/ahmed-ashraf-aa00b5304) · [Kaggle](https://www.kaggle.com/ahmedashraf299)

MIT License.
