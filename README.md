<p align="center"><img src="assets/banner.png" width="100%"></p>

# RAG with LangChain — Arabic & English News Q&A

A retrieval-augmented question-answering pipeline over live news pages: multilingual embeddings, a Pinecone vector index, Cohere reranking, and an LLM that answers in the question's language with numbered source citations.

<p align="center">
  <img width="600" height="200" src=https://github.com/user-attachments/assets/8f28fa9b-fa55-421a-9f40-942454f6b8ab>
</p>

---

## Overview

The pipeline answers questions such as *"ماهو الطقس في الرياض؟"* or *"What was discussed about cybersecurity at the Riyadh forum?"* from pages it has indexed, and shows which pages each answer came from.

It runs in two steps:

1. **Ingestion** — load web pages → clean whitespace → split into overlapping chunks → embed with Cohere `embed-multilingual-v3.0` → store in Pinecone. Chunk IDs are content hashes, so re-running ingestion does not create duplicates.
2. **Question answering** — retrieve the top 12 chunks → rerank with Cohere `rerank-multilingual-v3.0` → keep the top 4 → answer with the LLM, citing `[1]`, `[2]`, …, or say the answer is not in the sources.

---

## Project Structure

```
RAG_With_Langchain/
│
├── app.py
├── rag_chain.py
├── ingest.py
├── prompts.py
├── config.py
├── requirements.txt
├── .env.example
└── README.md
```

| File | Purpose |
|------|---------|
| `ingest.py` | Load, chunk, embed and index pages |
| `rag_chain.py` | `NewsRAG`: retrieve → rerank → answer, with short chat history |
| `prompts.py` | Answering rules: context only, same language, cite sources |
| `app.py` | CLI: one question, the example questions, or interactive chat |
| `config.py` | Models, chunking, retrieval sizes, source URLs |

---

## Pipeline

```mermaid
flowchart LR
    subgraph Ingestion
        U[news URLs] --> L[WebBaseLoader] --> S[800-char chunks<br/>100 overlap]
        S --> E[Cohere embed<br/>multilingual-v3] --> P[(Pinecone)]
    end
    subgraph Question
        Q[question AR / EN] --> R[top-12 similarity search]
        P --> R
        R --> K[Cohere rerank → top 4]
        K --> G[gpt-4o-mini<br/>answer + citations]
    end
    style K fill:#6a3fb5,color:#fff
```

**Why rerank:** vector search finds chunks that are *similar* to the question; a cross-encoder reranker reads the question and each chunk together and scores how well the chunk *answers* it. Retrieving wide (12) and reranking narrow (4) keeps the context short and relevant.

---

## Environment Variables

Create a `.env` file (see `.env.example`):

```env
OPENAI_API_KEY=your_openai_api_key
COHERE_API_KEY=your_cohere_api_key
PINECONE_API_KEY=your_pinecone_api_key

OPENAI_MODEL=gpt-4o-mini
PINECONE_INDEX=news-rag
```

API keys are read from the environment only; none are stored in the code.

---

## Installation & Running

```bash
conda create -n news-rag python=3.11 -y
conda activate news-rag

pip install -r requirements.txt

python ingest.py

python app.py
```

---

## CLI Runner

```bash
python ingest.py

python ingest.py https://example.com/article-1 https://example.com/article-2

python app.py "ماهو الطقس في الرياض؟"

python app.py --chat
```

---

## Example Output

From the original version of this project:

```
Q: ماهو الطقس في الرياض؟
A: من المتوقع أن يكون الطقس حارًا جدًا هذا الأسبوع مع درجات حرارة تتراوح بين 43 و46 درجة مئوية.

Q: What is the summary of the discussion of cybersecurity issues?
A: The Riyadh forum addressed key cybersecurity challenges including AI risks, national infrastructure protection, and GCC-wide collaboration.
```

News pages change daily, so answers depend on when ingestion was run.

<p align="center">
  <img width="1000" height="110" src=https://github.com/user-attachments/assets/381994ef-3dc3-4cb9-be79-2f3e503d8b12>
</p>

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Orchestration | LangChain (LCEL) |
| Embeddings | Cohere `embed-multilingual-v3.0` |
| Vector store | Pinecone (serverless) |
| Reranking | Cohere `rerank-multilingual-v3.0` |
| LLM | OpenAI `gpt-4o-mini` |
| Loading | `WebBaseLoader` + BeautifulSoup |

---

## Notes

- Some news sites block automated loading or change their layout; check the chunk count printed by `ingest.py`.
- The answer prompt forbids answering outside the retrieved context, so an empty or stale index produces "not found" answers rather than invented ones.
