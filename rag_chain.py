from typing import Any, Dict, List

from langchain_cohere import CohereRerank
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain_pinecone import PineconeVectorStore

from config import (
    COHERE_API_KEY,
    MAX_HISTORY_TURNS,
    OPENAI_API_KEY,
    OPENAI_MODEL,
    PINECONE_API_KEY,
    PINECONE_INDEX,
    RERANK_MODEL,
    RERANK_TOP_N,
    RETRIEVE_K,
)
from ingest import get_embeddings
from prompts import ANSWER_PROMPT


class NewsRAG:
    def __init__(self):
        self.store = PineconeVectorStore(
            index_name=PINECONE_INDEX,
            embedding=get_embeddings(),
            pinecone_api_key=PINECONE_API_KEY,
        )
        self.reranker = CohereRerank(model=RERANK_MODEL, top_n=RERANK_TOP_N, cohere_api_key=COHERE_API_KEY)
        self.llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0, api_key=OPENAI_API_KEY)
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", ANSWER_PROMPT),
            MessagesPlaceholder("history"),
            ("human", "{question}"),
        ])
        self.history: List[Any] = []

    def retrieve(self, question: str) -> List[Document]:
        candidates = self.store.similarity_search(question, k=RETRIEVE_K)
        if not candidates:
            return []
        return list(self.reranker.compress_documents(candidates, question))

    @staticmethod
    def format_context(docs: List[Document]) -> str:
        blocks = []
        for index, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "unknown")
            blocks.append(f"[{index}] ({source})\n{doc.page_content}")
        return "\n\n".join(blocks)

    def ask(self, question: str) -> Dict[str, Any]:
        docs = self.retrieve(question)
        chain = self.prompt | self.llm | StrOutputParser()

        answer = chain.invoke({
            "context":  self.format_context(docs) or "No documents were retrieved.",
            "history":  self.history[-MAX_HISTORY_TURNS * 2:],
            "question": question,
        })

        self.history += [HumanMessage(question), AIMessage(answer)]

        return {
            "question": question,
            "answer":   answer,
            "sources": [
                {
                    "number":          index,
                    "source":          doc.metadata.get("source"),
                    "relevance_score": doc.metadata.get("relevance_score"),
                }
                for index, doc in enumerate(docs, 1)
            ],
        }
