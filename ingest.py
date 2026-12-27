import argparse
import hashlib
from typing import List

from langchain_cohere import CohereEmbeddings
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COHERE_API_KEY,
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    PINECONE_API_KEY,
    PINECONE_CLOUD,
    PINECONE_INDEX,
    PINECONE_REGION,
    SOURCE_URLS,
)


def get_embeddings() -> CohereEmbeddings:
    return CohereEmbeddings(model=EMBEDDING_MODEL, cohere_api_key=COHERE_API_KEY)


def ensure_index():
    pc = Pinecone(api_key=PINECONE_API_KEY)

    if PINECONE_INDEX not in pc.list_indexes().names():
        pc.create_index(
            name=PINECONE_INDEX,
            dimension=EMBEDDING_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION),
        )
        print(f"Created index: {PINECONE_INDEX}")


def load_pages(urls: List[str]) -> List[Document]:
    pages = WebBaseLoader(urls).load()

    for page in pages:
        page.page_content = " ".join(page.page_content.split())

    return [page for page in pages if page.page_content]


def chunk_id(chunk: Document) -> str:
    key = chunk.metadata.get("source", "") + chunk.page_content
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("urls", nargs="*", default=SOURCE_URLS)
    args = ap.parse_args()

    print("=" * 60)
    print("  News RAG — Ingestion")
    print("=" * 60)

    pages = load_pages(args.urls)
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(pages)

    print(f"Pages  : {len(pages)}")
    print(f"Chunks : {len(chunks)}")

    ensure_index()
    store = PineconeVectorStore(index_name=PINECONE_INDEX, embedding=get_embeddings(), pinecone_api_key=PINECONE_API_KEY)
    store.add_documents(chunks, ids=[chunk_id(chunk) for chunk in chunks])

    print(f"Indexed into: {PINECONE_INDEX}")


if __name__ == "__main__":
    main()
