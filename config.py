import os

from dotenv import load_dotenv


load_dotenv(override=True)


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
COHERE_API_KEY = os.getenv("COHERE_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
PINECONE_INDEX = os.getenv("PINECONE_INDEX", "news-rag")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")

EMBEDDING_MODEL = "embed-multilingual-v3.0"
EMBEDDING_DIM = 1024
RERANK_MODEL = "rerank-multilingual-v3.0"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
RETRIEVE_K = 12
RERANK_TOP_N = 4
MAX_HISTORY_TURNS = 4

SOURCE_URLS = [
    "https://www.arabnews.com/category/tags/riyadh",
    "https://www.akhbaar24.com/",
    "https://www.timeanddate.com/weather/saudi-arabia/riyadh/ext",
]
