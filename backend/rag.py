import os
import time
from functools import lru_cache

import chromadb
from dotenv import load_dotenv
from llama_index.core import Settings, SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.embeddings import BaseEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
import requests

load_dotenv()

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLED_POLICIES = os.path.join(HERE, "policies")


def _path(env_name: str, default: str) -> str:
    """A path from the environment, relative to this folder (not to wherever the server starts)."""
    return os.path.join(HERE, os.getenv(env_name) or default)


POLICIES_PATH = _path("POLICIES_PATH", "policies")
if not os.path.isdir(POLICIES_PATH) or not os.listdir(POLICIES_PATH):
    print(f"POLICIES_PATH {POLICIES_PATH!r} has no policy files; using the bundled policies/ folder instead.")
    POLICIES_PATH = BUNDLED_POLICIES
CHROMA_PATH = _path("CHROMA_PATH", "data/chroma_store")


GEMINI_EMBED_MODEL = "gemini-embedding-001"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/" + GEMINI_EMBED_MODEL
EMBED_DIMENSIONS = 768


class _APIEmbedding(BaseEmbedding):
    """Shared by the API providers: one retry loop, and a log of how much text each call sends."""

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        chars = sum(len(t) for t in texts)
        print(f"{type(self).__name__}: {len(texts)} text(s), {chars} chars (~{chars // 4} tokens), {task_type}")
        for attempt in range(5):                      # free tiers: back off on 429 / 503
            response = self._post(texts, task_type)
            if response.status_code not in (429, 503):
                break
            wait = min(2 ** attempt * 2, 30)
            print(f"{type(self).__name__}: HTTP {response.status_code}, retrying in {wait}s: {response.text[:1500]}")
            time.sleep(wait)
        response.raise_for_status()
        return self._vectors(response.json())

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._embed([query], "query")[0]

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embed([text], "document")[0]

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "document")

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)


JINA_EMBED_MODEL = "jina-embeddings-v3"


class JinaEmbedding(_APIEmbedding):
    """Embeddings from Jina AI's API (free key: 10M tokens, no card). No model in server memory."""

    def _post(self, texts: list[str], task_type: str):
        return requests.post(
            "https://api.jina.ai/v1/embeddings",
            headers={"Authorization": f"Bearer {os.environ['JINA_API_KEY'].strip()}"},
            json={"model": JINA_EMBED_MODEL,
                  "task": "retrieval.query" if task_type == "query" else "retrieval.passage",
                  "dimensions": EMBED_DIMENSIONS,
                  "input": texts},
            timeout=30,
        )

    def _vectors(self, body: dict) -> list[list[float]]:
        return [item["embedding"] for item in sorted(body["data"], key=lambda d: d["index"])]


class GeminiEmbedding(_APIEmbedding):
    """
    Embeddings from Gemini's free API, so no embedding model sits in the server's memory.
    A local model (PyTorch, and later ONNX) pushed the app past Render's 512 MB free limit.
    Documents and questions use different task types, which Gemini tunes for retrieval.
    """

    def _post(self, texts: list[str], task_type: str):
        return requests.post(
            f"{GEMINI_URL}:batchEmbedContents",
            headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"].strip()},
            json={"requests": [
                {"model": f"models/{GEMINI_EMBED_MODEL}",
                 "content": {"parts": [{"text": text}]},
                 "taskType": "RETRIEVAL_QUERY" if task_type == "query" else "RETRIEVAL_DOCUMENT",
                 "outputDimensionality": EMBED_DIMENSIONS}
                for text in texts
            ]},
            timeout=30,
        )

    def _vectors(self, body: dict) -> list[list[float]]:
        return [item["values"] for item in body["embeddings"]]


def _provider() -> str:
    if os.getenv("JINA_API_KEY"):
        return "jina"
    if os.getenv("GEMINI_API_KEY"):
        return "gemini"
    return "local"


COLLECTION = f"hr_policies_{_provider()}"   # each model's vectors live in their own collection


@lru_cache(maxsize=1)
def _get_embed_model():
    """
    Gemini's API when GEMINI_API_KEY is set (production: almost no memory).
    Otherwise a local model for offline development: FastEmbed, all-MiniLM-L6-v2 on ONNX.
    Created once per process and reused by every query.
    """
    if _provider() == "jina":
        print(f"Embeddings: Jina API (key ending ...{os.environ['JINA_API_KEY'].strip()[-4:]})")
        return JinaEmbedding(model_name=JINA_EMBED_MODEL, embed_batch_size=50)
    if _provider() == "gemini":
        print(f"Embeddings: Gemini API (key ending ...{os.environ['GEMINI_API_KEY'].strip()[-4:]})")
        return GeminiEmbedding(model_name=GEMINI_EMBED_MODEL, embed_batch_size=50)
    print("Embeddings: local FastEmbed model. No JINA_API_KEY or GEMINI_API_KEY; on a 512 MB host this runs out of memory.")
    from llama_index.embeddings.fastembed import FastEmbedEmbedding   # imported only when used
    return FastEmbedEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2", threads=1)


def build_index():
    """
    Loads policy files, generates embeddings, and stores them in ChromaDB.
    Run this whenever the policy files change.
    """
    print("Loading policy documents...")
    documents = SimpleDirectoryReader(POLICIES_PATH).load_data()
    print(f"Loaded {len(documents)} document(s)")

    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    chroma_collection = chroma_client.get_or_create_collection(COLLECTION)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    Settings.embed_model = _get_embed_model()

    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
    )
    print("Index built and saved to:", CHROMA_PATH)
    return index


def load_index():
    """
    Loads the existing ChromaDB index from disk.
    Use this at app startup or on demand.
    """
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    chroma_collection = chroma_client.get_or_create_collection(COLLECTION)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    Settings.embed_model = _get_embed_model()

    return VectorStoreIndex.from_vector_store(
        vector_store,
        storage_context=storage_context,
    )


@lru_cache(maxsize=1)
def get_index():
    """The policy index, loaded (or built on first deploy) once per process."""
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    count = chroma_client.get_or_create_collection(COLLECTION).count()
    if count == 0:
        print(f"No policy index in {CHROMA_PATH} ({COLLECTION}), building it...")
        return build_index()
    print(f"Policy index loaded from disk: {count} chunks in {COLLECTION}")
    return load_index()


def retrieve_policy_context(query: str, top_k: int = 3) -> list[str]:
    """
    Retrieves the most relevant policy chunks for a user question.
    """
    retriever = get_index().as_retriever(similarity_top_k=top_k)
    nodes = retriever.retrieve(query)

    chunks = []
    for item in nodes:
        text_value = None

        if hasattr(item, "node"):
            node = item.node
            if hasattr(node, "get_content"):
                text_value = node.get_content()
            elif hasattr(node, "get_text"):
                text_value = node.get_text()
            else:
                text_value = getattr(node, "text", None)
        elif hasattr(item, "get_content"):
            text_value = item.get_content()
        elif hasattr(item, "get_text"):
            text_value = item.get_text()
        else:
            text_value = getattr(item, "text", None)

        if text_value:
            chunks.append(text_value.strip())

    return chunks


if __name__ == "__main__":
    build_index()

    print("\nTesting retrieval...")
    test_questions = [
        "How many days of annual leave do employees get?",
        "What is the maternity leave policy?",
        "How do I submit an expense claim?",
    ]

    for question in test_questions:
        print(f"\nQ: {question}")
        for index, chunk in enumerate(retrieve_policy_context(question), start=1):
            print(f"Excerpt {index}: {chunk[:250]}...")
