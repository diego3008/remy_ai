import chromadb
from chromadb import Collection
from chromadb.utils import embedding_functions
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHROMA_PERSIST_DIR = "./.chroma"
DEFAULT_COLLECTION_NAME = "menu"
EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def get_embedding_function() -> embedding_functions.EmbeddingFunction:
    """Return the SentenceTransformer embedding function shared by the collection."""
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL_NAME
    )


def get_chroma_client(persist_directory: str = CHROMA_PERSIST_DIR) -> chromadb.ClientAPI:
    """Return a persistent ChromaDB client."""
    return chromadb.PersistentClient(path=persist_directory)


def get_or_create_collection(
    client: chromadb.ClientAPI,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Collection:
    """Return the named collection, attaching the shared embedding function."""
    return client.get_or_create_collection(
        name=collection_name,
        embedding_function=get_embedding_function(),
    )


def split_documents(
    documents: list[str],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split raw documents into overlapping chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks: list[str] = []
    for document in documents:
        chunks.extend(splitter.split_text(document))
    return chunks


def add_documents(
    collection: Collection,
    documents: list[str],
    ids: list[str],
    metadatas: list[dict] | None = None,
) -> None:
    """Chunk documents and embed+store them in the collection."""
    chunk_documents: list[str] = []
    chunk_ids: list[str] = []
    chunk_metadatas: list[dict] = []

    for i, document in enumerate(documents):
        chunks = split_documents([document])
        chunk_documents.extend(chunks)
        chunk_ids.extend(f"{ids[i]}_chunk_{j}" for j in range(len(chunks)))
        if metadatas:
            chunk_metadatas.extend(metadatas[i] for _ in chunks)

    collection.add(
        documents=chunk_documents,
        ids=chunk_ids,
        metadatas=chunk_metadatas or None,
    )


def query_collection(
    collection: Collection,
    query_text: str,
    n_results: int = 4,
) -> list[str]:
    """Return the top matching document chunks for a query."""
    results = collection.query(query_texts=[query_text], n_results=n_results)
    return results.get("documents", [[]])[0]


def build_context(documents: list[str]) -> str:
    """Join retrieved document chunks into a single context block for prompting."""
    return "\n\n".join(documents) if documents else "No relevant context found."


def retrieve_context(
    query_text: str,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    n_results: int = 4,
) -> str:
    """End-to-end retrieval: fetch the collection, query it, and build context."""
    client = get_chroma_client()
    collection = get_or_create_collection(client, collection_name)
    documents = query_collection(collection, query_text, n_results)
    return build_context(documents)
