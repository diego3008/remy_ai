from .rag_utils import (
    get_embedding_function,
    get_chroma_client,
    get_or_create_collection,
    split_documents,
    add_documents,
    query_collection,
    build_context,
    retrieve_context,
)

utils = {
    "get_embedding_function": get_embedding_function,
    "get_chroma_client": get_chroma_client,
    "get_or_create_collection": get_or_create_collection,
    "split_documents": split_documents,
    "add_documents": add_documents,
    "query_collection": query_collection,
    "build_context": build_context,
    "retrieve_context": retrieve_context,
}
