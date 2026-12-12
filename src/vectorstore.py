from functools import lru_cache
from pinecone import Pinecone, ServerlessSpec
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_ollama import OllamaEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from src.config import get_settings


@lru_cache
def get_embeddings():
    s = get_settings()
    if s.embedding_provider == "ollama":
        return OllamaEmbeddings(
            base_url=s.ollama_base_url,
            model=s.embedding_model,
        )
    if s.embedding_provider == "openai":
        if not s.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not configured")
        return OpenAIEmbeddings(
            api_key=s.openai_api_key,
            model=s.embedding_model,
            dimensions=s.embedding_dimension,
        )
    if s.embedding_provider == "huggingface":
        return HuggingFaceEmbeddings(
            model_name=s.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    raise ValueError(f"Unsupported EMBEDDING_PROVIDER: {s.embedding_provider}")




def get_pinecone_client():
    s = get_settings()
    if not s.pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is not configured")
    return Pinecone(api_key=s.pinecone_api_key)




def ensure_index():
    """Create the Pinecone index if needed and verify embedding dimension compatibility."""
    s = get_settings()
    pc = get_pinecone_client()
    existing = {x.name for x in pc.list_indexes()}

    if s.pinecone_index_name not in existing:
        pc.create_index(
            name=s.pinecone_index_name,
            dimension=s.embedding_dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud=s.pinecone_cloud, region=s.pinecone_region),
        )
    else:
        desc = pc.describe_index(s.pinecone_index_name)
        existing_dimension = getattr(desc, "dimension", None)
        if existing_dimension is None and isinstance(desc, dict):
            existing_dimension = desc.get("dimension")
        if existing_dimension and int(existing_dimension) != s.embedding_dimension:
            raise RuntimeError(
                f"Pinecone index '{s.pinecone_index_name}' has dimension {existing_dimension}, "
                f"but {s.embedding_model} is configured for {s.embedding_dimension}. "
                "Use a new index name or recreate the index with the correct dimension."
            )

    return pc.Index(s.pinecone_index_name)



def get_vector_store():
    s = get_settings()
    if s.vector_store_provider == "chroma":
        s.chroma_directory.mkdir(parents=True, exist_ok=True)
        return Chroma(
            collection_name=s.chroma_collection_name,
            embedding_function=get_embeddings(),
            persist_directory=str(s.chroma_directory),
        )
    if s.vector_store_provider != "pinecone":
        raise ValueError(f"Unsupported VECTOR_STORE_PROVIDER: {s.vector_store_provider}")
    index = ensure_index()
    return PineconeVectorStore(
        index=index,
        embedding=get_embeddings(),
        namespace=s.pinecone_namespace,
    )


def ensure_vector_store():
    s = get_settings()
    if s.vector_store_provider == "chroma":
        return get_vector_store()
    if s.vector_store_provider == "pinecone":
        return ensure_index()
    raise ValueError(f"Unsupported VECTOR_STORE_PROVIDER: {s.vector_store_provider}")



def get_retriever():
    s = get_settings()
    return get_vector_store().as_retriever(search_kwargs={"k": s.top_k})
