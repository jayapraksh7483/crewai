import chromadb

from chromadb.utils.embedding_functions import (
    SentenceTransformerEmbeddingFunction
)

from crewai.rag.config.utils import (
    set_rag_config,
    get_rag_client
)

from crewai.rag.chromadb.config import ChromaDBConfig

# --------------------------------
# LOCAL EMBEDDING MODEL
# --------------------------------

embedding_fn = SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

# --------------------------------
# CHROMADB CONFIG
# --------------------------------

config = ChromaDBConfig(
    embedding_function=embedding_fn
)

set_rag_config(config)

# --------------------------------
# GET CREWAI RAG CLIENT
# --------------------------------

client = get_rag_client()

# --------------------------------
# RESET COLLECTION
# --------------------------------

try:
    client.delete_collection(collection_name="docs")
except Exception:
    pass

# --------------------------------
# CREATE COLLECTION
# --------------------------------

client.create_collection(collection_name="docs")

# --------------------------------
# ADD DOCUMENTS
# --------------------------------

client.add_documents(
    collection_name="docs",
    documents=[
        {
            "id": "1",
            "content": "CrewAI enables collaborative AI agents"
        },
        {
            "id": "2",
            "content": "RAG improves LLM answers using retrieval"
        },
        {
            "id": "3",
            "content": "LangGraph helps build agent workflows"
        }
    ]
)

# --------------------------------
# ACCESS NATIVE CHROMA CLIENT
# --------------------------------

native_client = client.client

# --------------------------------
# GET COLLECTION
# --------------------------------

collection = native_client.get_collection("docs")

# --------------------------------
# VIEW STORED DATA
# --------------------------------

data = collection.get(
    include=["documents", "embeddings", "metadatas"]
)

print("\n================ COLLECTION DATA ================\n")

print(data)

# --------------------------------
# VECTOR SEARCH
# --------------------------------

results = client.search(
    collection_name="docs",
    query="multi agent systems",
    limit=3
)

print("\n================ SEARCH RESULTS ================\n")

print(results)