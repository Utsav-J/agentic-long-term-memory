import os
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from pyprojroot import here
from config import Config

load_dotenv()

def prepare_vector_db():
    '''
    Prepares a vector database using ChromaDB and Gemini embeddings.

    This function sets up a vector database by:
    - Loading configuration from the `Config` class.
    - Creating a gemini embedding function using the provided API key and model.
    - Creating the vector database directory if it doesn't exist.
    - Initializing a persistent ChromaDB client at the specified directory.
    - Creating or retrieving a collection in the vector database with cosine similarity.

    Steps:
        1. Load OpenAI API key and model name from environment and configuration.
        2. Create vector database directory if it doesn't already exist.
        3. Initialize a ChromaDB client with a persistent storage path.
        4. Create or get an existing collection with specified name and embedding function.
        5. Log the creation and the number of items in the collection.
    '''
    CONFIG = Config()
    gemini_embedding_function = embedding_functions.GoogleGenerativeAiEmbeddingFunction(
        api_key=os.getenv("GOOGLE_API_KEY"),
        model_name=CONFIG.embedding_model
    )

    if not os.path.exists(here(CONFIG.vectordb_dir)):
        os.makedirs(here(CONFIG.vectordb_dir))
        print(f"Directory {here(CONFIG.vectordb_dir)} has been created")
    db_client = chromadb.PersistentClient(path=str(CONFIG.vectordb_dir))
    db_collection = db_client.get_or_create_collection(
        name=CONFIG.collection_name,
        embedding_function=gemini_embedding_function, #type:ignore
        metadata={"hnsw:space": "cosine"}
    )

    print("DB collection created:", db_collection)
    print("DB collection count:", db_collection.count())

if __name__ == "__main__":
    prepare_vector_db()