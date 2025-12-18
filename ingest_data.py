"""
Data Ingestion Script
Processes documents from data/ directory and uploads to Qdrant
"""

import os
from dotenv import load_dotenv

from src.data_processor import DocumentProcessor
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore


def main():
    """Main ingestion pipeline."""
    load_dotenv()
    
    print("=" * 60)
    print("Medical Document Ingestion Pipeline")
    print("=" * 60)
    
    # Configuration
    data_dir = "data"
    collection_name = os.getenv('COLLECTION_NAME', 'medical_documents')
    chunk_size = int(os.getenv('CHUNK_SIZE', 512))
    chunk_overlap = int(os.getenv('CHUNK_OVERLAP', 50))
    
    # Step 1: Load and process documents
    print("\n[Step 1/4] Loading documents...")
    processor = DocumentProcessor(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    documents = processor.load_documents(data_dir)
    
    if not documents:
        print("\n⚠️  No documents found in data directory!")
        print(f"Please add medical documents to: {os.path.abspath(data_dir)}")
        return
    
    print(f"[OK] Loaded {len(documents)} document chunks")
    
    # Step 2: Generate embeddings
    print("\n[Step 2/4] Generating embeddings...")
    embedding_model_name = os.getenv('EMBEDDING_MODEL', 'NeuML/pubmedbert-base-embeddings')
    embedding_model = EmbeddingModel(embedding_model_name)
    
    documents = embedding_model.embed_documents(documents, batch_size=32)
    print(f"[OK] Generated embeddings for {len(documents)} chunks")
    
    # Step 3: Initialize vector store
    print("\n[Step 3/4] Connecting to Qdrant...")
    vector_store = VectorStore(
        url=os.getenv('QDRANT_URL'),
        api_key=os.getenv('QDRANT_API_KEY'),
        collection_name=collection_name,
        embedding_dim=embedding_model.embedding_dim
    )
    
    # Create collection (recreate if exists)
    print("\nCreating collection...")
    recreate = input("Recreate collection if exists? (y/n): ").lower() == 'y'
    vector_store.create_collection(recreate=recreate)
    
    # Step 4: Upload to Qdrant
    print("\n[Step 4/4] Uploading to Qdrant...")
    vector_store.upload_documents(documents, batch_size=50)  # Reduced from 100
    
    # Verify
    info = vector_store.get_collection_info()
    print("\n" + "=" * 60)
    print("[OK] Ingestion Complete!")
    print("=" * 60)
    print(f"Collection: {info['name']}")
    print(f"Documents: {info['points_count']}")
    print(f"Status: {info['status']}")
    print("\nYou can now run: python main.py")


if __name__ == "__main__":
    main()
