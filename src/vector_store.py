"""
Qdrant vector store integration.
"""

import os
from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    Filter, FieldCondition, MatchValue
)
from tqdm import tqdm


class VectorStore:
    """Qdrant vector database interface."""
    
    def __init__(self, url: str, api_key: str, collection_name: str, embedding_dim: int = 768):
        """
        Initialize Qdrant client.
        
        Args:
            url: Qdrant server URL
            api_key: API key for authentication
            collection_name: Name of the collection
            embedding_dim: Dimension of embeddings (PubMedBERT = 768)
        """
        # Disable SSL verification for development/debug environment
        self.client = QdrantClient(url=url, api_key=api_key, https=True, verify=False)
        self.collection_name = collection_name
        self.embedding_dim = embedding_dim
        
        print(f"Connected to Qdrant at {url}")
        print(f"Collections: {self.client.get_collections()}")
    
    def create_collection(self, recreate: bool = False):
        """
        Create collection if it doesn't exist.
        
        Args:
            recreate: If True, delete existing collection and recreate
        """
        collections = self.client.get_collections().collections
        collection_exists = any(col.name == self.collection_name for col in collections)
        
        if collection_exists:
            if recreate:
                print(f"Deleting existing collection: {self.collection_name}")
                self.client.delete_collection(self.collection_name)
            else:
                print(f"Collection '{self.collection_name}' already exists")
                return
        
        print(f"Creating collection: {self.collection_name}")
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=self.embedding_dim,
                distance=Distance.COSINE
            )
        )
        print("Collection created successfully")
    
    def upload_documents(self, documents: List[Dict[str, Any]], batch_size: int = 100):
        """
        Upload documents with embeddings to Qdrant.
        
        Args:
            documents: List of documents with 'embedding', 'text', and 'metadata'
            batch_size: Batch size for uploading
        """
        print(f"Uploading {len(documents)} documents to Qdrant...")
        
        points = []
        for idx, doc in enumerate(documents):
            point = PointStruct(
                id=idx,
                vector=doc['embedding'],
                payload={
                    'text': doc['text'],
                    'metadata': doc['metadata']
                }
            )
            points.append(point)
        
        # Upload in batches
        for i in tqdm(range(0, len(points), batch_size), desc="Uploading batches"):
            batch = points[i:i + batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch
            )
        
        print(f"Successfully uploaded {len(documents)} documents")
    
    def search(self, query_embedding: List[float], top_k: int = 10, 
               filter_conditions: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """
        Search for similar documents.
        
        Args:
            query_embedding: Query vector
            top_k: Number of results to return
            filter_conditions: Optional metadata filters
            
        Returns:
            List of search results with text, metadata, and score
        """
        search_result = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            limit=top_k,
            query_filter=filter_conditions
        ).points
        
        results = []
        for hit in search_result:
            results.append({
                'text': hit.payload['text'],
                'metadata': hit.payload['metadata'],
                'score': hit.score
            })
        
        return results
    
    def get_collection_info(self) -> Dict[str, Any]:
        """Get information about the collection."""
        info = self.client.get_collection(self.collection_name)
        return {
            'name': self.collection_name,
            'vectors_count': getattr(info, 'vectors_count', info.points_count),
            'points_count': info.points_count,
            'status': info.status
        }



if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    
    # Test connection
    import httpx
    vector_store = VectorStore(
        url=os.getenv('QDRANT_URL'),
        api_key=os.getenv('QDRANT_API_KEY'),
        collection_name=os.getenv('COLLECTION_NAME', 'medical_documents')
    )
    # Patch client to disable verification if needed for debug
    vector_store.client._client.verify = False
    
    print("\nQdrant connection test successful!")
