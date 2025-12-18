"""
Embedding generation using PubMedBERT.
"""

import os
from typing import List, Union
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


class EmbeddingModel:
    """Generate embeddings using PubMedBERT."""
    
    def __init__(self, model_name: str = "NeuML/pubmedbert-base-embeddings"):
        """
        Initialize embedding model.
        
        Args:
            model_name: HuggingFace model identifier
        """
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        print(f"Model loaded. Embedding dimension: {self.embedding_dim}")
    
    def embed(self, texts: Union[str, List[str]], batch_size: int = 32, show_progress: bool = True) -> np.ndarray:
        """
        Generate embeddings for texts.
        
        Args:
            texts: Single text or list of texts
            batch_size: Batch size for processing
            show_progress: Show progress bar
            
        Returns:
            Numpy array of embeddings
        """
        if isinstance(texts, str):
            texts = [texts]
        
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True
        )
        
        return embeddings
    
    def embed_documents(self, documents: List[dict], batch_size: int = 32) -> List[dict]:
        """
        Embed a list of document dictionaries.
        
        Args:
            documents: List of document dicts with 'text' key
            batch_size: Batch size for processing
            
        Returns:
            Documents with added 'embedding' key
        """
        texts = [doc['text'] for doc in documents]
        
        print(f"Generating embeddings for {len(texts)} documents...")
        embeddings = self.embed(texts, batch_size=batch_size, show_progress=True)
        
        # Add embeddings to documents
        for doc, embedding in zip(documents, embeddings):
            doc['embedding'] = embedding.tolist()
        
        return documents


if __name__ == "__main__":
    # Test the embedding model
    model = EmbeddingModel()
    
    test_texts = [
        "Diabetes mellitus is a metabolic disorder.",
        "Hypertension is high blood pressure."
    ]
    
    embeddings = model.embed(test_texts)
    print(f"\nGenerated embeddings shape: {embeddings.shape}")
    print(f"Sample embedding (first 10 values): {embeddings[0][:10]}")
