"""
Re-ranking module using cross-encoder for improved retrieval precision.
"""

from typing import List, Dict, Any
from sentence_transformers import CrossEncoder
import numpy as np


class Reranker:
    """Re-rank retrieved documents using cross-encoder."""
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """
        Initialize re-ranker.
        
        Args:
            model_name: HuggingFace cross-encoder model identifier
        """
        print(f"Loading re-ranker model: {model_name}")
        self.model = CrossEncoder(model_name)
        print("Re-ranker loaded successfully")
    
    def rerank(self, query: str, documents: List[Dict[str, Any]], 
               top_k: int = None) -> List[Dict[str, Any]]:
        """
        Re-rank documents based on relevance to query.
        
        Args:
            query: Search query
            documents: List of retrieved documents
            top_k: Number of top documents to return (None = all)
            
        Returns:
            Re-ranked documents with updated scores
        """
        if not documents:
            return []
        
        # Prepare pairs for cross-encoder
        pairs = [[query, doc['text']] for doc in documents]
        
        # Get relevance scores
        scores = self.model.predict(pairs)
        
        # Add rerank scores to documents
        reranked_docs = []
        for doc, score in zip(documents, scores):
            reranked_doc = doc.copy()
            reranked_doc['original_score'] = doc.get('score', 0.0)
            reranked_doc['rerank_score'] = float(score)
            reranked_doc['score'] = float(score)  # Use rerank score as primary
            reranked_docs.append(reranked_doc)
        
        # Sort by rerank score
        reranked_docs.sort(key=lambda x: x['rerank_score'], reverse=True)
        
        # Return top-k if specified
        if top_k is not None:
            return reranked_docs[:top_k]
        
        return reranked_docs


class ContextualCompressor:
    """Remove irrelevant sentences from retrieved documents."""
    
    def __init__(self, reranker: Reranker):
        """
        Initialize contextual compressor.
        
        Args:
            reranker: Reranker instance for sentence scoring
        """
        self.reranker = reranker
    
    def compress(self, query: str, documents: List[Dict[str, Any]], 
                 relevance_threshold: float = 0.3) -> List[Dict[str, Any]]:
        """
        Compress documents by removing irrelevant sentences.
        
        Args:
            query: Search query
            documents: List of documents to compress
            relevance_threshold: Minimum relevance score to keep sentence
            
        Returns:
            Compressed documents
        """
        compressed_docs = []
        
        for doc in documents:
            # Split into sentences (simple split on periods)
            sentences = [s.strip() + '.' for s in doc['text'].split('.') if s.strip()]
            
            if not sentences:
                continue
            
            # Score each sentence
            sentence_pairs = [[query, sent] for sent in sentences]
            scores = self.reranker.model.predict(sentence_pairs)
            
            # Keep relevant sentences
            relevant_sentences = [
                sent for sent, score in zip(sentences, scores)
                if score >= relevance_threshold
            ]
            
            # If no sentences pass threshold, keep top 3
            if not relevant_sentences and sentences:
                top_indices = np.argsort(scores)[-3:]
                relevant_sentences = [sentences[i] for i in top_indices]
            
            # Create compressed document
            if relevant_sentences:
                compressed_doc = doc.copy()
                compressed_doc['text'] = ' '.join(relevant_sentences)
                compressed_doc['original_text'] = doc['text']
                compressed_doc['compression_ratio'] = len(relevant_sentences) / len(sentences)
                compressed_docs.append(compressed_doc)
        
        return compressed_docs


if __name__ == "__main__":
    # Test re-ranker
    reranker = Reranker()
    
    test_query = "What is diabetes?"
    test_docs = [
        {'text': 'Diabetes is a metabolic disorder characterized by high blood sugar.', 'score': 0.5},
        {'text': 'The weather is nice today.', 'score': 0.4},
        {'text': 'Type 2 diabetes is the most common form of diabetes.', 'score': 0.6}
    ]
    
    reranked = reranker.rerank(test_query, test_docs)
    print("\nRe-ranked results:")
    for i, doc in enumerate(reranked, 1):
        print(f"{i}. Score: {doc['rerank_score']:.3f} - {doc['text'][:50]}...")
