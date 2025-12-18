"""
Hybrid retrieval system combining dense and sparse retrieval.
Uses Reciprocal Rank Fusion (RRF) to merge results.
Enhanced with re-ranking, MMR, and contextual compression.
"""

from typing import List, Dict, Any, Optional
import numpy as np
from rank_bm25 import BM25Okapi
from src.query_classifier import QueryClassifier, RelevanceFilter


class HybridRetriever:
    """Hybrid retriever combining dense (vector) and sparse (BM25) retrieval."""
    
    def __init__(self, vector_store, embedding_model, documents: List[Dict[str, Any]],
                 reranker=None, use_reranking: bool = True,
                 use_compression: bool = True, compression_threshold: float = 0.3):
        """
        Initialize hybrid retriever.
        
        Args:
            vector_store: VectorStore instance for dense retrieval
            embedding_model: EmbeddingModel instance for query embedding
            documents: List of all documents for BM25 indexing
            reranker: Optional Reranker instance
            use_reranking: Whether to use re-ranking
            use_compression: Whether to use contextual compression
            compression_threshold: Threshold for compression
        """
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.documents = documents
        self.reranker = reranker
        self.use_reranking = use_reranking
        self.use_compression = use_compression
        self.compression_threshold = compression_threshold
        
        # Initialize query classifier and relevance filter
        self.query_classifier = QueryClassifier()
        self.relevance_filter = RelevanceFilter()
        
        # Build BM25 index
        print("Building BM25 index for sparse retrieval...")
        tokenized_docs = [doc['text'].lower().split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized_docs)
        print(f"BM25 index built with {len(documents)} documents")
    
    def retrieve(self, query: str, top_k: int = 10, 
                 dense_weight: float = 0.5, sparse_weight: float = 0.5,
                 mmr_lambda: float = 0.7) -> List[Dict[str, Any]]:
        """
        Retrieve documents using hybrid approach with advanced techniques.
        
        Args:
            query: Search query
            top_k: Number of results to return
            dense_weight: Weight for dense retrieval (0-1)
            sparse_weight: Weight for sparse retrieval (0-1)
            mmr_lambda: MMR diversity parameter (1.0 = pure relevance, 0.0 = pure diversity)
            
        Returns:
            List of retrieved documents with scores
        """
        # Step 1: Dense retrieval (vector search)
        query_embedding = self.embedding_model.embed(query)[0].tolist()
        dense_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k * 3  # Get more results for fusion and re-ranking
        )
        
        # Step 2: Sparse retrieval (BM25)
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        
        # Get top-k BM25 results
        top_bm25_indices = np.argsort(bm25_scores)[::-1][:top_k * 3]
        sparse_results = [
            {
                'text': self.documents[idx]['text'],
                'metadata': self.documents[idx]['metadata'],
                'score': float(bm25_scores[idx])
            }
            for idx in top_bm25_indices
        ]
        
        # Step 3: Reciprocal Rank Fusion (RRF)
        fused_results = self._reciprocal_rank_fusion(
            dense_results, sparse_results, 
            dense_weight, sparse_weight, 
            k=60  # RRF constant
        )
        
        # Step 3.5: Relevance filtering - DISABLED FOR SIMPLICITY
        # print(f"Filtering for relevance...")
        # fused_results = self.relevance_filter.filter_chunks(
        #     query=query,
        #     chunks=fused_results[:top_k * 3]
        # )
        
        # Step 4: Re-ranking (if enabled)
        if self.use_reranking and self.reranker is not None:
            print(f"Re-ranking {len(fused_results[:top_k * 2])} documents...")
            fused_results = self.reranker.rerank(
                query=query,
                documents=fused_results[:top_k * 2],
                top_k=top_k * 2
            )
        
        # Step 5: MMR for diversity
        diverse_results = self._maximal_marginal_relevance(
            query_embedding=query_embedding,
            documents=fused_results[:top_k * 2],
            top_k=top_k,
            lambda_param=mmr_lambda
        )
        
        # Step 6: Contextual compression (if enabled)
        if self.use_compression and self.reranker is not None:
            print(f"Compressing {len(diverse_results)} documents...")
            from src.reranker import ContextualCompressor
            compressor = ContextualCompressor(self.reranker)
            diverse_results = compressor.compress(
                query=query,
                documents=diverse_results,
                relevance_threshold=self.compression_threshold
            )
        
        return diverse_results[:top_k]
    
    def _reciprocal_rank_fusion(self, dense_results: List[Dict], sparse_results: List[Dict],
                                dense_weight: float, sparse_weight: float, k: int = 60) -> List[Dict]:
        """
        Merge results using Reciprocal Rank Fusion.
        
        Args:
            dense_results: Results from dense retrieval
            sparse_results: Results from sparse retrieval
            dense_weight: Weight for dense scores
            sparse_weight: Weight for sparse scores
            k: RRF constant (default 60)
            
        Returns:
            Fused and ranked results
        """
        # Create document score map
        doc_scores = {}
        
        # Add dense retrieval scores
        for rank, result in enumerate(dense_results):
            doc_key = result['text'][:100]  # Use text prefix as key
            rrf_score = dense_weight / (k + rank + 1)
            
            if doc_key not in doc_scores:
                doc_scores[doc_key] = {
                    'text': result['text'],
                    'metadata': result['metadata'],
                    'score': 0.0,
                    'dense_score': result['score'],
                    'sparse_score': 0.0
                }
            doc_scores[doc_key]['score'] += rrf_score
        
        # Add sparse retrieval scores
        for rank, result in enumerate(sparse_results):
            doc_key = result['text'][:100]
            rrf_score = sparse_weight / (k + rank + 1)
            
            if doc_key not in doc_scores:
                doc_scores[doc_key] = {
                    'text': result['text'],
                    'metadata': result['metadata'],
                    'score': 0.0,
                    'dense_score': 0.0,
                    'sparse_score': result['score']
                }
            else:
                doc_scores[doc_key]['sparse_score'] = result['score']
            
            doc_scores[doc_key]['score'] += rrf_score
        
        # Sort by fused score
        fused_results = sorted(
            doc_scores.values(),
            key=lambda x: x['score'],
            reverse=True
        )
        
        return fused_results
    
    def _maximal_marginal_relevance(self, query_embedding: List[float], 
                                    documents: List[Dict], top_k: int,
                                    lambda_param: float = 0.7) -> List[Dict]:
        """
        Apply Maximal Marginal Relevance for diversity.
        
        Args:
            query_embedding: Query embedding vector
            documents: Candidate documents
            top_k: Number of documents to select
            lambda_param: Trade-off between relevance and diversity (0-1)
                         1.0 = pure relevance, 0.0 = pure diversity
            
        Returns:
            Diverse set of documents
        """
        if not documents or top_k <= 0:
            return documents[:top_k]
        
        # Convert query to numpy array
        query_vec = np.array(query_embedding)
        
        # Get embeddings for all documents
        doc_embeddings = []
        for doc in documents:
            # Get embedding from vector store or compute
            doc_text = doc['text']
            doc_emb = self.embedding_model.embed(doc_text)[0]
            doc_embeddings.append(doc_emb)
        
        doc_embeddings = np.array(doc_embeddings)
        
        # Calculate relevance scores (cosine similarity with query)
        relevance_scores = self._cosine_similarity(query_vec, doc_embeddings)
        
        # MMR algorithm
        selected_indices = []
        remaining_indices = list(range(len(documents)))
        
        # Select first document (highest relevance)
        first_idx = np.argmax(relevance_scores)
        selected_indices.append(first_idx)
        remaining_indices.remove(first_idx)
        
        # Select remaining documents
        while len(selected_indices) < top_k and remaining_indices:
            mmr_scores = []
            
            for idx in remaining_indices:
                # Relevance to query
                relevance = relevance_scores[idx]
                
                # Max similarity to already selected documents
                selected_embeddings = doc_embeddings[selected_indices]
                similarities = self._cosine_similarity(
                    doc_embeddings[idx], 
                    selected_embeddings
                )
                max_similarity = np.max(similarities) if len(similarities) > 0 else 0
                
                # MMR score
                mmr_score = lambda_param * relevance - (1 - lambda_param) * max_similarity
                mmr_scores.append((idx, mmr_score))
            
            # Select document with highest MMR score
            best_idx, _ = max(mmr_scores, key=lambda x: x[1])
            selected_indices.append(best_idx)
            remaining_indices.remove(best_idx)
        
        # Return selected documents in order
        return [documents[i] for i in selected_indices]
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> np.ndarray:
        """
        Calculate cosine similarity between vectors.
        
        Args:
            vec1: First vector or matrix
            vec2: Second vector or matrix
            
        Returns:
            Cosine similarity score(s)
        """
        # Ensure vec1 is 1D
        if vec1.ndim == 1:
            vec1 = vec1.reshape(1, -1)
        
        # Ensure vec2 is 2D
        if vec2.ndim == 1:
            vec2 = vec2.reshape(1, -1)
        
        # Calculate cosine similarity
        dot_product = np.dot(vec1, vec2.T)
        norm1 = np.linalg.norm(vec1, axis=1, keepdims=True)
        norm2 = np.linalg.norm(vec2, axis=1, keepdims=True)
        
        similarity = dot_product / (norm1 * norm2.T)
        
        return similarity.flatten()


if __name__ == "__main__":
    print("Hybrid retriever module - use via chatbot.py")
