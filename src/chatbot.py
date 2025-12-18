"""
Main RAG Chatbot Application
Enhanced with professional retrieval and generation techniques.
"""

import os
from typing import List, Dict, Optional
from dotenv import load_dotenv

from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore
from src.retriever import HybridRetriever
from src.llm import BioMistralLLM
from src.reranker import Reranker


class MedicalRAGChatbot:
    """Medical RAG Chatbot combining retrieval and generation."""
    
    def __init__(self):
        """Initialize chatbot components."""
        load_dotenv()
        
        print("=" * 60)
        print("Initializing Medical RAG Chatbot")
        print("=" * 60)
        
        # Load configuration
        self.collection_name = os.getenv('COLLECTION_NAME', 'medical_documents')
        self.top_k = int(os.getenv('TOP_K_DENSE', 10))
        self.use_reranking = os.getenv('USE_RERANKING', 'true').lower() == 'true'
        self.use_compression = os.getenv('USE_CONTEXTUAL_COMPRESSION', 'true').lower() == 'true'
        self.compression_threshold = float(os.getenv('COMPRESSION_THRESHOLD', 0.3))
        self.mmr_diversity = float(os.getenv('MMR_DIVERSITY_SCORE', 0.7))
        
        # Initialize embedding model
        print("\n[1/5] Loading embedding model...")
        embedding_model_name = os.getenv('EMBEDDING_MODEL', 'NeuML/pubmedbert-base-embeddings')
        self.embedding_model = EmbeddingModel(embedding_model_name)
        
        # Initialize vector store
        print("\n[2/5] Connecting to Qdrant...")
        self.vector_store = VectorStore(
            url=os.getenv('QDRANT_URL'),
            api_key=os.getenv('QDRANT_API_KEY'),
            collection_name=self.collection_name,
            embedding_dim=self.embedding_model.embedding_dim
        )
        
        # Check collection info
        try:
            info = self.vector_store.get_collection_info()
            print(f"Collection '{info['name']}' has {info['points_count']} documents")
            
            if info['points_count'] == 0:
                print("\n⚠️  WARNING: No documents in collection!")
                print("Please run 'python ingest_data.py' first to load documents.")
                raise ValueError("Empty collection - please ingest data first")
        except Exception as e:
            print(f"\n⚠️  Error accessing collection: {e}")
            print("Please run 'python ingest_data.py' to create and populate the collection.")
            raise
        
        # Load documents for BM25 (sparse retrieval)
        print("\n[3/5] Loading documents for hybrid retrieval...")
        self.documents = self._load_all_documents()
        
        # Initialize re-ranker (if enabled)
        self.reranker = None
        if self.use_reranking:
            print("\n[4/5] Loading re-ranker model...")
            reranker_model = os.getenv('RERANKER_MODEL', 'cross-encoder/ms-marco-MiniLM-L-6-v2')
            self.reranker = Reranker(reranker_model)
        else:
            print("\n[4/5] Re-ranking disabled")
        
        # Initialize hybrid retriever
        self.retriever = HybridRetriever(
            vector_store=self.vector_store,
            embedding_model=self.embedding_model,
            documents=self.documents,
            reranker=self.reranker,
            use_reranking=self.use_reranking,
            use_compression=self.use_compression,
            compression_threshold=self.compression_threshold
        )
        
        # Initialize LLM
        print(f"\n[5/5] Loading BioMistral-7B from GGUF...")
        model_path = os.getenv('GGUF_MODEL_PATH', 'BioMistral-7B.Q4_K_M.gguf')
        n_ctx = int(os.getenv('LLM_N_CTX', 4096))
        n_gpu_layers = int(os.getenv('LLM_N_GPU_LAYERS', 0))
        
        self.llm = BioMistralLLM(
            model_path=model_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers
        )
        
        # Conversation history
        self.conversation_history: List[Dict] = []
        
        print("\n" + "=" * 60)
        print("[OK] Chatbot initialized successfully!")
        print("=" * 60)
        print(f"Configuration:")
        print(f"  - Re-ranking: {'Enabled' if self.use_reranking else 'Disabled'}")
        print(f"  - Contextual Compression: {'Enabled' if self.use_compression else 'Disabled'}")
        print(f"  - MMR Diversity: {self.mmr_diversity}")
        print(f"  - Top-K Results: {self.top_k}")
        print("=" * 60)
    
    def _load_all_documents(self) -> List[Dict]:
        """Load all documents from Qdrant for BM25 indexing."""
        # Scroll through all points in collection
        documents = []
        offset = None
        
        while True:
            results, offset = self.vector_store.client.scroll(
                collection_name=self.collection_name,
                limit=100,
                offset=offset,
                with_vectors=False
            )
            
            for point in results:
                documents.append({
                    'text': point.payload['text'],
                    'metadata': point.payload['metadata']
                })
            
            if offset is None:
                break
        
        print(f"Loaded {len(documents)} documents for BM25 indexing")
        return documents
    
    def query(self, user_query: str, top_k: Optional[int] = None) -> Dict:
        """
        Process user query and generate response.
        
        Args:
            user_query: User's question
            top_k: Number of documents to retrieve (default from config)
            
        Returns:
            Dict with response, sources, and metadata
        """
        if top_k is None:
            top_k = self.top_k
        
        print(f"\n🔍 Retrieving relevant documents...")
        
        # Retrieve relevant documents with advanced techniques
        retrieved_docs = self.retriever.retrieve(
            query=user_query, 
            top_k=top_k,
            mmr_lambda=self.mmr_diversity
        )
        
        print(f"[OK] Retrieved {len(retrieved_docs)} documents")
        
        # Create RAG prompt
        prompt = self.llm.create_rag_prompt(
            query=user_query,
            context_docs=retrieved_docs,
            conversation_history=self.conversation_history
        )
        
        print(f"\n🤖 Generating response...")
        
        # Generate response
        response = self.llm.generate_response(prompt)
        
        # Verify response grounding
        grounding_check = self.llm.verify_response_grounding(response, retrieved_docs)
        
        print(f"[OK] Response generated (Confidence: {grounding_check['confidence']})")
        
        # Update conversation history
        self.conversation_history.append({
            'user': user_query,
            'assistant': response
        })
        
        return {
            'response': response,
            'sources': retrieved_docs[:5],  # Return top 5 sources
            'num_sources': len(retrieved_docs),
            'grounding_check': grounding_check
        }
    
    def clear_history(self):
        """Clear conversation history."""
        self.conversation_history = []
        print("[OK] Conversation history cleared")


if __name__ == "__main__":
    print("Medical RAG Chatbot - use main.py for interactive chat")
