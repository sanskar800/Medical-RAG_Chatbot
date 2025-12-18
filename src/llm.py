"""
BioMistral-7B Language Model using GGUF format with llama-cpp-python.
"""

import os
from typing import List, Dict, Optional
from llama_cpp import Llama


class BioMistralLLM:
    """BioMistral-7B with GGUF quantization for efficient inference."""
    
    def __init__(self, model_path: str = "BioMistral-7B.Q4_K_M.gguf", 
                 n_ctx: int = 4096,
                 n_gpu_layers: int = 0):
        """
        Initialize BioMistral model from GGUF file.
        
        Args:
            model_path: Path to GGUF model file
            n_ctx: Context window size
            n_gpu_layers: Number of layers to offload to GPU (0 = CPU only)
        """
        self.model_path = model_path
        
        # Check if model file exists
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model file not found: {model_path}\n"
                f"Please ensure the GGUF model is in the correct location."
            )
        
        print(f"Loading BioMistral-7B from {model_path}...")
        print(f"Context window: {n_ctx}, GPU layers: {n_gpu_layers}")
        
        # Initialize llama-cpp model
        self.model = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=False
        )
        
        print("Model loaded successfully!")
    
    def generate_response(self, prompt: str, max_tokens: int = 512, 
                         temperature: float = 0.1, top_p: float = 0.95,
                         top_k: int = 50, repeat_penalty: float = 1.15) -> str:
        """
        Generate response from prompt.
        
        Args:
            prompt: Input prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (lower = more factual, default 0.1)
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            repeat_penalty: Penalty for repetition
            
        Returns:
            Generated text
        """
        # Generate response
        output = self.model(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repeat_penalty=repeat_penalty,
            stop=["</s>", "[INST]", "User:", "\n\nQuestion:"],
            echo=False
        )
        
        # Extract generated text
        response = output['choices'][0]['text'].strip()
        return response
    
    def create_rag_prompt(self, query: str, context_docs: List[Dict], 
                         conversation_history: Optional[List[Dict]] = None) -> str:
        """
        Create RAG prompt with retrieved context using advanced prompt engineering.
        
        Args:
            query: User query
            context_docs: Retrieved documents
            conversation_history: Previous conversation turns
            
        Returns:
            Formatted prompt
        """
        # Build context from retrieved documents with citations
        context_parts = []
        for i, doc in enumerate(context_docs[:5], 1):  # Use top 5 documents
            source = doc['metadata'].get('source', 'Unknown')
            page = doc['metadata'].get('page', '')
            page_info = f", Page {page}" if page else ""
            
            # Add source citation
            citation = f"[Source {i}: {source}{page_info}]"
            context_parts.append(f"{citation}\n{doc['text']}\n")
        
        context = "\n".join(context_parts)
        
        # Build conversation history
        history_text = ""
        if conversation_history:
            for turn in conversation_history[-2:]:  # Last 2 turns for context
                history_text += f"Previous Question: {turn['user']}\nPrevious Answer: {turn['assistant']}\n\n"
        
        # Simplified prompt - focus on using context
        system_instruction = """You are a medical AI assistant. Answer questions using the provided medical documents.

RULES:
1. Answer the SPECIFIC question asked - if asked about "treatment", focus on treatment steps, not prevention
2. Use information from the context provided
3. Cite sources with [Source X]
4. If the context doesn't have the answer, say: "I cannot find this information in the provided documents"
5. Be clear and direct"""

        # Construct final prompt
        prompt = f"""[INST] {system_instruction}

CONTEXT:
{context}

{history_text}QUESTION: {query}

Answer the SPECIFIC question above using the context. Focus on what was asked (e.g., if "treatment" is asked, prioritize treatment steps over prevention). Cite sources. [/INST]

ANSWER:"""
        
        return prompt
    
    def verify_response_grounding(self, response: str, context_docs: List[Dict]) -> Dict:
        """
        Verify if the response is grounded in the provided context.
        
        Args:
            response: Generated response
            context_docs: Context documents used
            
        Returns:
            Dict with grounding verification results
        """
        # Simple keyword-based grounding check
        response_lower = response.lower()
        context_text = " ".join([doc['text'].lower() for doc in context_docs])
        
        # Extract key phrases from response (simple word-based)
        response_words = set(response_lower.split())
        context_words = set(context_text.split())
        
        # Calculate overlap
        common_words = response_words.intersection(context_words)
        overlap_ratio = len(common_words) / len(response_words) if response_words else 0
        
        # Check for hallucination indicators
        hallucination_phrases = [
            "i cannot find", "not mentioned", "not in the context",
            "not available", "not provided"
        ]
        
        is_refusal = any(phrase in response_lower for phrase in hallucination_phrases)
        
        return {
            'overlap_ratio': overlap_ratio,
            'is_grounded': overlap_ratio > 0.3 or is_refusal,
            'is_refusal': is_refusal,
            'confidence': 'high' if overlap_ratio > 0.5 else 'medium' if overlap_ratio > 0.3 else 'low'
        }


if __name__ == "__main__":
    print("BioMistral LLM module - use via chatbot.py")
