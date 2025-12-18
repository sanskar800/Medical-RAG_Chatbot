"""
Data processing module for medical documents.
Handles loading, chunking, and preprocessing of various document formats.
"""

import os
from typing import List, Dict, Any
from pathlib import Path
import re

from pypdf import PdfReader
from docx import Document
import pandas as pd
from tqdm import tqdm


class DocumentProcessor:
    """Process medical documents from various formats."""
    
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        """
        Initialize document processor.
        
        Args:
            chunk_size: Maximum number of tokens per chunk
            chunk_overlap: Number of overlapping tokens between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def load_documents(self, data_dir: str) -> List[Dict[str, Any]]:
        """
        Load all documents from data directory.
        
        Args:
            data_dir: Path to directory containing documents
            
        Returns:
            List of document dictionaries with text and metadata
        """
        documents = []
        data_path = Path(data_dir)
        
        if not data_path.exists():
            raise ValueError(f"Data directory not found: {data_dir}")
        
        # Get all files
        files = list(data_path.glob("**/*"))
        
        print(f"Found {len(files)} files in {data_dir}")
        
        for file_path in tqdm(files, desc="Loading documents"):
            if file_path.is_file():
                try:
                    if file_path.suffix.lower() == '.pdf':
                        docs = self._load_pdf(file_path)
                    elif file_path.suffix.lower() == '.txt':
                        docs = self._load_txt(file_path)
                    elif file_path.suffix.lower() == '.docx':
                        docs = self._load_docx(file_path)
                    elif file_path.suffix.lower() in ['.csv', '.json']:
                        docs = self._load_structured(file_path)
                    else:
                        print(f"Skipping unsupported file type: {file_path}")
                        continue
                    
                    documents.extend(docs)
                except Exception as e:
                    print(f"Error loading {file_path}: {e}")
        
        print(f"Successfully loaded {len(documents)} document chunks")
        return documents
    
    def _load_pdf(self, file_path: Path) -> List[Dict[str, Any]]:
        """Load and chunk PDF document."""
        documents = []
        reader = PdfReader(str(file_path))
        
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if text.strip():
                chunks = self._chunk_text(text)
                for chunk_idx, chunk in enumerate(chunks):
                    documents.append({
                        'text': chunk,
                        'metadata': {
                            'source': str(file_path.name),
                            'page': page_num + 1,
                            'chunk': chunk_idx,
                            'type': 'pdf'
                        }
                    })
        
        return documents
    
    def _load_txt(self, file_path: Path) -> List[Dict[str, Any]]:
        """Load and chunk text document."""
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        chunks = self._chunk_text(text)
        documents = []
        
        for chunk_idx, chunk in enumerate(chunks):
            documents.append({
                'text': chunk,
                'metadata': {
                    'source': str(file_path.name),
                    'chunk': chunk_idx,
                    'type': 'txt'
                }
            })
        
        return documents
    
    def _load_docx(self, file_path: Path) -> List[Dict[str, Any]]:
        """Load and chunk Word document."""
        doc = Document(str(file_path))
        text = '\n'.join([para.text for para in doc.paragraphs])
        
        chunks = self._chunk_text(text)
        documents = []
        
        for chunk_idx, chunk in enumerate(chunks):
            documents.append({
                'text': chunk,
                'metadata': {
                    'source': str(file_path.name),
                    'chunk': chunk_idx,
                    'type': 'docx'
                }
            })
        
        return documents
    
    def _load_structured(self, file_path: Path) -> List[Dict[str, Any]]:
        """Load structured data (CSV/JSON)."""
        documents = []
        
        if file_path.suffix.lower() == '.csv':
            df = pd.read_csv(file_path)
        else:
            df = pd.read_json(file_path)
        
        for idx, row in df.iterrows():
            # Combine all columns into text
            text = ' '.join([f"{col}: {val}" for col, val in row.items() if pd.notna(val)])
            
            documents.append({
                'text': text,
                'metadata': {
                    'source': str(file_path.name),
                    'row': idx,
                    'type': file_path.suffix[1:]
                }
            })
        
        return documents
    
    def _chunk_text(self, text: str) -> List[str]:
        """
        Chunk text using semantic chunking to preserve medical sections.
        Detects headers and keeps related content together.
        """
        # Clean text
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Try to detect section headers (all caps, or numbered sections)
        lines = text.split('. ')
        
        chunks = []
        current_chunk = []
        current_length = 0
        
        # Patterns that indicate section headers
        header_patterns = [
            r'^[A-Z][A-Z\s]{10,}$',  # ALL CAPS headers
            r'^\d+\.\s*[A-Z]',  # Numbered sections
            r'^(Treatment|Management|Diagnosis|Symptoms|Salient features|Pharmacological|Non pharmacological)',  # Medical keywords
        ]
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Check if this is a header
            is_header = any(re.match(pattern, line) for pattern in header_patterns)
            
            # If we hit a header and current chunk is substantial, save it
            if is_header and current_length > 100:
                chunks.append('. '.join(current_chunk) + '.')
                current_chunk = [line]
                current_length = len(line.split())
            else:
                current_chunk.append(line)
                current_length += len(line.split())
                
                # If chunk is getting too large, split it
                if current_length > self.chunk_size:
                    chunks.append('. '.join(current_chunk) + '.')
                    # Keep overlap
                    overlap_words = ' '.join(current_chunk).split()[-self.chunk_overlap:]
                    current_chunk = [' '.join(overlap_words)]
                    current_length = len(overlap_words)
        
        # Add remaining chunk
        if current_chunk:
            chunks.append('. '.join(current_chunk) + '.')
        
        # Fallback to old method if semantic chunking produces too few chunks
        if len(chunks) < 2:
            return self._chunk_text_simple(text)
        
        return chunks
    
    def _chunk_text_simple(self, text: str) -> List[str]:
        """
        Simple word-based chunking (fallback).
        """
        words = text.split()
        chunks = []
        start = 0
        
        while start < len(words):
            end = start + self.chunk_size
            chunk_words = words[start:end]
            chunks.append(' '.join(chunk_words))
            
            # Move start position with overlap
            start = end - self.chunk_overlap
            
            # Prevent infinite loop
            if start >= len(words):
                break
        
        return chunks


if __name__ == "__main__":
    # Test the processor
    processor = DocumentProcessor()
    docs = processor.load_documents("data")
    print(f"\nProcessed {len(docs)} chunks")
    if docs:
        print(f"\nSample chunk:")
        print(f"Text: {docs[0]['text'][:200]}...")
        print(f"Metadata: {docs[0]['metadata']}")
