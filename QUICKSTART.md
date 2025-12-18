# Quick Start Guide

## Installation

```bash
# 1. Download the model (4GB - not in repo)
wget https://huggingface.co/MaziyarPanahi/BioMistral-7B-GGUF/resolve/main/BioMistral-7B.Q4_K_M.gguf

# Or visit: https://huggingface.co/MaziyarPanahi/BioMistral-7B-GGUF
# Download BioMistral-7B.Q4_K_M.gguf manually

# 2. Install dependencies
pip install -r requirements.txt

# Windows: If llama-cpp-python fails
pip install llama-cpp-python --prefer-binary --no-cache-dir --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

## Configuration

Edit `.env`:
```bash
QDRANT_URL=your_qdrant_url
QDRANT_API_KEY=your_api_key
GGUF_MODEL_PATH=BioMistral-7B.Q4_K_M.gguf
```

## Usage

### 1. Ingest Data (First Time Only)

```bash
python ingest_data.py
```

### 2. Run Chatbot

```bash
python main.py
```

### 3. Ask Questions

```
💬 You: how to treat acute rheumatic fever?

🤖 Assistant: [Answer with citations]

📊 Retrieved from 5 sources
🟢 Confidence: HIGH (93.8%)
```

## Commands

- `/quit` - Exit
- `/clear` - Clear history
- `/sources` - Show sources

## RAG Architecture (Simplified)

```
Query → Hybrid Search → Top-5 Chunks → LLM → Response
        (Dense+Sparse)                (GGUF)
```

### Key Components

1. **Semantic Chunking** - Preserves medical sections (800 words)
2. **Hybrid Retrieval** - PubMedBERT + BM25
3. **GGUF Model** - BioMistral-7B (4-bit quantized)
4. **Confidence Scoring** - Shows grounding percentage

## Configuration Options

### Performance

```bash
# Fast (less accurate)
TOP_K_DENSE=3
CHUNK_SIZE=512

# Balanced (recommended)
TOP_K_DENSE=5
CHUNK_SIZE=800

# Accurate (slower)
TOP_K_DENSE=10
CHUNK_SIZE=1000
```

### Advanced Features

```bash
# Enable re-ranking (better quality, slower)
USE_RERANKING=true

# Enable GPU acceleration (if CUDA available)
LLM_N_GPU_LAYERS=32
```

## Troubleshooting

### Model not found
```bash
ls BioMistral-7B.Q4_K_M.gguf
# Update GGUF_MODEL_PATH in .env
```

### Empty collection
```bash
python ingest_data.py
```

### Slow responses
```bash
# In .env
TOP_K_DENSE=3
USE_RERANKING=false
```

## How It Works

### 1. Document Processing
- PDFs → Semantic chunks (800 words)
- Detects headers: "Treatment", "Pharmacological", etc.
- Keeps sections together

### 2. Retrieval
- **Dense**: PubMedBERT embeddings (semantic)
- **Sparse**: BM25 keywords (exact match)
- **Fusion**: Combines both with RRF

### 3. Generation
- Context + Query → BioMistral-7B
- Temperature: 0.1 (factual)
- Max tokens: 512

### 4. Verification
- Checks response grounding
- Calculates confidence score
- Displays citations

## File Structure

```
├── data/              # Your PDFs
├── src/               # RAG system
├── main.py            # Run this
├── ingest_data.py     # Data ingestion
└── .env               # Config
```

## Performance

- **Speed**: 6-12 seconds per query
- **Accuracy**: 90%+ confidence
- **Grounding**: 93.8% tested

## Next Steps

1. Add your PDFs to `data/`
2. Run `python ingest_data.py`
3. Run `python main.py`
4. Ask medical questions!

See [README.md](README.md) for detailed documentation.
