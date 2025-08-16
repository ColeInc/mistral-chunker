# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Mistral Chunker is a Python utility for processing large text documents by chunking them into manageable pieces and sending them to a locally running Mistral-7B model. It handles token counting, smart sentence-based chunking with overlap, and supports multiple API formats (Ollama, TGI, vLLM).

## Development Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Ensure Mistral-7B is running locally:
   - **Ollama**: `ollama run mistral:7b` (default: http://localhost:11434)
   - **TGI**: Hugging Face Text Generation Inference server
   - **vLLM**: OpenAI-compatible API server

## Core Architecture

### Main Components

- **`MistralChunker` class** (`mistral_chunker.py`): Core chunking and API interaction logic
  - Token counting with tiktoken fallback to character approximation
  - Sentence-based chunking with configurable overlap
  - Support for multiple API formats (Ollama, TGI, vLLM)
  - Robust error handling and logging

- **Example scripts** (`example_usage.py`): Demonstrates common use cases
  - Text summarization
  - Question answering
  - Content analysis
  - Custom task processing

### Key Features

- **Smart Chunking**: Splits on sentence boundaries to maintain context
- **Token Management**: Configurable token limits with overlap between chunks
- **API Flexibility**: Auto-detects and adapts to different local API formats
- **Progress Tracking**: Comprehensive logging of processing status
- **Error Resilience**: Handles API failures gracefully

## Common Commands

```bash
# Run basic example
python mistral_chunker.py

# Run all usage examples
python example_usage.py

# Process custom text file
python -c "
from mistral_chunker import MistralChunker
chunker = MistralChunker()
with open('your_file.txt', 'r') as f:
    text = f.read()
responses = chunker.process_large_text(text, 'Summarize this text:')
chunker.save_results(responses, 'output.txt')
"
```

## Configuration

### API Endpoints

- **Ollama**: `http://localhost:11434/api/generate`
- **TGI**: `http://localhost:8080/generate`  
- **vLLM**: `http://localhost:8000/v1/chat/completions`

### Key Parameters

- `max_tokens`: Token limit per chunk (default: 4096, recommended: 3000 for responses)
- `overlap_tokens`: Context overlap between chunks (default: 200)
- `delay_between_calls`: Rate limiting between API calls (default: 1.0s)

## Usage Patterns

1. **Text Summarization**: Break large documents into chunks, summarize each
2. **Q&A Processing**: Answer questions about large documents chunk by chunk
3. **Content Analysis**: Extract themes, sentiment, or structured data
4. **Custom Tasks**: Any text processing task that exceeds model context limits