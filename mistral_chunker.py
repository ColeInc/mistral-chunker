import requests
import time
import tiktoken
from typing import List, Generator
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class MistralChunker:
    def __init__(self, api_url="http://localhost:11434/api/generate", model="mistral:7b", max_tokens=4096):
        """
        Initialize the Mistral chunker.
        
        Args:
            api_url: URL for the local Mistral API
            model: Model name (adjust based on your setup)
            max_tokens: Maximum tokens per chunk (leave room for response)
        """
        self.api_url = api_url
        self.model = model
        self.max_tokens = max_tokens
        
        # Try to get a tokenizer - fallback to approximate counting
        try:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")  # GPT tokenizer as approximation
        except ImportError:
            logger.warning("Could not load tokenizer, using character approximation")
            self.tokenizer = None
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        if self.tokenizer:
            return len(self.tokenizer.encode(text))
        else:
            # Rough approximation: 1 token ≈ 4 characters
            return len(text) // 4
    
    def chunk_text(self, text: str, overlap_tokens: int = 200) -> Generator[str, None, None]:
        """
        Split text into chunks that fit within token limits.
        
        Args:
            text: The text to chunk
            overlap_tokens: Number of tokens to overlap between chunks
            
        Yields:
            Text chunks
        """
        sentences = text.split('. ')
        current_chunk = ""
        current_tokens = 0
        
        for sentence in sentences:
            sentence_tokens = self.count_tokens(sentence + '. ')
            
            # If adding this sentence would exceed limit, yield current chunk
            if current_tokens + sentence_tokens > self.max_tokens:
                if current_chunk:
                    yield current_chunk.strip()
                    
                    # Start new chunk with overlap
                    overlap_text = self.get_overlap_text(current_chunk, overlap_tokens)
                    current_chunk = overlap_text + sentence + '. '
                    current_tokens = self.count_tokens(current_chunk)
                else:
                    # Single sentence is too long, split it
                    yield sentence
                    current_chunk = ""
                    current_tokens = 0
            else:
                current_chunk += sentence + '. '
                current_tokens += sentence_tokens
        
        # Yield the last chunk if it exists
        if current_chunk.strip():
            yield current_chunk.strip()
    
    def get_overlap_text(self, text: str, overlap_tokens: int) -> str:
        """Get the last N tokens of text for overlap."""
        words = text.split()
        # Rough approximation: take last N words where N ≈ overlap_tokens
        overlap_words = max(1, overlap_tokens // 2)  # Rough conversion
        return ' '.join(words[-overlap_words:]) + ' '
    
    def call_mistral_api(self, prompt: str, system_prompt: str = None) -> str:
        """
        Call the local Mistral API.
        
        Args:
            prompt: The text prompt
            system_prompt: Optional system prompt
            
        Returns:
            Model response
        """
        # Adjust this based on your API setup
        if "ollama" in self.api_url:
            # Ollama format
            data = {
                "model": self.model,
                "prompt": prompt,
                "system": system_prompt,
                "stream": False,
                "options": {
                    "temperature": 0.7,
                    "top_p": 0.9
                }
            }
        else:
            # Generic format - adjust as needed
            data = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt or "You are a helpful assistant."},
                    {"role": "user", "content": prompt}
                ]
            }
        
        try:
            response = requests.post(self.api_url, json=data, timeout=60)
            response.raise_for_status()
            
            result = response.json()
            
            # Extract response based on API format
            if "response" in result:
                return result["response"]
            elif "choices" in result:
                return result["choices"][0]["message"]["content"]
            else:
                return str(result)
                
        except requests.exceptions.RequestException as e:
            logger.error(f"API request failed: {e}")
            return f"Error: {e}"
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            return f"Error: {e}"
    
    def process_large_text(self, text: str, task_prompt: str, system_prompt: str = None, 
                          delay_between_calls: float = 1.0) -> List[str]:
        """
        Process large text by chunking and sending each chunk to Mistral.
        
        Args:
            text: Large text to process
            task_prompt: The task instruction (e.g., "Summarize this text:")
            system_prompt: Optional system prompt
            delay_between_calls: Seconds to wait between API calls
            
        Returns:
            List of responses for each chunk
        """
        chunks = list(self.chunk_text(text))
        logger.info(f"Split text into {len(chunks)} chunks")
        
        responses = []
        
        for i, chunk in enumerate(chunks, 1):
            logger.info(f"Processing chunk {i}/{len(chunks)}")
            
            # Combine task prompt with chunk
            full_prompt = f"{task_prompt}\n\nText to process:\n{chunk}"
            
            # Call API
            response = self.call_mistral_api(full_prompt, system_prompt)
            responses.append(response)
            
            logger.info(f"Chunk {i} processed. Response length: {len(response)} characters")
            
            # Add delay to avoid overwhelming the API
            if delay_between_calls > 0 and i < len(chunks):
                time.sleep(delay_between_calls)
        
        return responses
    
    def save_results(self, responses: List[str], output_file: str):
        """Save responses to a file."""
        with open(output_file, 'w', encoding='utf-8') as f:
            for i, response in enumerate(responses, 1):
                f.write(f"=== CHUNK {i} RESPONSE ===\n")
                f.write(response)
                f.write("\n\n")
        
        logger.info(f"Results saved to {output_file}")

# Example usage
def main():
    print("Use process_input.py instead - this is just the library module.")
    print("Run: python process_input.py")

if __name__ == "__main__":
    main()