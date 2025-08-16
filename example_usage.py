#!/usr/bin/env python3
"""
Example usage of MistralChunker for different tasks.
"""

from mistral_chunker import MistralChunker

def summarization_example():
    """Example: Summarizing a large document."""
    print("=== SUMMARIZATION EXAMPLE ===")
    
    chunker = MistralChunker(
        api_url="http://localhost:11434/api/generate",
        model="mistral:7b",
        max_tokens=3000
    )
    
    # Sample large text (replace with your actual large text file)
    sample_text = """
    Your large text content goes here. This could be a research paper,
    book chapter, or any long document you want to process.
    """ * 100  # Simulate a large text
    
    responses = chunker.process_large_text(
        text=sample_text,
        task_prompt="Summarize this text in 2-3 sentences:",
        system_prompt="You are a helpful summarization assistant.",
        delay_between_calls=1.0
    )
    
    chunker.save_results(responses, "summaries.txt")
    print(f"Generated {len(responses)} summaries")

def question_answering_example():
    """Example: Answering questions about a large document."""
    print("\n=== QUESTION ANSWERING EXAMPLE ===")
    
    chunker = MistralChunker(
        api_url="http://localhost:11434/api/generate",
        model="mistral:7b",
        max_tokens=3000
    )
    
    # Load your document
    try:
        with open("document.txt", "r", encoding="utf-8") as f:
            document_text = f.read()
    except FileNotFoundError:
        print("document.txt not found, using sample text")
        document_text = "Sample document content for demonstration."
    
    question = "What are the main themes discussed in this document?"
    
    responses = chunker.process_large_text(
        text=document_text,
        task_prompt=f"Based on the following text, answer this question: {question}",
        system_prompt="You are a helpful analysis assistant. Provide detailed answers based on the text.",
        delay_between_calls=1.0
    )
    
    chunker.save_results(responses, "qa_responses.txt")
    print(f"Generated {len(responses)} answers")

def analysis_example():
    """Example: Analyzing text for specific patterns or insights."""
    print("\n=== ANALYSIS EXAMPLE ===")
    
    chunker = MistralChunker(
        api_url="http://localhost:11434/api/generate",
        model="mistral:7b",
        max_tokens=3000
    )
    
    # Sample text for analysis
    sample_text = """
    Your text for analysis goes here. This could be customer feedback,
    social media posts, academic papers, etc.
    """ * 50
    
    responses = chunker.process_large_text(
        text=sample_text,
        task_prompt="Analyze this text and identify the key themes, sentiments, and important insights:",
        system_prompt="You are an expert text analyst. Provide structured analysis with clear insights.",
        delay_between_calls=1.0
    )
    
    chunker.save_results(responses, "analysis_results.txt")
    print(f"Generated {len(responses)} analysis reports")

def custom_task_example():
    """Example: Custom task with specific requirements."""
    print("\n=== CUSTOM TASK EXAMPLE ===")
    
    # Configure for different API (e.g., TGI or vLLM)
    chunker = MistralChunker(
        api_url="http://localhost:8080/generate",  # TGI example
        model="mistralai/Mistral-7B-Instruct-v0.2",
        max_tokens=2500
    )
    
    sample_text = "Your custom text content..."
    
    responses = chunker.process_large_text(
        text=sample_text,
        task_prompt="Extract all dates, names, and locations mentioned in this text:",
        system_prompt="You are a precise information extraction assistant. Format your output as structured lists.",
        delay_between_calls=0.5
    )
    
    chunker.save_results(responses, "extracted_info.txt")
    print(f"Extracted information from {len(responses)} chunks")

def main():
    """Run all examples."""
    print("Mistral Chunker Example Usage")
    print("=" * 40)
    
    # Check if Mistral is running (optional)
    chunker = MistralChunker()
    test_response = chunker.call_mistral_api("Hello", "You are a helpful assistant.")
    
    if "Error" in test_response:
        print(f"Warning: API test failed - {test_response}")
        print("Make sure your Mistral server is running at the configured URL")
        return
    else:
        print("✓ API connection successful")
    
    # Run examples
    try:
        summarization_example()
        question_answering_example()
        analysis_example()
        # custom_task_example()  # Uncomment if using different API
        
        print("\n=== ALL EXAMPLES COMPLETED ===")
        print("Check the output files for results:")
        print("- summaries.txt")
        print("- qa_responses.txt") 
        print("- analysis_results.txt")
        
    except Exception as e:
        print(f"Error running examples: {e}")

if __name__ == "__main__":
    main()