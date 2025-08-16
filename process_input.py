#!/usr/bin/env python3
"""
Process input.txt file and save results with timestamped filenames.
"""

import os
from datetime import datetime
from mistral_chunker import MistralChunker

# Constants
DEFAULT_API_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "mistral"
INPUT_FILE = "input.txt"
OUTPUT_DIR = "output"


def get_timestamp_filename(task_type="processed"):
    """Generate timestamped filename."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{task_type}_{timestamp}.txt"


def ensure_output_dir():
    """Create output directory if it doesn't exist."""
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)


def read_input_file():
    """Read content from input.txt file."""
    try:
        with open(INPUT_FILE, "r", encoding="utf-8") as f:
            content = f.read().strip()

        if not content or content.startswith("Paste your large text here"):
            print(f"Please add your text content to {INPUT_FILE}")
            return None

        return content
    except FileNotFoundError:
        print(
            f"Error: {INPUT_FILE} not found. Please create it with your text content.")
        return None


def summarize_text():
    """Summarize the input text."""
    print("=== TEXT SUMMARIZATION ===")

    content = read_input_file()
    if not content:
        return

    chunker = MistralChunker(
        api_url=DEFAULT_API_URL,
        model=DEFAULT_MODEL,
        max_tokens=3000
    )

    responses = chunker.process_large_text(
        text=content,
        task_prompt="Summarize this text in 2-3 sentences:",
        system_prompt="You are a helpful summarization assistant.",
        delay_between_calls=1.0
    )

    ensure_output_dir()
    output_file = os.path.join(OUTPUT_DIR, get_timestamp_filename("summary"))
    chunker.save_results(responses, output_file)

    print(f"Summary saved to: {output_file}")
    return output_file


def analyze_text():
    """Analyze the input text for themes and insights."""
    print("=== TEXT ANALYSIS ===")

    content = read_input_file()
    if not content:
        return

    chunker = MistralChunker(
        api_url=DEFAULT_API_URL,
        model=DEFAULT_MODEL,
        max_tokens=3000
    )

    responses = chunker.process_large_text(
        text=content,
        task_prompt="Analyze this text and identify the key themes, main points, and important insights:",
        system_prompt="You are an expert text analyst. Provide structured analysis with clear insights.",
        delay_between_calls=1.0
    )

    ensure_output_dir()
    output_file = os.path.join(OUTPUT_DIR, get_timestamp_filename("analysis"))
    chunker.save_results(responses, output_file)

    print(f"Analysis saved to: {output_file}")
    return output_file


def answer_question(question):
    """Answer a specific question about the input text."""
    print(f"=== QUESTION ANSWERING: {question} ===")

    content = read_input_file()
    if not content:
        return

    chunker = MistralChunker(
        api_url=DEFAULT_API_URL,
        model=DEFAULT_MODEL,
        max_tokens=3000
    )

    responses = chunker.process_large_text(
        text=content,
        task_prompt=f"Based on the following text, answer this question: {question}",
        system_prompt="You are a helpful assistant. Provide detailed answers based on the text.",
        delay_between_calls=1.0
    )

    ensure_output_dir()
    output_file = os.path.join(OUTPUT_DIR, get_timestamp_filename("qa"))
    chunker.save_results(responses, output_file)

    print(f"Q&A results saved to: {output_file}")
    return output_file


def custom_task(task_prompt, system_prompt=None):
    """Process text with a custom task prompt."""
    print(f"=== CUSTOM TASK ===")

    content = read_input_file()
    if not content:
        return

    chunker = MistralChunker(
        api_url=DEFAULT_API_URL,
        model=DEFAULT_MODEL,
        max_tokens=3000
    )

    responses = chunker.process_large_text(
        text=content,
        task_prompt=task_prompt,
        system_prompt=system_prompt or "You are a helpful assistant.",
        delay_between_calls=1.0
    )

    ensure_output_dir()
    output_file = os.path.join(OUTPUT_DIR, get_timestamp_filename("custom"))
    chunker.save_results(responses, output_file)

    print(f"Custom task results saved to: {output_file}")
    return output_file


def interactive_menu():
    """Display interactive menu for processing options."""
    while True:
        print("\n" + "="*50)
        print("MISTRAL CHUNKER - TEXT PROCESSOR")
        print("="*50)
        print(f"Input file: {INPUT_FILE}")
        print(f"Output directory: {OUTPUT_DIR}")
        print()
        print("Choose an option:")
        print("1. Summarize text")
        print("2. Analyze text")
        print("3. Answer a question")
        print("4. Custom task")
        print("5. Exit")
        print()

        choice = input("Enter your choice (1-5): ").strip()

        if choice == "1":
            summarize_text()
        elif choice == "2":
            analyze_text()
        elif choice == "3":
            question = input("Enter your question: ").strip()
            if question:
                answer_question(question)
        elif choice == "4":
            task = input("Enter your task prompt: ").strip()
            if task:
                system = input("Enter system prompt (optional): ").strip()
                custom_task(task, system if system else None)
        elif choice == "5":
            print("Goodbye!")
            break
        else:
            print("Invalid choice. Please try again.")


def main():
    """Main function - run interactive menu or direct processing."""
    print("Mistral Chunker - Automated Text Processor")
    print("=" * 50)

    # Test API connection
    chunker = MistralChunker(api_url=DEFAULT_API_URL, model=DEFAULT_MODEL)
    test_response = chunker.call_mistral_api(
        "Hello", "You are a helpful assistant.")

    if "Error" in test_response:
        print(f"⚠ API connection failed: {test_response}")
        print("Make sure your Mistral server is running!")
        print(f"Expected at: {DEFAULT_API_URL}")
        return
    else:
        print("✓ API connection successful")

    # Check if input file has content
    content = read_input_file()
    if not content:
        print(f"\nPlease add your text to {INPUT_FILE} and run again.")
        return

    # Run interactive menu
    interactive_menu()


if __name__ == "__main__":
    main()
