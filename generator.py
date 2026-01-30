"""
Query Augmentation Module using OpenAI API.
Generates hypothetical answers to guide the reranking process.
"""

from typing import Optional
from openai import OpenAI

import config


# System prompt for generating hypothetical answers
SYSTEM_PROMPT = """You are a helpful assistant. Provide a concise, factual answer to the user's question. If uncertain, provide key entities. Do not explain."""


def generate_hypothetical_answer(
    question: str,
    model: str = config.OPENAI_MODEL,
    max_tokens: int = 100,
    temperature: float = 0.3
) -> str:
    """
    Generate a hypothetical answer for a given question using OpenAI API.
    
    This function asks the LLM to predict a short, concise answer or keywords
    for the question. The generated answer is used to augment the query
    for better reranking results.
    
    Args:
        question: The user's question string.
        model: OpenAI model to use (default: from config).
        max_tokens: Maximum tokens in the response.
        temperature: Sampling temperature (lower = more deterministic).
        
    Returns:
        Predicted answer string (e.g., "Argentina national football team").
        
    Raises:
        ValueError: If OPENAI_API_KEY is not set.
        
    Example:
        >>> answer = generate_hypothetical_answer("Who won the 2022 World Cup?")
        >>> print(answer)
        "Argentina"
    """
    if not config.OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY is not set. Please set it in your environment "
            "variables or in a .env file."
        )
    
    try:
        # Initialize OpenAI client
        client = OpenAI(api_key=config.OPENAI_API_KEY)
        
        # Create chat completion
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question}
            ],
            max_tokens=max_tokens,
            temperature=temperature
        )
        
        # Extract the generated answer
        hypothetical_answer = response.choices[0].message.content.strip()
        
        return hypothetical_answer
    
    except Exception as e:
        print(f"Error generating hypothetical answer: {e}")
        # Return empty string on error to allow pipeline to continue
        return ""


def generate_hypothetical_answer_batch(
    questions: list[str],
    model: str = config.OPENAI_MODEL,
    max_tokens: int = 100,
    temperature: float = 0.3
) -> list[str]:
    """
    Generate hypothetical answers for multiple questions.
    
    Args:
        questions: List of question strings.
        model: OpenAI model to use.
        max_tokens: Maximum tokens per response.
        temperature: Sampling temperature.
        
    Returns:
        List of predicted answer strings.
    """
    from tqdm import tqdm
    
    answers = []
    for question in tqdm(questions, desc="Generating hypothetical answers"):
        answer = generate_hypothetical_answer(
            question, 
            model=model,
            max_tokens=max_tokens,
            temperature=temperature
        )
        answers.append(answer)
    
    return answers


if __name__ == "__main__":
    # Test the generator
    test_questions = [
        "Who won the 2022 World Cup?",
        "What is the capital of Australia?",
        "Who wrote Romeo and Juliet?"
    ]
    
    print("Testing Hypothetical Answer Generator\n")
    
    for question in test_questions:
        print(f"Question: {question}")
        try:
            answer = generate_hypothetical_answer(question)
            print(f"Hypothetical Answer: {answer}\n")
        except ValueError as e:
            print(f"Error: {e}\n")
