"""
Main Execution Pipeline for the Hybrid Retrieval-Generation QA System.

This script orchestrates the complete pipeline:
1. Dense Retrieval (DPR) - Candidate generation
2. Query Augmentation (LLM) - Hypothetical answer generation  
3. Reranking (Cross-Encoder) - Passage re-scoring
4. Answer Extraction (Reader) - Final answer extraction
"""

import sys
from typing import List, Dict, Any, Optional
from tqdm import tqdm

from retriever import DPRRetriever
from generator import generate_hypothetical_answer
from reranker import CrossEncoderReranker
from reader import AnswerExtractor
import config


def run_pipeline(
    question: str,
    retriever: DPRRetriever,
    reranker: CrossEncoderReranker,
    reader: Optional[AnswerExtractor] = None,
    use_reader: bool = True,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Run the complete QA pipeline for a single question.
    
    Args:
        question: The user's question.
        retriever: Initialized DPR retriever instance.
        reranker: Initialized Cross-Encoder reranker instance.
        reader: Initialized answer extractor instance (optional).
        use_reader: Whether to use the reader for answer extraction.
        verbose: Whether to print intermediate results.
        
    Returns:
        Dictionary containing:
        - 'question': Original question
        - 'hypothetical_answer': LLM-generated pseudo-answer
        - 'original_top1': Top passage before reranking
        - 'reranked_top1': Top passage after reranking
        - 'top_5_passages': Top 5 passages after reranking
        - 'final_answer': Extracted answer (if reader is used)
    """
    result: Dict[str, Any] = {
        'question': question,
        'hypothetical_answer': '',
        'original_top1': None,
        'reranked_top1': None,
        'top_5_passages': [],
        'final_answer': None
    }
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"Question: {question}")
        print('='*70)
    
    # Step 1: Dense Retrieval
    if verbose:
        print("\n[Step 1] Dense Retrieval (DPR)...")
    
    passages = retriever.retrieve(question, k=config.TOP_K_RETRIEVAL)
    
    if not passages:
        print("No passages retrieved!")
        return result
    
    result['original_top1'] = passages[0]
    
    if verbose:
        print(f"  Retrieved {len(passages)} passages")
        print(f"  Original Top-1 (Score: {passages[0]['score']:.4f}):")
        print(f"    {passages[0]['text'][:150]}...")
    
    # Step 2: Query Augmentation (Generate Hypothetical Answer)
    if verbose:
        print("\n[Step 2] Query Augmentation (LLM)...")
    
    try:
        hypothetical_answer = generate_hypothetical_answer(question)
        result['hypothetical_answer'] = hypothetical_answer
        
        if verbose:
            print(f"  Hypothetical Answer: {hypothetical_answer}")
    
    except Exception as e:
        print(f"  Warning: Could not generate hypothetical answer: {e}")
        hypothetical_answer = ""
    
    # Step 3: Reranking
    if verbose:
        print("\n[Step 3] Reranking (Cross-Encoder)...")
    
    reranked_passages = reranker.rank(
        question=question,
        pseudo_answer=hypothetical_answer,
        passages=passages,
        top_k=config.TOP_K_RERANK
    )
    
    result['reranked_top1'] = reranked_passages[0] if reranked_passages else None
    result['top_5_passages'] = reranked_passages
    
    if verbose and reranked_passages:
        print(f"  Reranked Top-1 (New Score: {reranked_passages[0]['new_score']:.4f}):")
        print(f"    {reranked_passages[0]['text'][:150]}...")
        
        print(f"\n  Top-5 Reranked Passages:")
        for i, p in enumerate(reranked_passages, 1):
            print(f"    {i}. Score: {p['new_score']:.4f} | {p['text'][:80]}...")
    
    # Step 4: Answer Extraction (Optional)
    if use_reader and reader is not None and reranked_passages:
        if verbose:
            print("\n[Step 4] Answer Extraction (Reader)...")
        
        answer_result = reader.extract_answer(
            question=question,
            passage=reranked_passages[0]['text']
        )
        
        result['final_answer'] = answer_result
        
        if verbose:
            print(f"  Final Answer: {answer_result['answer']}")
            print(f"  Confidence: {answer_result['score']:.4f}")
    
    return result


def main():
    """Main function to run the QA pipeline on test questions."""
    
    print("="*70)
    print("Hybrid Retrieval-Generation QA System")
    print("="*70)
    
    # Test questions - CFA Finance MCQ style (one-word/short answers)
    test_questions: List[str] = [
        "What is the formula for calculating Sharpe Ratio?",
        "Who developed Modern Portfolio Theory?",
        "What does a beta greater than 1 indicate?",
        "What type of yield curve signals a recession?",
        "What is the tax adjustment factor in the WACC formula?",
        "What is the Rule of 72 used for?",
        "What are the three forms of Efficient Market Hypothesis?",
        "What does EBITDA stand for?",
        "What is the typical hedge fund fee structure called?",
        "What does a positive NPV indicate?"
    ]
    
    # Initialize components
    print("\n[Initialization] Loading models...")
    
    try:
        retriever = DPRRetriever()
    except Exception as e:
        print(f"\nError initializing retriever: {e}")
        print("\nNote: The DPR index will be downloaded on first run.")
        print("This may take some time depending on your internet connection.")
        sys.exit(1)
    
    reranker = CrossEncoderReranker()
    
    # Initialize reader (optional - can use OpenAI instead)
    try:
        reader = AnswerExtractor()
        use_reader = True
    except Exception as e:
        print(f"\nWarning: Could not initialize reader: {e}")
        print("Continuing without answer extraction...")
        reader = None
        use_reader = False
    
    print("\n" + "="*70)
    print("Running Pipeline on Test Questions")
    print("="*70)
    
    # Store all results
    all_results: List[Dict[str, Any]] = []
    
    # Run pipeline for each question
    for question in test_questions:
        result = run_pipeline(
            question=question,
            retriever=retriever,
            reranker=reranker,
            reader=reader,
            use_reader=use_reader,
            verbose=True
        )
        all_results.append(result)
    
    # Print summary
    print("\n" + "="*70)
    print("SUMMARY OF RESULTS")
    print("="*70)
    
    for i, result in enumerate(all_results, 1):
        print(f"\n{i}. Question: {result['question']}")
        print(f"   Hypothetical Answer: {result['hypothetical_answer']}")
        if result['final_answer']:
            print(f"   Final Answer: {result['final_answer']['answer']} "
                  f"(Confidence: {result['final_answer']['score']:.2f})")
        elif result['reranked_top1']:
            print(f"   Top Passage: {result['reranked_top1']['text'][:100]}...")
    
    print("\n" + "="*70)
    print("Pipeline completed successfully!")
    print("="*70)
    
    return all_results


if __name__ == "__main__":
    main()
