"""
Reranking Module using Cross-Encoder from sentence-transformers.
Re-scores retrieved passages based on relevance to the augmented query.
"""

from typing import List, Dict, Any
import numpy as np
from sentence_transformers import CrossEncoder
from tqdm import tqdm

import config


class CrossEncoderReranker:
    """
    Cross-Encoder based reranker using sentence-transformers.
    
    Re-scores passages based on their similarity to an augmented query
    (combining the original question with a hypothetical answer).
    
    Attributes:
        model: CrossEncoder model for scoring query-passage pairs.
    """
    
    def __init__(self, model_name: str = config.RERANKER_MODEL) -> None:
        """
        Initialize the Cross-Encoder Reranker.
        
        Args:
            model_name: Name of the cross-encoder model to load.
        """
        print(f"Loading Cross-Encoder model: {model_name}")
        self.model = CrossEncoder(model_name)
        print("Cross-Encoder Reranker initialized successfully!")
    
    def rank(
        self,
        question: str,
        pseudo_answer: str,
        passages: List[Dict[str, Any]],
        top_k: int = config.TOP_K_RERANK,
        show_progress: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Re-rank passages based on their relevance to the augmented query.
        
        Combines the question and pseudo-answer to create an augmented query,
        then scores each passage against this query using the cross-encoder.
        
        Args:
            question: The original user question.
            pseudo_answer: The LLM-generated hypothetical answer.
            passages: List of passage dictionaries from retrieval.
            top_k: Number of top passages to return after reranking.
            show_progress: Whether to show progress bar.
            
        Returns:
            Top-k passages sorted by new reranking score (descending).
            Each passage dict will have an additional 'new_score' key.
            
        Example:
            >>> reranker = CrossEncoderReranker()
            >>> reranked = reranker.rank(
            ...     question="Who won the 2022 World Cup?",
            ...     pseudo_answer="Argentina",
            ...     passages=retrieved_passages
            ... )
        """
        if not passages:
            return []
        
        # Construct the augmented query
        combined_query = f"{question} {pseudo_answer}".strip()
        
        # Create query-passage pairs for the cross-encoder
        pairs = [[combined_query, passage['text']] for passage in passages]
        
        # Predict relevance scores
        if show_progress:
            print("Scoring passages with Cross-Encoder...")
        
        scores = self.model.predict(
            pairs,
            show_progress_bar=show_progress
        )
        
        # Update passages with new scores
        for i, passage in enumerate(passages):
            passage['new_score'] = float(scores[i])
        
        # Sort by new score (descending)
        sorted_passages = sorted(
            passages,
            key=lambda x: x['new_score'],
            reverse=True
        )
        
        # Return top-k
        return sorted_passages[:top_k]
    
    def batch_rank(
        self,
        questions: List[str],
        pseudo_answers: List[str],
        passages_list: List[List[Dict[str, Any]]],
        top_k: int = config.TOP_K_RERANK
    ) -> List[List[Dict[str, Any]]]:
        """
        Re-rank passages for multiple questions.
        
        Args:
            questions: List of question strings.
            pseudo_answers: List of hypothetical answer strings.
            passages_list: List of passage lists (one per question).
            top_k: Number of top passages to return per question.
            
        Returns:
            List of reranked passage lists.
        """
        all_reranked: List[List[Dict[str, Any]]] = []
        
        iterator = tqdm(
            zip(questions, pseudo_answers, passages_list),
            total=len(questions),
            desc="Reranking"
        )
        
        for question, pseudo_answer, passages in iterator:
            reranked = self.rank(question, pseudo_answer, passages, top_k=top_k)
            all_reranked.append(reranked)
        
        return all_reranked


if __name__ == "__main__":
    # Test the reranker with dummy data
    reranker = CrossEncoderReranker()
    
    test_question = "Who won the 2022 World Cup?"
    test_pseudo_answer = "Argentina"
    
    # Create dummy passages for testing
    dummy_passages = [
        {
            'id': '1',
            'text': 'Argentina won the 2022 FIFA World Cup in Qatar, defeating France in the final.',
            'score': 0.5
        },
        {
            'id': '2', 
            'text': 'The 2022 World Cup was held in Qatar from November to December.',
            'score': 0.6
        },
        {
            'id': '3',
            'text': 'Lionel Messi led Argentina to victory in the 2022 World Cup final.',
            'score': 0.4
        },
        {
            'id': '4',
            'text': 'The FIFA World Cup is an international football competition.',
            'score': 0.7
        },
        {
            'id': '5',
            'text': 'France reached the final of the 2022 World Cup but lost to Argentina.',
            'score': 0.45
        }
    ]
    
    print(f"\nTest Question: {test_question}")
    print(f"Pseudo Answer: {test_pseudo_answer}")
    print(f"\nOriginal ranking (by retrieval score):")
    for i, p in enumerate(sorted(dummy_passages, key=lambda x: x['score'], reverse=True), 1):
        print(f"  {i}. Score: {p['score']:.4f} - {p['text'][:50]}...")
    
    reranked = reranker.rank(test_question, test_pseudo_answer, dummy_passages, top_k=5)
    
    print(f"\nReranked results:")
    for i, p in enumerate(reranked, 1):
        print(f"  {i}. New Score: {p['new_score']:.4f} - {p['text'][:50]}...")
