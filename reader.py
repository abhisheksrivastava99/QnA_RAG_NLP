"""
Answer Extraction Module (Reader).
Extracts the final answer from the top-ranked passage using extractive QA.
"""

from typing import Dict, Any, Optional
from transformers import pipeline

import config


class AnswerExtractor:
    """
    Extractive Question Answering Reader.
    
    Extracts the final short answer from the top-ranked passage
    using a pre-trained QA model.
    
    Attributes:
        qa_pipeline: Hugging Face QA pipeline for answer extraction.
    """
    
    def __init__(self, model_name: str = config.READER_MODEL) -> None:
        """
        Initialize the Answer Extractor.
        
        Args:
            model_name: Name of the QA model to load.
        """
        print(f"Loading Reader model: {model_name}")
        self.qa_pipeline = pipeline(
            "question-answering",
            model=model_name,
            tokenizer=model_name
        )
        print("Answer Extractor initialized successfully!")
    
    def extract_answer(
        self,
        question: str,
        passage: str,
        max_answer_length: int = 50
    ) -> Dict[str, Any]:
        """
        Extract the answer from a passage given a question.
        
        Args:
            question: The user's question.
            passage: The context passage containing the answer.
            max_answer_length: Maximum length of extracted answer.
            
        Returns:
            Dictionary containing:
            - 'answer': The extracted answer string
            - 'score': Confidence score (0-1)
            - 'start': Start character position in passage
            - 'end': End character position in passage
            
        Example:
            >>> extractor = AnswerExtractor()
            >>> result = extractor.extract_answer(
            ...     question="Who won the 2022 World Cup?",
            ...     passage="Argentina won the 2022 FIFA World Cup..."
            ... )
            >>> print(result['answer'])
            "Argentina"
        """
        if not passage.strip():
            return {
                'answer': '',
                'score': 0.0,
                'start': 0,
                'end': 0
            }
        
        try:
            result = self.qa_pipeline(
                question=question,
                context=passage,
                max_answer_len=max_answer_length
            )
            
            return {
                'answer': result['answer'],
                'score': float(result['score']),
                'start': result['start'],
                'end': result['end']
            }
        
        except Exception as e:
            print(f"Error extracting answer: {e}")
            return {
                'answer': '',
                'score': 0.0,
                'start': 0,
                'end': 0
            }
    
    def extract_from_passages(
        self,
        question: str,
        passages: list[Dict[str, Any]],
        top_k: int = 1
    ) -> list[Dict[str, Any]]:
        """
        Extract answers from multiple passages and return the best ones.
        
        Args:
            question: The user's question.
            passages: List of passage dictionaries with 'text' key.
            top_k: Number of top answers to return.
            
        Returns:
            List of answer dictionaries, sorted by score.
        """
        all_answers = []
        
        for passage in passages:
            result = self.extract_answer(question, passage.get('text', ''))
            result['passage_id'] = passage.get('id', '')
            result['passage_text'] = passage.get('text', '')[:200]
            all_answers.append(result)
        
        # Sort by score and return top-k
        sorted_answers = sorted(
            all_answers,
            key=lambda x: x['score'],
            reverse=True
        )
        
        return sorted_answers[:top_k]


if __name__ == "__main__":
    # Test the reader
    extractor = AnswerExtractor()
    
    test_question = "Who won the 2022 World Cup?"
    test_passage = """
    Argentina won the 2022 FIFA World Cup in Qatar, defeating France in the final.
    The match ended 3-3 after extra time, with Argentina winning 4-2 on penalties.
    Lionel Messi was named the best player of the tournament.
    """
    
    print(f"\nTest Question: {test_question}")
    print(f"Test Passage: {test_passage[:100]}...")
    
    result = extractor.extract_answer(test_question, test_passage)
    
    print(f"\nExtracted Answer: {result['answer']}")
    print(f"Confidence Score: {result['score']:.4f}")
