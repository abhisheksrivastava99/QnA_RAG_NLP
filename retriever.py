"""
Dense Retrieval Module using Hugging Face Datasets + FAISS.
Implements DPR (Dense Passage Retrieval) for candidate generation.

This approach uses:
- Local CFA Finance Knowledge Base (JSON)
- FAISS for efficient similarity search
- DPR question encoder from Hugging Face Transformers
"""

import os
import json
from typing import List, Dict, Any, Optional
import numpy as np
from tqdm import tqdm

import config

# Path to the finance knowledge base
KNOWLEDGE_BASE_PATH = os.path.join(os.path.dirname(__file__), "finance_knowledge_base.json")


class DPRRetriever:
    """
    Dense Passage Retriever using Hugging Face Datasets and FAISS.
    
    Retrieves the top-k most relevant passages from Wikipedia
    for a given user question using dense vector similarity search.
    
    Attributes:
        dataset: Hugging Face dataset with Wikipedia passages and embeddings.
        model: DPR question encoder model.
        tokenizer: DPR question tokenizer.
    """
    
    def __init__(
        self, 
        dataset_name: str = "wiki_dpr",
        dataset_config: str = "psgs_w100.nq.exact",
        use_index: bool = True
    ) -> None:
        """
        Initialize the DPR Retriever with Wikipedia dataset and FAISS index.
        
        Args:
            dataset_name: Name of the Hugging Face dataset.
            dataset_config: Configuration of the dataset (with embeddings).
            use_index: Whether to use FAISS index for fast retrieval.
        """
        print("Initializing DPR Retriever (Hugging Face + FAISS)...")
        
        # Import here to avoid issues at module load
        from datasets import load_dataset
        from transformers import DPRQuestionEncoder, DPRQuestionEncoderTokenizer
        import torch
        
        self.device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        # Load the question encoder
        print(f"Loading question encoder: {config.ENCODER_NAME}")
        self.tokenizer = DPRQuestionEncoderTokenizer.from_pretrained(config.ENCODER_NAME)
        self.model = DPRQuestionEncoder.from_pretrained(config.ENCODER_NAME)
        self.model.to(self.device)
        self.model.eval()
        
        # Load the Wikipedia dataset with embeddings
        print(f"Loading dataset: {dataset_name} ({dataset_config})")
        print("This may take a while on first run as it downloads the dataset...")
        
        try:
            # Load the dataset with embeddings
            self.dataset = load_dataset(
                dataset_name, 
                dataset_config,
                split="train",
                trust_remote_code=True
            )
            
            # Add FAISS index for fast retrieval
            if use_index:
                print("Building FAISS index (this may take a few minutes)...")
                self.dataset.add_faiss_index(column="embeddings")
                print("FAISS index built successfully!")
            
            self.use_index = use_index
            print(f"Dataset loaded with {len(self.dataset)} passages")
            
        except Exception as e:
            print(f"Error loading dataset: {e}")
            print("Falling back to smaller demo dataset...")
            self._init_demo_dataset()
        
        print("DPR Retriever initialized successfully!")
    
    def _init_demo_dataset(self) -> None:
        """Initialize dataset from finance knowledge base or fall back to demo."""
        from datasets import Dataset
        import torch
        
        # Try to load finance knowledge base
        if os.path.exists(KNOWLEDGE_BASE_PATH):
            print(f"Loading finance knowledge base from {KNOWLEDGE_BASE_PATH}...")
            try:
                with open(KNOWLEDGE_BASE_PATH, 'r') as f:
                    kb_data = json.load(f)
                
                # Handle both list and dict formats
                if isinstance(kb_data, list):
                    passages = kb_data
                else:
                    passages = kb_data.get("passages", [])
                
                print(f"Found {len(passages)} passages in finance knowledge base")
                
                # Convert to format expected by retriever
                demo_passages = []
                for p in passages:
                    demo_passages.append({
                        "id": p.get("id", ""),
                        "title": p.get("title", ""),
                        "text": p.get("text", ""),
                        "topic": p.get("topic", ""),
                        "subtopic": p.get("subtopic", "")
                    })
                
            except Exception as e:
                print(f"Error loading finance KB: {e}")
                demo_passages = self._get_fallback_passages()
        else:
            print("Finance knowledge base not found, using fallback demo passages...")
            demo_passages = self._get_fallback_passages()
        
        # Generate embeddings for passages
        print("Generating embeddings for passages...")
        embeddings = []
        for passage in tqdm(demo_passages, desc="Encoding passages"):
            emb = self._encode_passage(passage["text"])
            embeddings.append(emb)
        
        # Create dataset
        for i, passage in enumerate(demo_passages):
            passage["embeddings"] = embeddings[i]
        
        self.dataset = Dataset.from_list(demo_passages)
        self.dataset.add_faiss_index(column="embeddings")
        self.use_index = True
        print(f"Dataset created with {len(self.dataset)} passages")
    
    def _get_fallback_passages(self) -> List[Dict[str, Any]]:
        """Return fallback demo passages if finance KB is unavailable."""
        return [
            {"id": "1", "title": "2022 FIFA World Cup", "text": "Argentina won the 2022 FIFA World Cup in Qatar, defeating France in the final. The match ended 3-3 after extra time, with Argentina winning 4-2 on penalties. Lionel Messi was named the best player of the tournament.", "topic": "Sports", "subtopic": "Football"},
            {"id": "2", "title": "2022 FIFA World Cup", "text": "The 2022 FIFA World Cup was the 22nd FIFA World Cup, held in Qatar from 20 November to 18 December 2022. It was the first World Cup held in the Arab world and Muslim world.", "topic": "Sports", "subtopic": "Football"},
            {"id": "3", "title": "Lionel Messi", "text": "Lionel Messi led Argentina to victory in the 2022 World Cup final against France. At 35 years old, Messi finally achieved his lifelong dream of winning the World Cup.", "topic": "Sports", "subtopic": "Football"},
            {"id": "4", "title": "Kylian Mbappé", "text": "Kylian Mbappé of France scored a hat-trick in the 2022 World Cup final, becoming the second player to do so after Geoff Hurst in 1966.", "topic": "Sports", "subtopic": "Football"},
            {"id": "5", "title": "Canberra", "text": "Canberra is the capital city of Australia. Founded following the federation of the colonies of Australia as the seat of government for the new nation.", "topic": "Geography", "subtopic": "Cities"},
        ]
    
    def _encode_passage(self, text: str) -> np.ndarray:
        """Encode a passage using the question encoder (for demo dataset)."""
        import torch
        
        inputs = self.tokenizer(
            text,
            max_length=256,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            embedding = outputs.pooler_output.cpu().numpy()[0]
        
        return embedding.astype(np.float32)
    
    def _encode_question(self, question: str) -> np.ndarray:
        """Encode a question using the DPR question encoder."""
        import torch
        
        inputs = self.tokenizer(
            question,
            max_length=64,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            embedding = outputs.pooler_output.cpu().numpy()[0]
        
        return embedding.astype(np.float32)
    
    def retrieve(self, question: str, k: int = config.TOP_K_RETRIEVAL) -> List[Dict[str, Any]]:
        """
        Retrieve the top-k most relevant passages for a given question.
        
        Args:
            question: The user's question string.
            k: Number of passages to retrieve (default: 100).
            
        Returns:
            List of dictionaries containing passage information:
            - 'id': Document ID
            - 'text': Passage text
            - 'title': Passage title
            - 'score': Similarity score
            
        Example:
            >>> retriever = DPRRetriever()
            >>> results = retriever.retrieve("Who won the 2022 World Cup?")
            >>> print(results[0]['text'])
        """
        # Encode the question
        question_embedding = self._encode_question(question)
        
        # Search using FAISS index
        scores, retrieved_examples = self.dataset.get_nearest_examples(
            "embeddings", 
            question_embedding, 
            k=min(k, len(self.dataset))
        )
        
        # Format results
        results: List[Dict[str, Any]] = []
        
        for i in range(len(scores)):
            results.append({
                'id': str(retrieved_examples['id'][i]) if 'id' in retrieved_examples else str(i),
                'title': retrieved_examples.get('title', [''])[i] if 'title' in retrieved_examples else '',
                'text': retrieved_examples['text'][i],
                'score': float(scores[i])
            })
        
        return results
    
    def batch_retrieve(
        self, 
        questions: List[str], 
        k: int = config.TOP_K_RETRIEVAL,
        show_progress: bool = True
    ) -> List[List[Dict[str, Any]]]:
        """
        Retrieve passages for multiple questions.
        
        Args:
            questions: List of question strings.
            k: Number of passages to retrieve per question.
            show_progress: Whether to show progress bar.
            
        Returns:
            List of result lists, one per question.
        """
        all_results: List[List[Dict[str, Any]]] = []
        
        iterator = tqdm(questions, desc="Retrieving") if show_progress else questions
        
        for question in iterator:
            results = self.retrieve(question, k=k)
            all_results.append(results)
        
        return all_results


if __name__ == "__main__":
    # Test the retriever
    print("Testing DPR Retriever with Hugging Face + FAISS\n")
    
    retriever = DPRRetriever()
    
    test_questions = [
        "Who won the 2022 World Cup?",
        "What is the capital of Australia?",
        "Who wrote Romeo and Juliet?"
    ]
    
    for question in test_questions:
        print(f"\n{'='*60}")
        print(f"Question: {question}")
        print('='*60)
        
        results = retriever.retrieve(question, k=3)
        
        print(f"\nTop 3 Retrieved Passages:")
        for i, result in enumerate(results, 1):
            print(f"\n--- Passage {i} (Score: {result['score']:.4f}) ---")
            if result.get('title'):
                print(f"Title: {result['title']}")
            print(f"Text: {result['text'][:200]}...")
