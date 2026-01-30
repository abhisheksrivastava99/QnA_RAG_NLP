"""
Configuration module for the Hybrid Retrieval-Generation QA System.
Contains all constants and configuration values.
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# OpenAI Configuration
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL: str = "gpt-4o-mini"  # or "gpt-3.5-turbo"

# Pyserini Index Configuration
INDEX_NAME: str = "wikipedia-dpr-100w.dpr-single-nq"
ENCODER_NAME: str = "facebook/dpr-question_encoder-single-nq-base"

# Retrieval Configuration
TOP_K_RETRIEVAL: int = 100
TOP_K_RERANK: int = 5

# Reranker Model Configuration
RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Reader Model Configuration (for answer extraction)
READER_MODEL: str = "deepset/roberta-base-squad2"
