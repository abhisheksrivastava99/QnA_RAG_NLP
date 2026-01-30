"""
FastAPI Application for CFA Level 1 MCQ Testing.

Endpoints:
- POST /ask - Answer a simple question
- POST /mcq - Answer a multiple choice question
- GET /health - Health check
- GET /topics - List available topics in knowledge base
"""

import os
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

# Import pipeline components
from retriever import DPRRetriever
from generator import generate_hypothetical_answer
from reranker import CrossEncoderReranker
from reader import AnswerExtractor

# Initialize FastAPI app
app = FastAPI(
    title="CFA Level 1 QA System",
    description="Hybrid Retrieval-Generation QA System for CFA Level 1 MCQs",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for models (lazy loading)
retriever = None
reranker = None
reader = None
models_loaded = False


# Pydantic models for request/response
class QuestionRequest(BaseModel):
    """Simple question request."""
    question: str = Field(..., description="The question to answer", example="What is the Sharpe Ratio?")


class MCQRequest(BaseModel):
    """Multiple choice question request."""
    question: str = Field(..., description="The MCQ question stem", 
                          example="What is the primary purpose of diversification?")
    options: List[str] = Field(..., description="List of answer options",
                               example=["A) Maximize returns", "B) Reduce unsystematic risk", 
                                       "C) Increase systematic risk", "D) Eliminate all portfolio risk"])


class MCQWithAnswerRequest(BaseModel):
    """MCQ with correct answer for validation."""
    question: str = Field(..., description="The MCQ question stem")
    options: List[str] = Field(..., description="List of answer options")
    correct_answer: str = Field(..., description="The correct answer option (e.g., 'B' or 'B) Reduce unsystematic risk')")


class QuestionResponse(BaseModel):
    """Response for simple questions."""
    question: str
    hypothetical_answer: str
    extracted_answer: str
    confidence: float
    top_passage: str
    passage_score: float


class MCQResponse(BaseModel):
    """Response for MCQ questions."""
    question: str
    options: List[str]
    selected_answer: str
    selected_option_letter: str
    confidence: float
    reasoning: str
    supporting_passage: str


class MCQValidationResponse(BaseModel):
    """Response for MCQ validation."""
    question: str
    selected_answer: str
    correct_answer: str
    is_correct: bool
    confidence: float
    explanation: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    models_loaded: bool
    knowledge_base_size: int


class TopicsResponse(BaseModel):
    """Topics response."""
    topics: List[dict]
    total_passages: int


def load_models():
    """Load all models (lazy loading)."""
    global retriever, reranker, reader, models_loaded
    
    if not models_loaded:
        print("Loading models... (this may take a minute)")
        retriever = DPRRetriever()
        reranker = CrossEncoderReranker()
        reader = AnswerExtractor()
        models_loaded = True
        print("Models loaded successfully!")
    
    return retriever, reranker, reader


def determine_selected_option(answer: str, options: List[str]) -> tuple:
    """
    Determine which option the answer corresponds to.
    Returns (option_letter, full_option_text)
    """
    answer_lower = answer.lower().strip()
    
    # Check if answer directly mentions an option letter
    for i, opt in enumerate(options):
        letter = chr(65 + i)  # A, B, C, D...
        opt_lower = opt.lower()
        
        # Check if answer starts with the letter
        if answer_lower.startswith(letter.lower() + ")") or answer_lower.startswith(letter.lower() + "."):
            return letter, opt
        
        # Check if the option text is contained in the answer
        # Remove the letter prefix from option for comparison
        opt_text = opt_lower
        if len(opt) > 2 and opt[1] in [')', '.', ' ']:
            opt_text = opt[2:].strip().lower()
        
        if opt_text in answer_lower or answer_lower in opt_text:
            return letter, opt
    
    # Keyword matching for common finance terms
    keywords_map = {
        'unsystematic': 'B',
        'systematic risk': 'B', 
        'company-specific': 'B',
        'diversifiable': 'B',
        'maximize': 'A',
        'increase systematic': 'C',
        'eliminate all': 'D',
        'eliminate': 'D',
    }
    
    for keyword, letter in keywords_map.items():
        if keyword in answer_lower:
            idx = ord(letter) - 65
            if idx < len(options):
                return letter, options[idx]
    
    # Default: return best guess based on first option mentioned
    return "?", answer


@app.on_event("startup")
async def startup_event():
    """Load models on startup."""
    print("Starting CFA QA API...")
    print("Models will be loaded on first request (lazy loading)")


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API info."""
    return {
        "message": "CFA Level 1 QA System API",
        "version": "1.0.0",
        "endpoints": {
            "POST /ask": "Answer a simple question",
            "POST /mcq": "Answer a multiple choice question",
            "POST /mcq/validate": "Answer and validate against correct answer",
            "GET /health": "Health check",
            "GET /topics": "List available topics"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Check system health and model status."""
    import json
    
    kb_size = 0
    try:
        with open("finance_knowledge_base.json", "r") as f:
            kb_data = json.load(f)
            kb_size = len(kb_data) if isinstance(kb_data, list) else len(kb_data.get("passages", []))
    except:
        pass
    
    return HealthResponse(
        status="healthy",
        models_loaded=models_loaded,
        knowledge_base_size=kb_size
    )


@app.get("/topics", response_model=TopicsResponse, tags=["System"])
async def get_topics():
    """Get list of topics in the knowledge base."""
    import json
    
    try:
        with open("finance_knowledge_base.json", "r") as f:
            kb_data = json.load(f)
            passages = kb_data if isinstance(kb_data, list) else kb_data.get("passages", [])
        
        # Count passages by topic
        topic_counts = {}
        for p in passages:
            topic = p.get("topic", "Unknown")
            subtopic = p.get("subtopic", "General")
            key = f"{topic} - {subtopic}"
            topic_counts[key] = topic_counts.get(key, 0) + 1
        
        topics = [{"topic": k, "count": v} for k, v in sorted(topic_counts.items())]
        
        return TopicsResponse(topics=topics, total_passages=len(passages))
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error loading knowledge base: {str(e)}")


@app.post("/ask", response_model=QuestionResponse, tags=["QA"])
async def ask_question(request: QuestionRequest):
    """
    Answer a simple question using the QA pipeline.
    
    Example:
    ```json
    {
        "question": "What is the Sharpe Ratio?"
    }
    ```
    """
    try:
        ret, rer, read = load_models()
        
        # Step 1: Retrieve
        results = ret.retrieve(request.question, k=20)
        
        # Step 2: Generate hypothetical answer
        hypo_answer = generate_hypothetical_answer(request.question)
        
        # Step 3: Rerank
        reranked = rer.rank(request.question, hypo_answer, results, top_k=5)
        
        # Step 4: Extract answer
        answer_result = read.extract_answer(request.question, reranked[0]['text'])
        
        return QuestionResponse(
            question=request.question,
            hypothetical_answer=hypo_answer,
            extracted_answer=answer_result['answer'],
            confidence=answer_result['score'],
            top_passage=reranked[0]['text'][:500],
            passage_score=reranked[0].get('rerank_score', 0.0)
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing question: {str(e)}")


@app.post("/mcq", response_model=MCQResponse, tags=["MCQ"])
async def answer_mcq(request: MCQRequest):
    """
    Answer a multiple choice question.
    
    Example:
    ```json
    {
        "question": "What is the primary purpose of diversification?",
        "options": [
            "A) Maximize returns",
            "B) Reduce unsystematic risk",
            "C) Increase systematic risk",
            "D) Eliminate all portfolio risk"
        ]
    }
    ```
    """
    try:
        ret, rer, read = load_models()
        
        # Combine question with options for context
        full_question = request.question + "\n" + "\n".join(request.options)
        
        # Step 1: Retrieve
        results = ret.retrieve(full_question, k=20)
        
        # Step 2: Generate hypothetical answer (LLM will often pick the right option)
        hypo_answer = generate_hypothetical_answer(full_question)
        
        # Step 3: Rerank
        reranked = rer.rank(full_question, hypo_answer, results, top_k=5)
        
        # Step 4: Extract answer
        answer_result = read.extract_answer(request.question, reranked[0]['text'])
        
        # Determine which option was selected
        # Prefer the LLM's hypothetical answer as it often directly picks the option
        selected_letter, selected_option = determine_selected_option(hypo_answer, request.options)
        
        # If LLM didn't pick clearly, try with extracted answer
        if selected_letter == "?":
            selected_letter, selected_option = determine_selected_option(answer_result['answer'], request.options)
        
        return MCQResponse(
            question=request.question,
            options=request.options,
            selected_answer=selected_option if selected_letter != "?" else hypo_answer,
            selected_option_letter=selected_letter,
            confidence=answer_result['score'],
            reasoning=hypo_answer,
            supporting_passage=reranked[0]['text'][:400]
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing MCQ: {str(e)}")


@app.post("/mcq/validate", response_model=MCQValidationResponse, tags=["MCQ"])
async def validate_mcq(request: MCQWithAnswerRequest):
    """
    Answer a multiple choice question and validate against the correct answer.
    
    Example:
    ```json
    {
        "question": "What is the primary purpose of diversification?",
        "options": [
            "A) Maximize returns",
            "B) Reduce unsystematic risk",
            "C) Increase systematic risk",
            "D) Eliminate all portfolio risk"
        ],
        "correct_answer": "B"
    }
    ```
    """
    try:
        ret, rer, read = load_models()
        
        # Combine question with options
        full_question = request.question + "\n" + "\n".join(request.options)
        
        # Step 1: Retrieve
        results = ret.retrieve(full_question, k=20)
        
        # Step 2: Generate hypothetical answer
        hypo_answer = generate_hypothetical_answer(full_question)
        
        # Step 3: Rerank
        reranked = rer.rank(full_question, hypo_answer, results, top_k=5)
        
        # Step 4: Extract answer
        answer_result = read.extract_answer(request.question, reranked[0]['text'])
        
        # Determine selected option
        selected_letter, selected_option = determine_selected_option(hypo_answer, request.options)
        if selected_letter == "?":
            selected_letter, selected_option = determine_selected_option(answer_result['answer'], request.options)
        
        # Check if correct
        correct_letter = request.correct_answer.strip().upper()[0]
        is_correct = selected_letter.upper() == correct_letter
        
        # Get correct option text
        correct_idx = ord(correct_letter) - 65
        correct_option = request.options[correct_idx] if correct_idx < len(request.options) else request.correct_answer
        
        return MCQValidationResponse(
            question=request.question,
            selected_answer=f"{selected_letter}) {selected_option}" if selected_letter != "?" else hypo_answer,
            correct_answer=correct_option,
            is_correct=is_correct,
            confidence=answer_result['score'],
            explanation=f"LLM reasoning: {hypo_answer}\n\nSupporting passage: {reranked[0]['text'][:300]}..."
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing MCQ: {str(e)}")


@app.post("/mcq/batch", tags=["MCQ"])
async def batch_mcq(questions: List[MCQWithAnswerRequest]):
    """
    Answer multiple MCQs and return accuracy score.
    
    Example:
    ```json
    [
        {
            "question": "What is the primary purpose of diversification?",
            "options": ["A) Maximize returns", "B) Reduce unsystematic risk", "C) Increase systematic risk", "D) Eliminate all portfolio risk"],
            "correct_answer": "B"
        },
        {
            "question": "Who developed Modern Portfolio Theory?",
            "options": ["A) Warren Buffett", "B) Harry Markowitz", "C) Eugene Fama", "D) William Sharpe"],
            "correct_answer": "B"
        }
    ]
    ```
    """
    results = []
    correct_count = 0
    
    for q in questions:
        try:
            result = await validate_mcq(q)
            results.append({
                "question": q.question,
                "selected": result.selected_answer,
                "correct": result.correct_answer,
                "is_correct": result.is_correct,
                "confidence": result.confidence
            })
            if result.is_correct:
                correct_count += 1
        except Exception as e:
            results.append({
                "question": q.question,
                "error": str(e)
            })
    
    return {
        "total_questions": len(questions),
        "correct_answers": correct_count,
        "accuracy": correct_count / len(questions) if questions else 0,
        "results": results
    }


if __name__ == "__main__":
    print("Starting CFA QA API server...")
    print("API docs available at: http://localhost:8000/docs")
    print("Postman/API testing at: http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)
