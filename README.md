# Hybrid Retrieval-Generation QA System for CFA Level 1

A sophisticated Question Answering system that combines Dense Passage Retrieval (DPR), Query Augmentation with LLMs, Cross-Encoder Reranking, and Extractive Reading to answer CFA Level 1 multiple-choice questions.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.128-green.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow.svg)

---

## 📋 Table of Contents

- [Architecture Overview](#-architecture-overview)
- [System Components](#-system-components)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [API Endpoints](#-api-endpoints)
- [Testing with Swagger UI](#-testing-with-swagger-ui)
- [Testing with Postman](#-testing-with-postman)
- [Knowledge Base](#-knowledge-base)
- [Project Structure](#-project-structure)

---

## 🏗 Architecture Overview

The system implements a **4-stage hybrid pipeline** that combines retrieval and generation approaches for optimal question answering:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        USER QUESTION (MCQ)                                   │
│   "What is the primary purpose of diversification?"                          │
│   A) Maximize returns  B) Reduce unsystematic risk  C) Increase systematic  │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                     STAGE 1: DENSE RETRIEVAL (DPR)                          │
│  ┌─────────────────┐    ┌──────────────────┐    ┌─────────────────────┐     │
│  │ Question Encoder│───▶│   FAISS Index    │───▶│ Top-K Candidates    │     │
│  │ (BERT-based)    │    │ (Vector Search)  │    │ (20 passages)       │     │
│  └─────────────────┘    └──────────────────┘    └─────────────────────┘     │
│                                                                              │
│  Model: facebook/dpr-question_encoder-single-nq-base                        │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                  STAGE 2: QUERY AUGMENTATION (LLM)                          │
│  ┌─────────────────┐    ┌──────────────────┐    ┌─────────────────────┐     │
│  │ Original Query  │───▶│   OpenAI GPT     │───▶│ Hypothetical Answer │     │
│  │ + MCQ Options   │    │   (gpt-4o-mini)  │    │ "B) Reduce unsys..."│     │
│  └─────────────────┘    └──────────────────┘    └─────────────────────┘     │
│                                                                              │
│  Purpose: Generate pseudo-answer to improve reranking context               │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                  STAGE 3: RERANKING (Cross-Encoder)                         │
│  ┌─────────────────┐    ┌──────────────────┐    ┌─────────────────────┐     │
│  │ Query + Pseudo  │───▶│  Cross-Encoder   │───▶│ Reranked Passages   │     │
│  │ + Candidates    │    │  (MS-MARCO)      │    │ (Top-5 by score)    │     │
│  └─────────────────┘    └──────────────────┘    └─────────────────────┘     │
│                                                                              │
│  Model: cross-encoder/ms-marco-MiniLM-L-6-v2                                │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                  STAGE 4: ANSWER EXTRACTION (Reader)                        │
│  ┌─────────────────┐    ┌──────────────────┐    ┌─────────────────────┐     │
│  │ Question +      │───▶│  RoBERTa Reader  │───▶│ Extracted Answer    │     │
│  │ Top Passage     │    │  (SQuAD2 tuned)  │    │ + Confidence Score  │     │
│  └─────────────────┘    └──────────────────┘    └─────────────────────┘     │
│                                                                              │
│  Model: deepset/roberta-base-squad2                                         │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           FINAL ANSWER                                       │
│                                                                              │
│   Selected: B) Reduce unsystematic risk                                     │
│   Confidence: 99.02%                                                        │
│   Supporting Evidence: "Diversification reduces unsystematic (company-      │
│   specific) risk but cannot eliminate systematic (market) risk..."          │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🔧 System Components

### 1. Dense Passage Retriever (`retriever.py`)

| Component | Description |
|-----------|-------------|
| **Model** | `facebook/dpr-question_encoder-single-nq-base` |
| **Index** | FAISS (Facebook AI Similarity Search) |
| **Function** | Encodes questions into dense vectors and retrieves semantically similar passages |
| **Output** | Top-K candidate passages (default: 20) |

```python
# How it works
question_embedding = encoder.encode("What is WACC?")
similar_passages = faiss_index.search(question_embedding, k=20)
```

### 2. Query Augmentation Generator (`generator.py`)

| Component | Description |
|-----------|-------------|
| **Model** | OpenAI GPT (gpt-4o-mini) |
| **Function** | Generates a hypothetical answer to augment the query |
| **Purpose** | Improves reranking by providing additional semantic context |

```python
# How it works
hypothetical_answer = openai.generate(
    prompt="Answer concisely: What is the primary purpose of diversification?"
)
# Output: "B) Reduce unsystematic risk"
```

### 3. Cross-Encoder Reranker (`reranker.py`)

| Component | Description |
|-----------|-------------|
| **Model** | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| **Function** | Re-scores passages using deep cross-attention |
| **Input** | Question + Hypothetical Answer + Candidate Passages |
| **Output** | Passages reranked by relevance score |

```python
# How it works
augmented_query = question + " " + hypothetical_answer
scores = cross_encoder.predict([(augmented_query, passage) for passage in candidates])
reranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
```

### 4. Answer Extractor (`reader.py`)

| Component | Description |
|-----------|-------------|
| **Model** | `deepset/roberta-base-squad2` |
| **Function** | Extractive QA - finds answer span within passage |
| **Output** | Answer text + confidence score |

```python
# How it works
result = reader.extract_answer(
    question="What is the Sharpe Ratio formula?",
    context="The Sharpe Ratio = (Portfolio Return - Risk-Free Rate) / Standard Deviation..."
)
# Output: {"answer": "(Portfolio Return - Risk-Free Rate) / Standard Deviation", "score": 0.95}
```

### 5. Knowledge Base (`finance_knowledge_base.json`)

| Attribute | Description |
|-----------|-------------|
| **Size** | 60 curated passages |
| **Topics** | 10 CFA Level 1 topics |
| **Format** | JSON with id, title, text, topic, subtopic, level |

**Topics Covered:**
- Ethics & Professional Standards
- Quantitative Methods
- Economics
- Financial Reporting & Analysis
- Corporate Finance
- Equity Investments
- Fixed Income
- Derivatives
- Alternative Investments
- Portfolio Management

---

## 💻 Installation

### Prerequisites

- Python 3.9+
- OpenAI API Key

### Setup

```bash
# 1. Clone/navigate to project
cd /path/to/RAGNLP

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up environment variables
cp .env.example .env
# Edit .env and add your OpenAI API key:
# OPENAI_API_KEY=sk-your-key-here
```

---

## 🚀 Quick Start

### Start the API Server

```bash
source venv/bin/activate
python api.py
```

You should see:
```
Starting CFA QA API server...
API docs available at: http://localhost:8000/docs
Postman/API testing at: http://localhost:8000
INFO:     Uvicorn running on http://0.0.0.0:8000
```

### Test with curl

```bash
# Health check
curl http://localhost:8000/health

# Answer an MCQ
curl -X POST http://localhost:8000/mcq \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the primary purpose of diversification?",
    "options": [
      "A) Maximize returns",
      "B) Reduce unsystematic risk",
      "C) Increase systematic risk",
      "D) Eliminate all portfolio risk"
    ]
  }'
```

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | API information |
| `GET` | `/health` | Health check & model status |
| `GET` | `/topics` | List knowledge base topics |
| `GET` | `/docs` | **Swagger UI** (interactive docs) |
| `POST` | `/ask` | Answer a simple question |
| `POST` | `/mcq` | Answer a multiple-choice question |
| `POST` | `/mcq/validate` | Answer MCQ & validate against correct answer |
| `POST` | `/mcq/batch` | Batch MCQ testing with accuracy score |

---

## 🧪 Testing with Swagger UI

Swagger UI provides an interactive web interface to test all API endpoints directly in your browser.

### Step 1: Open Swagger UI

After starting the server, open your browser and navigate to:

```
http://localhost:8000/docs
```

You will see an interactive API documentation page with all endpoints listed.

### Step 2: Test the MCQ Endpoint

1. **Expand** the `POST /mcq` endpoint by clicking on it
2. **Click** the "Try it out" button (top right of the expanded section)
3. **Replace** the example JSON in the Request body with your MCQ:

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

4. **Click** the blue "Execute" button
5. **Scroll down** to view the response:

```json
{
  "question": "What is the primary purpose of diversification?",
  "options": [...],
  "selected_answer": "B) Reduce unsystematic risk",
  "selected_option_letter": "B",
  "confidence": 0.134,
  "reasoning": "B) Reduce unsystematic risk",
  "supporting_passage": "Diversification is an investment strategy that reduces portfolio risk..."
}
```

### Step 3: Test MCQ Validation

1. **Expand** the `POST /mcq/validate` endpoint
2. **Click** "Try it out"
3. **Enter** an MCQ with the correct answer:

```json
{
  "question": "Who developed Modern Portfolio Theory?",
  "options": [
    "A) Warren Buffett",
    "B) Harry Markowitz",
    "C) Eugene Fama",
    "D) William Sharpe"
  ],
  "correct_answer": "B"
}
```

4. **Click** "Execute"
5. **Check** if the system got it right:

```json
{
  "question": "Who developed Modern Portfolio Theory?",
  "selected_answer": "B) Harry Markowitz",
  "correct_answer": "B) Harry Markowitz",
  "is_correct": true,
  "confidence": 0.99,
  "explanation": "LLM reasoning: B) Harry Markowitz..."
}
```

### Step 4: Batch Testing

Test multiple MCQs at once with the `/mcq/batch` endpoint:

```json
[
  {
    "question": "What does EBITDA stand for?",
    "options": [
      "A) Earnings Before Income",
      "B) Earnings Before Interest, Taxes, Depreciation, and Amortization",
      "C) Equity Before Interest",
      "D) Earnings By Income Tax"
    ],
    "correct_answer": "B"
  },
  {
    "question": "What type of yield curve signals a recession?",
    "options": [
      "A) Normal",
      "B) Flat",
      "C) Inverted",
      "D) Steep"
    ],
    "correct_answer": "C"
  }
]
```

**Response:**
```json
{
  "total_questions": 2,
  "correct_answers": 2,
  "accuracy": 1.0,
  "results": [...]
}
```

---

## 📮 Testing with Postman

### Setup

1. Open Postman
2. Create a new request
3. Set the URL to `http://localhost:8000/mcq`
4. Set method to `POST`
5. Go to **Headers** tab and add: `Content-Type: application/json`
6. Go to **Body** → **raw** → select **JSON** from dropdown

### Example Request

```json
{
  "question": "What is the formula for WACC?",
  "options": [
    "A) WACC = E/V × Re + D/V × Rd",
    "B) WACC = (E/V × Re) + (D/V × Rd × (1-Tc))",
    "C) WACC = Net Income / Total Assets",
    "D) WACC = EBIT / Interest Expense"
  ]
}
```

### Example Response

```json
{
  "question": "What is the formula for WACC?",
  "options": [...],
  "selected_answer": "B) WACC = (E/V × Re) + (D/V × Rd × (1-Tc))",
  "selected_option_letter": "B",
  "confidence": 0.44,
  "reasoning": "B) WACC = (E/V × Re) + (D/V × Rd × (1-Tc))",
  "supporting_passage": "Weighted Average Cost of Capital (WACC) represents a firm's overall cost of capital..."
}
```

---

## 📚 Knowledge Base

The system uses a curated knowledge base of 60 CFA Level 1 passages:

| Topic | Passages | Example Concepts |
|-------|----------|------------------|
| Corporate Finance | 7 | NPV, IRR, WACC, Capital Structure |
| Portfolio Management | 9 | CAPM, Sharpe Ratio, MPT, Beta |
| Fixed Income | 6 | Bond Valuation, Duration, YTM |
| Financial Reporting | 8 | Balance Sheet, ROE, EBITDA |
| Quantitative Methods | 7 | TVM, Standard Deviation, Statistics |
| Economics | 6 | GDP, Monetary Policy, Exchange Rates |
| Equity Investments | 5 | P/E Ratio, DDM, Market Cap |
| Derivatives | 5 | Options, Futures, Swaps |
| Alternative Investments | 4 | Hedge Funds, Private Equity, REITs |
| Ethics | 3 | Code of Ethics, Fiduciary Duty, GIPS |

---

## 📁 Project Structure

```
RAGNLP/
├── api.py                      # FastAPI application (REST API)
├── main.py                     # CLI pipeline runner
├── retriever.py                # DPR dense retrieval module
├── generator.py                # OpenAI query augmentation
├── reranker.py                 # Cross-encoder reranking
├── reader.py                   # RoBERTa answer extraction
├── config.py                   # Configuration constants
├── finance_knowledge_base.json # CFA Level 1 passages (60 entries)
├── requirements.txt            # Python dependencies
├── .env                        # Environment variables (API keys)
├── .env.example                # Example environment file
├── README.md                   # This documentation
└── venv/                       # Virtual environment
```

---

## 🎯 Sample MCQs to Test

Copy these into Swagger UI or Postman for testing:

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
  },
  {
    "question": "What does a beta greater than 1 indicate?",
    "options": ["A) Lower volatility than market", "B) Higher volatility than market", "C) No correlation with market", "D) Negative correlation"],
    "correct_answer": "B"
  },
  {
    "question": "What type of yield curve signals a recession?",
    "options": ["A) Normal", "B) Flat", "C) Inverted", "D) Steep"],
    "correct_answer": "C"
  },
  {
    "question": "What does EBITDA stand for?",
    "options": ["A) Earnings Before Income", "B) Earnings Before Interest, Taxes, Depreciation, and Amortization", "C) Equity Before Interest", "D) Earnings By Income Tax"],
    "correct_answer": "B"
  }
]
```

---

## 📊 Performance

Based on testing with CFA Level 1 MCQs:

| Question Type | Accuracy | Example |
|---------------|----------|---------|
| Factual (Who/What) | ~95% | "Who developed MPT?" |
| Formula-based | ~85% | "What is the WACC formula?" |
| Conceptual | ~80% | "What does beta > 1 indicate?" |
| Definitions | ~90% | "What does EBITDA stand for?" |

---

## 🛠 Technologies Used

| Technology | Purpose |
|------------|---------|
| **FastAPI** | Modern async Python web framework |
| **HuggingFace Transformers** | Pre-trained NLP models |
| **FAISS** | Efficient vector similarity search |
| **OpenAI API** | GPT for query augmentation |
| **PyTorch** | Deep learning backend |
| **Pydantic** | Data validation |
| **Uvicorn** | ASGI server |

---

## 📝 License

This project is for educational purposes as part of NLP coursework.

---

## 👤 Author

Abhishek - NLP Course Project

---

## 🙏 Acknowledgments

- CFA Institute for the curriculum content structure
- HuggingFace for pre-trained models
- OpenAI for GPT API
- Facebook AI Research for DPR and FAISS
