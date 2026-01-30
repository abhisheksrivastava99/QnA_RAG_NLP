# Project Requirements: Hybrid Retrieval-Generation QA System

## 1. Project Overview
We are building an **Open-Domain Question Answering (ODQA)** system for a university NLP coursework. The system implements a **"Retrieve-then-Rerank"** architecture augmented by **LLM-generated hypothetical answers**. 

The goal is to answer fact-based questions (e.g., "Who won the 2022 World Cup?") by retrieving evidence from Wikipedia, refining the search using an LLM's intuition, and reranking the results to extract the correct answer.

---

## 2. Technical Architecture
The system consists of four sequential stages (branches):

### **Branch 1: Dense Retrieval (Candidate Generation)**
- **Objective:** Retrieve the top-100 most relevant passages from Wikipedia for a given user question.
- **Tool:** `Pyserini` (specifically `FaissSearcher`).
- **Data Source:** Pre-built Wikipedia DPR index (`wikipedia-dpr-nq-100w`).
- **Input:** User Question (String).
- **Output:** List of 100 Passage objects (ID, Text, Score).

### **Branch 2: Query Augmentation (LLM)**
- **Objective:** Generate a "Hypothetical Answer" or "Pseudo-Label" to guide the reranker.
- **Tool:** `OpenAI API` (`gpt-4o-mini` or `gpt-3.5-turbo`).
- **Logic:** Ask the LLM to predict a short, concise answer or keywords for the question.
- **Input:** User Question.
- **Output:** Predicted Answer String (e.g., "Argentina national football team").

### **Branch 3: Reranking (The Core Scorer)**
- **Objective:** Re-score the 100 retrieved passages based on their similarity to the **Augmented Query** (Question + Hypothetical Answer).
- **Tool:** `sentence-transformers` (Hugging Face).
- **Model:** A pre-trained Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
- **Method:** 
  - Construct pairs: `[Question + Pseudo_Answer, Passage]`.
  - Predict relevance scores (0 to 1).
  - Sort passages by this new score.
- **Input:** Question, Pseudo-Answer, 100 Passages.
- **Output:** Top-5 Reranked Passages.

### **Branch 4: Answer Extraction (Reader)**
- **Objective:** Extract the final short answer string from the top-ranked passage.
- **Tool:** `transformers` Pipeline (`deepset/roberta-base-squad2`) OR OpenAI API.
- **Input:** Top-1 Passage, Question.
- **Output:** Final Answer String.

---

## 3. Tech Stack & Environment
- **Language:** Python 3.9+
- **OS:** Linux/WSL2 (Preferred) or macOS.
- **Libraries:**
  - `pyserini` (Retrieval)
  - `faiss-cpu` or `faiss-gpu` (Vector Search)
  - `sentence-transformers` (Reranking)
  - `openai` (Augmentation)
  - `torch` (Deep Learning Backend)
  - `numpy`, `pandas`, `tqdm` (Utilities)

---

## 4. Implementation Steps (For Copilot)

### **Step 1: Setup & Configuration**
Create a `config.py` to hold constants.
- `OPENAI_API_KEY`: Load from environment variables.
- `INDEX_NAME`: `'wikipedia-dpr-nq-100w.dpr-single-nq'`
- `ENCODER_NAME`: `'facebook/dpr-question_encoder-single-nq-base'`

### **Step 2: Implement Retrieval Module (`retriever.py`)**
- Create a class `DPRRetriever`.
- In `__init__`: Initialize `FaissSearcher` with the pre-built index.
- Method `retrieve(question, k=100)`:
  - Perform search.
  - Return a list of dictionaries: `{'id': docid, 'text': raw_text, 'score': initial_score}`.
  - *Note:* Access raw text via `searcher.doc(docid).raw()`.

### **Step 3: Implement Augmentation Module (`generator.py`)**
- Create a function `generate_hypothetical_answer(question)`.
- Use OpenAI ChatCompletion.
- **System Prompt:** "You are a helpful assistant. Provide a concise, factual answer to the user's question. If uncertain, provide key entities. Do not explain."
- Return the content string.

### **Step 4: Implement Reranker Module (`reranker.py`)**
- Create a class `CrossEncoderReranker`.
- In `__init__`: Load `CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')`.
- Method `rank(question, pseudo_answer, passages)`:
  - Formulate query: `combined_query = f"{question} {pseudo_answer}"`
  - Create pairs: `[[combined_query, p['text']] for p in passages]`
  - Predict scores.
  - Update passage dictionaries with `'new_score'`.
  - Return sorted list (descending order).

### **Step 5: Main Execution Pipeline (`main.py`)**
- Define a list of test questions (e.g., ["Who won the 2022 World Cup?", "What is the capital of Australia?"]).
- Loop through questions:
  1. Call `DPRRetriever`.
  2. Call `generate_hypothetical_answer`.
  3. Call `CrossEncoderReranker`.
  4. Print:
     - Original Top-1 Passage (from DPR).
     - New Top-1 Passage (after Reranking).
     - The Hypothetical Answer used.

---

## 5. Coding Constraints & Best Practices
- **Type Hinting:** Use Python type hints (e.g., `def func(q: str) -> List[dict]:`) for all functions.
- **Error Handling:** Wrap OpenAI calls in try/except blocks to handle API limits.
- **Progress Bars:** Use `tqdm` for long-running retrieval or scoring loops.
- **Documentation:** Add docstrings to classes and methods explaining input/output.
- **Efficiency:** Load models (Searcher, CrossEncoder) **once** globally or in `__init__`, not inside the query loop.

---

## 6. Deliverables
1. `requirements.txt` containing dependencies.
2. `main.py` script that runs the end-to-end pipeline on sample questions.
3. Modular Python files (`retriever.py`, `generator.py`, `reranker.py`).
