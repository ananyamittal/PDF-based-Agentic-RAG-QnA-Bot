# PDF-based-Agentic-RAG-QnA-Bot

A chatbot that answers questions from PDFs you upload. It uses an agent that decides when to search the documents, retrieves the most relevant passages, and answers from them.

## Features
- Upload one or more PDFs from the browser
- Agentic RAG: the LLM calls a retrieval tool when it needs context
- Conversation memory within a session
- Streamlit chat interface

## Tech Stack
- LangChain and LangGraph (agent, tools, memory)
- Groq (`openai/gpt-oss-20b`) as the LLM
- Google Gemini embeddings (`gemini-embedding-2`)
- In-memory vector store
- Streamlit

## How It Works
1. PDFs are loaded and split into chunks (1000 characters, 200 overlap)
2. Chunks are embedded and stored in a vector store
3. When you ask a question, the agent calls a retrieval tool that fetches the top 3 matching chunks
4. The LLM answers using those chunks

## Setup
1. Clone the repo and open the folder
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and add your own keys:
   ```
   GOOGLE_API_KEY=your_key_here
   GROQ_API_KEY=your_key_here
   ```

## Run
```
streamlit run 5_rag_agent.py
```
The app opens at http://localhost:8501

## Known Limitations
- The vector store is in memory, so documents must be re-uploaded after a restart
- Scanned (image-only) PDFs are not supported, since there is no OCR
- Answer quality depends on chunk size and retrieval settings

## Roadmap
- [ ] Show sources (file and page) with each answer
- [ ] Persistent vector store (Chroma or FAISS)
- [ ] Evaluation on a test set of questions
- [ ] Hybrid search or reranking
- [ ] Per-session memory and a reset button

## What I Learned
- How chunk size and overlap affect retrieval
- Building an agent that uses retrieval as a tool
- Keeping API keys out of GitHub (`.gitignore`, `.env.example`)
- Overwriting vs appending in a loop silently dropped retrieved chunks (a bug I found and fixed)
