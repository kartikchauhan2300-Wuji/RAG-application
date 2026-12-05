Agentic RAG: Research Paper Assistant (This is built on top of my other repository https://github.com/kartikchauhan2300-Wuji/Agentic-RAG-workflow-with-evals-and-results which was limited to local use, but with this i changed the local models to cloud ones, and deployed it.) 

An agentic RAG system that answers questions about a research paper and cites the page and section for every answer. It combines hybrid retrieval, reranking and an agent graph, comes with an evaluation set, and runs as a live demo.
Live demo: https://rag-application-ikrrsuflfmfmwg9qhcepg5.streamlit.app/
What it does
Answers questions about the indexed paper, with page and section citations
Retrieves with vector search + BM25 keyword search, merges them with reciprocal rank fusion (RRF), then reranks the candidates
Runs as an agent graph (LangGraph) that routes the question, retrieves, checks relevance and answers, and says so when the paper doesn't contain the answer
Exposes the same pipeline as a FastAPI service (/ask, /health) and as a Streamlit chat UI
Ships with evals so changes to the model, embedder or reranker can be measured, not guessed
**Architecture**
                     user question
                          |
                          v
                 +-----------------+
                 |  Agent graph    |   (LangGraph)
                 |                 |
                 |                 |
                 +--------+--------+
                          |
                          v
        +-----------------+-----------------+
        |                                   |
        v                                   v
  Vector search                         BM25 keyword
  (Chroma, nomic embeddings)            search
        |                                   |
        +-----------------+-----------------+
                          |
                          v
                Reciprocal rank fusion
                          |
                          v
                 Reranker (cross-encoder)
                          |
                          v
              Top passages above threshold
          (none left -> "not found in the paper")
                          |
                          v
                 Gemini generates answer
                          |
                          v
          Answer + sources (file, page, section)
          Stack: Python, LangGraph, LangChain, ChromaDB, rank-bm25, nomic-embed-text (ONNX via fastembed), a small ONNX cross-encoder reranker, Gemini (free tier) for generation, FastAPI, Streamlit, Docling for parsing the paper during ingestion.
Results
Local model vs hosted model

Local Qwen 7B through Ollama	(200secs cold time)	(20-25s warm time)
Gemini free tier (this demo)	(8-15 secs cold)	(sub 5 secs warm)

**Engineering decisions and trade-offs**

Moving from a local model to a hosted one. Generation moved from a local 7B model to the Gemini API's free tier. Cold-run latency dropped from minutes to seconds. The model is a config setting, so the project still runs fully locally with Ollama.

Embeddings: kept the same model. I considered switching to a smaller embedding model but kept nomic-embed-text, because a smaller vector size was a quality risk and the size saving was small. To run without an Ollama server on the host, the same model runs in-process as an ONNX model through fastembed. I checked it against the Ollama version before relying on it: same 768 dimensions, cosine similarity about 0.99 on a test query, and the same top-5 passages on 5 of 5 test questions. So the existing index was reused with no re-ingestion.

Reranker: replaced for deployment. The original reranker (bge-reranker-v2-m3 through sentence-transformers) needs torch and a lot of memory, which doesn't fit a free host. It was swapped for a small ONNX cross-encoder. Reranker scores sit on different scales, so the relevance threshold was recalibrated by measuring scores on answerable and unanswerable questions, and the choice was checked with the eval table above.

Hosting. Streamlit Community Cloud, because it's free, deploys from GitHub and fits a chat UI. The app runs the pipeline in-process, with no separate API server on the host. The finished Chroma index is committed to the repo, so the host doesn't run Docling or Ollama.

Cost. Total cost to run the demo: free tiers only, with no billing attached to the model key.

Protecting the free quota. Per-session question limit, a daily cap across all visitors, an LLM response cache, and friendly messages when the quota is exhausted.

**Limitations**
Indexes one paper in the demo, so it's a pipeline demonstration, not a general document assistant.
Free-tier limits: the demo may say "quota used up" at busy times. On the free Gemini tier, questions sent to the demo may be used by Google to improve its products, so don't enter anything sensitive.
The app sleeps when idle, and the first request after waking is slower.
The eval set is small, so differences between setups of a few points are not conclusive.
Answer text can vary slightly between runs, because the hosted model ignores the temperature setting.

Development note
Most of the code was written with AI assistance, i chose the architecture, the trade-offs, ran the evaluation tests and debugged the deployment, and can explain every component. 
What I'd do next
Index more papers and use the compare workflow across them
Add a stronger eval set with a human-checked answer key
Security testing of the deployed app (prompt injection through documents, quota abuse)
Thanku!



