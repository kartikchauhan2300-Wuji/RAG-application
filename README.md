# Agentic RAG: Research Paper Assistant

An agentic RAG system that answers questions about a research paper and cites the page and section for each answer. It combines hybrid retrieval, reranking and an agent graph, comes with an evaluation set, and runs as a live demo.

**[Try the live demo](https://rag-application-ikrrsuflfmfmwg9qhcepg5.streamlit.app/)** (the app sleeps when idle, so give it a minute or two to wake up)

Things to ask it:

- What are the core components of RAG?
- What is Modular RAG?
- Compare the difference between LangChain and LangGraph

This builds on my [local-only version](https://github.com/kartikchauhan2300-Wuji/Agentic-RAG-workflow-with-evals-and-results). Here I swapped the local models for hosted ones and deployed it.

## What it does

- Answers questions about the indexed paper (arXiv 2501.09136), with page and section citations
- Retrieves with vector search and BM25 keyword search, merges them with reciprocal rank fusion (RRF), then reranks the candidates
- Runs as a LangGraph agent that routes the question, retrieves, checks relevance and answers, and is designed to say so when the paper doesn't contain the answer
- Exposes the same pipeline as a FastAPI service (`/ask`, `/health`) and a Streamlit chat UI

## Architecture

```text
                     user question
                          |
                          v
                Agent graph (LangGraph)
                          |
        +-----------------+-----------------+
        |                                   |
        v                                   v
  Vector search                        BM25 keyword
  (Chroma, nomic embeddings)           search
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
         (none left -> "Answer not found in the indexed papers")
                          |
                          v
                Gemini generates answer
                          |
                          v
         Answer + sources (file, page, section)
```

**Stack:** Python, LangGraph, LangChain, ChromaDB, rank-bm25, nomic-embed-text (ONNX via fastembed), an ONNX cross-encoder reranker, Gemini (free tier), FastAPI, Streamlit, and Docling for parsing the paper during ingestion.

## Evaluation

The test set has 20 questions: 15 the paper can answer and 5 it can't. A "hit" means an expected page appears in the retrieved passages.

### Retrieval (15 answerable questions)

| Stage | Questions with a hit | Hit rate |
|---|---|---|
| Vector search only | 9 / 15 | 60% |
| BM25 only | 14 / 15 | 93% |
| Merged (RRF) | 14 / 15 | 93% |
| After reranking | 14 / 15 | 93% |
| After the relevance threshold (what the agent sees) | 12 / 15 | 80% |

- Mean reciprocal rank of the final list is 0.65.
- All 5 out-of-scope questions returned no passages.
- The threshold costs two hits, and BM25 alone currently finds more expected pages than the final list.

Source: [`retrieval_threshold_0.2_20261231_0007.csv`](eval_results/retrieval_threshold_0.2_20261231_0007.csv), run with the deployed reranker.

### End to end

All 20 questions completed.

| Measure | Result |
|---|---|
| Routed to the expected path | 19 / 20 |
| Out-of-scope questions correctly refused | 5 / 5 |
| Answerable questions that got an answer | 13 / 15 |
| Answerable questions that cited an expected page | 8 / 15 |

These answers have not been manually graded, and an answer is not necessarily a correct one: some dataset questions get a list of every dataset on the page instead of the one asked about. Results vary between runs.

Source: [`graph_20261231_0028.csv`](eval_results/graph_20261231_0028.csv)

### Response time: local vs hosted model

| Model | Cold | Warm (cached) |
|---|---|---|
| Qwen 7B through Ollama (local) | about 200 s | 20-25 s |
| Gemini free tier (this demo) | 8-15 s | under 5 s |

## Engineering decisions and trade-offs

**Local model to hosted model.** Generation moved from a local 7B model to the Gemini free tier, which cut cold-run time from minutes to seconds. The model is a config setting, so the project can still run fully locally with Ollama.

**Kept the same embedding model.** A smaller model was a quality risk for a small size saving. To run without an Ollama server on the host, nomic-embed-text runs in-process through fastembed. Before relying on it, I checked it against the Ollama version: same 768 dimensions, cosine similarity of about 0.99 on a test query, and the same top 5 passages on 5 of 5 test questions. The existing index was reused without re-ingestion.

**Replaced the reranker for deployment.** `bge-reranker-v2-m3` needs torch and too much memory for a free host, so I swapped in a small ONNX cross-encoder. Reranker scores sit on different scales, so I recalibrated the relevance threshold using answerable and unanswerable questions.

**Hosting.** Streamlit Community Cloud is free, deploys from GitHub and suits a chat UI. The pipeline runs in-process, and the Chroma index is committed to the repo, so the host needs neither Docling nor Ollama.

**Protecting the free quota.** A per-session question limit, a daily cap across visitors, an LLM response cache and friendly messages when the quota runs out. The demo runs on free tiers only.

## Limitations

- The demo indexes one paper, so it shows the pipeline and is not a general document assistant.
- The agent still refuses some questions the paper can answer, and extraction of single facts is weak.
- The eval set is small, so differences of a few points are not conclusive.
- The demo may say "quota used up" at busy times.
- On the Gemini free tier, Google may use questions to improve its products, so don't enter anything sensitive.
- Answers can vary slightly between runs, because the hosted model ignores the temperature setting.

## Development note

Most of the code was written with AI assistance. I chose the architecture and trade-offs, ran the evaluations, debugged the deployment, and can explain every component.

## What I'd do next

- Grade the answers against a human-checked key and fix single-fact extraction
- Index more papers and use the compare workflow across them
- Security test the deployed app (prompt injection through documents, quota abuse)

Thank you for taking the time to read this!
