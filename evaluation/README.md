# RAGAS evaluation

Run `python evaluation/run_eval.py` with valid OpenAI and Pinecone credentials. It evaluates 30 runbook-derived Q&A pairs using Faithfulness, Context Precision, and Context Recall. The baseline bypasses grading/rewriting (retrieve → generate); Self-RAG invokes the existing full graph and counts query rewrite events. Results are written to `evaluation/results.json` and this table. Scores are deliberately not fabricated or prefilled.

| Metric | Baseline | Self-RAG | Delta |
|---|---:|---:|---:|
| Faithfulness | Pending run | Pending run | Pending run |
| Context Precision | Pending run | Pending run | Pending run |
| Context Recall | Pending run | Pending run | Pending run |

The evaluation requires a populated Pinecone namespace. The `run_metadata.self_rag_rewrite_events` field records how many rewrite events were observed.
