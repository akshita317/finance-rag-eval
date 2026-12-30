# Finance RAG retrieval evaluation

A RAG system can only answer well if it finds the right passages first. This project measures that step
on 648 real financial questions with human relevance labels (FiQA, from the BEIR benchmark).

## Results (6,000 passages)

| Method | Right passage in top 5 | Recall@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|
| Keyword (BM25) | 59.9% | 0.474 | 0.473 | 0.398 |
| **Embeddings** (bge-small) | **77.9%** | **0.652** | **0.658** | **0.576** |
| Hybrid (rank fusion) | 73.0% | 0.613 | 0.598 | 0.526 |

- Embeddings beat keyword search by 0.153 to 0.205 nDCG (95% interval, paired bootstrap over questions).
- **Hybrid search was worse than embeddings alone** (by 0.031 to 0.070). Equal weighting lets the
  weaker keyword ranking pull good results down. Combining methods is not automatically better, so measure it.

## Limits

- The 6,000 passages are every relevant passage plus random others. The full corpus has about 57,000, so
  scores there would be lower. `--size 0` runs it.
- The fusion constant is the usual 60 and was not tuned. A weighted version might do better.
- This tests retrieval only, not the answers an LLM would write from it.

## Run

Unzip [FiQA](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip) into `data/`, then:

```
pip install -r requirements.txt
pytest
python retrieval.py
```

Embedding took about 20 minutes on a busy laptop CPU. The vectors are cached after the first run.
