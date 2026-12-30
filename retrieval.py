"""Compare keyword, embedding and hybrid retrieval on financial questions.

Data: FiQA from the BEIR benchmark (test questions with human relevance labels).
Run:  python retrieval.py            (all relevant passages plus random others, 6,000 total)
      python retrieval.py --size 0   (full corpus, about 57,000 passages, slow on a CPU)
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "fiqa"
SEED = 42


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.vec = CountVectorizer(stop_words="english")
        tf = self.vec.fit_transform(docs).astype(np.float64).tocoo()
        length = np.bincount(tf.row, tf.data, minlength=len(docs))
        df = np.bincount(tf.col, minlength=tf.shape[1])
        idf = np.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
        norm = k1 * (1 - b + b * length[tf.row] / length.mean())
        w = idf[tf.col] * tf.data * (k1 + 1) / (tf.data + norm)
        self.weights = sparse.csr_matrix((w, (tf.row, tf.col)), shape=tf.shape)

    def score(self, queries):
        q = self.vec.transform(queries)
        q.data[:] = 1
        return (q @ self.weights.T).toarray()


def embed(texts):
    from fastembed import TextEmbedding
    model = TextEmbedding("BAAI/bge-small-en-v1.5")
    # Similar lengths together means less wasted padding.
    order = np.argsort([len(t) for t in texts], kind="stable")
    v = np.empty((len(texts), 384), dtype=np.float32)
    for n, (i, e) in enumerate(zip(order, model.embed([texts[i] for i in order], batch_size=32)), 1):
        v[i] = e
        if n % 500 == 0:
            print(f"embedded {n}/{len(texts)}", flush=True)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def top(scores, k=100):
    return np.argsort(-scores, axis=1, kind="stable")[:, :k]


def fuse(rankings, k=60, depth=100):
    """Reciprocal rank fusion with the usual constant of 60 (not tuned here)."""
    out = []
    for lists in zip(*rankings):
        s = {}
        for ranked in lists:
            for pos, d in enumerate(ranked, 1):
                s[d] = s.get(d, 0) + 1 / (k + pos)
        out.append(sorted(s, key=lambda d: -s[d])[:depth])
    return out


def per_query(ranking, relevant, k=10):
    hits = [int(d in relevant) for d in ranking[:k]]
    dcg = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
    ideal = sum(1 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    rr = next((1 / (i + 1) for i, h in enumerate(hits) if h), 0.0)
    return {"hit@5": float(any(hits[:5])), f"recall@{k}": sum(hits) / len(relevant),
            f"mrr@{k}": rr, f"ndcg@{k}": dcg / ideal}


def load(size):
    qrels = {}
    with open(DATA / "qrels" / "test.tsv", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if int(row["score"]) > 0:
                qrels.setdefault(row["query-id"], set()).add(row["corpus-id"])
    read = lambda p: {d["_id"]: d["text"] for d in map(json.loads, open(p, encoding="utf-8"))}
    corpus, queries = read(DATA / "corpus.jsonl"), read(DATA / "queries.jsonl")
    ids = sorted(corpus)
    if size:
        keep = set().union(*qrels.values())
        others = [i for i in ids if i not in keep]
        rng = np.random.default_rng(SEED)
        ids = sorted(keep) + list(rng.choice(others, size - len(keep), replace=False))
    pos = {d: i for i, d in enumerate(ids)}
    qids = sorted(qrels)
    return ([corpus[i] for i in ids], [queries[q] for q in qids],
            [{pos[d] for d in qrels[q]} for q in qids])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=6000)
    size = ap.parse_args().size
    docs, queries, relevant = load(size)
    started = time.time()
    cache = ROOT / "data" / f"embeddings_{len(docs)}.npz"
    if cache.exists():
        z = np.load(cache); D, Q = z["D"], z["Q"]
    else:
        D, Q = embed(docs), embed(queries)
        np.savez(cache, D=D, Q=Q)
    kw, em = top(BM25(docs).score(queries)), top(Q @ D.T)
    runs = {"keyword (BM25)": kw, "embeddings": em, "hybrid": fuse([kw, em])}

    rows = {n: [per_query(list(r), rel) for r, rel in zip(run, relevant)] for n, run in runs.items()}
    out = {"passages": len(docs), "questions": len(queries), "results": {
        n: {m: round(float(np.mean([x[m] for x in rs])), 3) for m in rs[0]} for n, rs in rows.items()}}
    # Paired bootstrap: is each gap in nDCG bigger than chance across questions?
    nd = {n: np.array([x["ndcg@10"] for x in rs]) for n, rs in rows.items()}
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(queries), (2000, len(queries)))
    out["ndcg_gap_95ci"] = {
        f"{a} minus {b}": [round(float(v), 3) for v in np.percentile((nd[a] - nd[b])[idx].mean(1), [2.5, 97.5])]
        for a, b in (("embeddings", "keyword (BM25)"), ("hybrid", "keyword (BM25)"), ("hybrid", "embeddings"))}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"metrics_{len(docs)}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2)); print(f"{time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
