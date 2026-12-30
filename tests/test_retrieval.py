import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).parents[1]))
from retrieval import BM25, fuse, per_query


def test_bm25_prefers_matching_document():
    s = BM25(["credit card fees", "weather in Delhi", "mortgage interest"]).score(["card fees"])
    assert s[0].argmax() == 0 and s[0][1] == 0


def test_metrics_by_hand():
    m = per_query([7, 3, 9], {3})
    assert m["mrr@10"] == 0.5 and m["recall@10"] == 1 and m["hit@5"] == 1
    assert m["ndcg@10"] == pytest.approx(0.6309, abs=1e-4)
    assert per_query([1, 2], {3})["ndcg@10"] == 0


def test_fusion_rewards_agreement():
    assert fuse([[[1, 2, 3]], [[2, 4, 1]]])[0][0] == 2
