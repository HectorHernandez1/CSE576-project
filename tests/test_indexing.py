import numpy as np

from mmrqr.index.indexing import build_bm25, build_flat_index, save_bm25, save_dense
from mmrqr.index.retrieval import BM25Retriever, DenseRetriever


def test_dense_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(50, 16)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    ids = [f"d{i}" for i in range(50)]
    save_dense(tmp_path, build_flat_index(emb), ids)
    run = DenseRetriever(tmp_path).search(["q0", "q1"], emb[[7, 21]], k=5)
    assert list(run) == ["q0", "q1"]
    assert max(run["q0"], key=run["q0"].get) == "d7"
    assert max(run["q1"], key=run["q1"].get) == "d21"
    assert len(run["q0"]) == 5


def test_bm25_roundtrip(tmp_path):
    docs = [
        "Kirchhoff's current law states the sum of currents at a node is zero",
        "Photosynthesis converts light energy into chemical energy in plants",
        "A thermodynamic cycle on a pV diagram of an ideal gas",
    ]
    ids = ["kirchhoff", "photo", "thermo"]
    save_bm25(tmp_path, build_bm25(docs), ids)
    run = BM25Retriever(tmp_path).search(["q"], ["ideal gas pV diagram"], k=3)
    assert max(run["q"], key=run["q"].get) == "thermo"
