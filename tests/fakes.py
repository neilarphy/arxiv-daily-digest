import numpy as np

VOCAB = ["recommend", "retrieval", "vision", "robot", "graph"]


class BagOfWords:
    name = "fake/bow"

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts):
        self.calls += len(texts)
        return np.array([[t.lower().count(w) + 0.01 for w in VOCAB] for t in texts], dtype=float)
