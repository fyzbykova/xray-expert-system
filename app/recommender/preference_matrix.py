import numpy as np
from scipy.sparse import csr_matrix

class PreferenceMatrix:
    """Матрица предпочтений «исследование × патология».

    В памяти — CSR (только ненулевые элементы).
    Для БД — COO-представление (список троек).
    """

    def __init__(self, threshold: float = 0.05):
        self.threshold = threshold
        self._rows: list[dict[str, float]] = []

    def build(self, probabilities: dict[str, float]) -> None:
        # Оставляем только значимые элементы (выше порога) — это и есть разреженность
        row = {k: v for k, v in probabilities.items() if v >= self.threshold}
        self._rows.append(row)

    def to_csr(self) -> csr_matrix:
        if not self._rows:
            return csr_matrix((0, 0))
        cols = sorted({k for row in self._rows for k in row})
        col_idx = {c: i for i, c in enumerate(cols)}
        data, indices, indptr = [], [], [0]
        for row in self._rows:
            for k, v in row.items():
                data.append(v)
                indices.append(col_idx[k])
            indptr.append(len(data))
        return csr_matrix((data, indices, indptr), shape=(len(self._rows), len(cols)))

    def to_coo(self) -> list[tuple[int, str, float]]:
        coo = []
        for i, row in enumerate(self._rows):
            for k, v in row.items():
                coo.append((i, k, v))
        return coo

    def last_row(self) -> dict[str, float]:
        return self._rows[-1] if self._rows else {}