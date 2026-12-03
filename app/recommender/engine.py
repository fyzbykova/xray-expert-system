class RecommendationEngine:
    """Ранжирование гипотез: top-k по расстоянию + порог уверенности."""

    def __init__(self, threshold: float = 0.1, top_k: int = 5):
        self.threshold = threshold
        self.top_k = top_k

    def recommend(self,
                  distances: dict[str, dict[str, float]],
                  probabilities: dict[str, float]) -> list[dict]:
        hypotheses = []
        for name, dist in distances.items():
            prob = probabilities.get(name, 0.0)
            if prob < self.threshold:
                continue
            hypotheses.append({
                "pathology": name,
                "probability": round(prob, 3),
                "cosine": round(dist["cosine"], 3),
                "euclidean": round(dist["euclidean"], 3),
                "confidence": round(1.0 - dist["cosine"], 3),
            })
        # Ранжирование по возрастанию косинусного расстояния
        hypotheses.sort(key=lambda h: h["cosine"])
        return hypotheses[:self.top_k]