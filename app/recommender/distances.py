import numpy as np
from scipy.spatial.distance import cosine, euclidean

class DistanceCalculator:
    """Косинусное и евклидово расстояния до эталонных профилей патологий."""

    def __init__(self, reference_profiles: dict[str, np.ndarray]):
        self.reference_profiles = reference_profiles

    def compute(self, preference_vector: dict[str, float]) -> dict[str, dict[str, float]]:
        # Вектор приводим к общему пространству признаков
        names = sorted(self.reference_profiles.keys())
        vec = np.array([preference_vector.get(n, 0.0) for n in names])
        result = {}
        for name in names:
            ref = self.reference_profiles[name]
            # Защита от нулевых векторов
            if np.linalg.norm(vec) == 0 or np.linalg.norm(ref) == 0:
                cos = 1.0
                euc = float(np.linalg.norm(vec - ref))
            else:
                cos = float(cosine(vec, ref))
                euc = float(euclidean(vec, ref))
            result[name] = {"cosine": cos, "euclidean": euc}
        return result

    @staticmethod
    def build_reference_profiles(profiles: dict[str, list[float]]) -> dict[str, np.ndarray]:
        return {k: np.array(v) for k, v in profiles.items()}