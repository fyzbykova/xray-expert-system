import numpy as np
from PIL import Image

from app.models.classifier import ChestXRayClassifier, PATHOLOGIES
from app.models.gradcam import GradCAMVisualizer
from app.recommender.preference_matrix import PreferenceMatrix
from app.recommender.distances import DistanceCalculator
from app.recommender.engine import RecommendationEngine
from app.report.generator import ReportGenerator
from app.storage.repository import StudyRepository

class StudyService:
    """Оркестратор: от загрузки изображения до сохранения результата."""

    def __init__(self, repository: StudyRepository | None = None):
        self.classifier = ChestXRayClassifier()
        self.gradcam = GradCAMVisualizer(self.classifier.get_model())
        self.pref_matrix = PreferenceMatrix()
        self.recommender = RecommendationEngine(threshold=0.1, top_k=5)
        self.reporter = ReportGenerator()
        self.repository = repository or StudyRepository()

        # Эталонные профили патологий (в реальной системе — из размеченной выборки).
        # Для демонстрации: у каждой патологии «свой» признак имеет высокий вес,
        # остальные — низкий. Это делает косинусное расстояние осмысленным:
        # минимальное расстояние будет у той патологии, чья вероятность выше.
        reference_profiles = {}
        for i, name in enumerate(PATHOLOGIES):
            profile = [0.1] * len(PATHOLOGIES)
            profile[i] = 0.9
            reference_profiles[name] = profile

        self.distances = DistanceCalculator(
            DistanceCalculator.build_reference_profiles(reference_profiles)
        )

    def process(self, image: Image.Image, target_class: int = 0) -> dict:
        probabilities = self.classifier.predict(image)
        self.pref_matrix.build(probabilities)
        preference_vector = self.pref_matrix.last_row()

        distance_matrix = self.distances.compute(preference_vector)
        hypotheses = self.recommender.recommend(distance_matrix, probabilities)

        recommendations = [f"дообследование по поводу: {h['pathology']}" for h in hypotheses[:3]]
        report = self.reporter.generate_report(hypotheses, recommendations)

        image_tensor = self.classifier.preprocess(image)
        cam_image = self.gradcam.generate(image_tensor, image, target_class)

        study_id = self.repository.save(
            probabilities=probabilities,
            distances=distance_matrix,
            hypotheses=hypotheses,
            report=report,
        )

        return {
            "study_id": study_id,
            "probabilities": probabilities,
            "hypotheses": hypotheses,
            "report": report,
            "cam_image": cam_image,
        }