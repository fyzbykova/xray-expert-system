import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# 14 диагностических категорий ChestX-ray14
PATHOLOGIES = [
    "Ателектаз", "Кардиомегалия", "Плевральный выпот", "Инфильтрация",
    "Массовое образование", "Узел", "Пневмония", "Пневмоторакс",
    "Консолидация", "Отёк", "Эмфизема", "Фиброз",
    "Утолщение плевры", "Грыжа",
]

class ChestXRayClassifier:
    """Обёртка над предобученной DenseNet-121 (ImageNet, без дообучения на рентгене)."""

    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        # Заменяем классификатор на 14 выходов (для структуры; веса случайные)
        in_features = self.model.classifier.in_features
        self.model.classifier = nn.Linear(in_features, len(PATHOLOGIES))
        self.model.eval().to(self.device)

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        return self.transform(image).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def predict(self, image: Image.Image) -> dict[str, float]:
        tensor = self.preprocess(image)
        logits = self.model(tensor)
        probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()
        return {name: float(p) for name, p in zip(PATHOLOGIES, probs)}

    def get_model(self):
        return self.model

    def get_transform(self):
        return self.transform