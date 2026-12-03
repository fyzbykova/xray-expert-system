import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

class GradCAMVisualizer:
    """Построение тепловой карты Grad-CAM для выбранного класса."""

    def __init__(self, model, device: str | None = None):
        self.model = model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # Целевой слой для DenseNet-121
        self.target_layer = [model.features.norm5]
        self.cam = GradCAM(model=model, target_layers=self.target_layer)

    def generate(self, image_tensor: torch.Tensor, image: Image.Image,
                 target_class: int = 0) -> np.ndarray:
        targets = [lambda output: output[target_class]]
        grayscale_cam = self.cam(input_tensor=image_tensor, targets=targets)[0]
        

        rgb_img = np.array(image.convert("RGB").resize((224, 224))) / 255.0
        visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
        return visualization