# models/clip_encoder.py
import torch
import open_clip
from PIL import Image
import os

class CLIPEncoder:
    def __init__(self, model_name='ViT-B-32'):
        self.device = 'cpu'
        model_path = "models/CLIP-ViT-B-32-laion2B-s34B-b79K/open_clip_pytorch_model.bin"
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"请将 open_clip_pytorch_model.bin 放入 {model_path}")

        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained=model_path
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.to(self.device).eval()

    def encode_image(self, image_path):
        image = Image.open(image_path).convert("RGB")
        return self._encode_image_pil(image)

    def encode_image_from_pil(self, image):
        if not isinstance(image, Image.Image):
            raise TypeError("输入必须是 PIL.Image.Image")
        return self._encode_image_pil(image)

    def _encode_image_pil(self, image):
        image_input = self.preprocess(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            features = self.model.encode_image(image_input)
        return features.cpu().numpy().flatten()

    def encode_text(self, text):
        text_input = self.tokenizer([text]).to(self.device)
        with torch.no_grad():
            features = self.model.encode_text(text_input)
        return features.cpu().numpy().flatten()