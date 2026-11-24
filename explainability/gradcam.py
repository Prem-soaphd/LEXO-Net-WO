from pathlib import Path
import json
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from lexonet.config.settings import IMAGENET_MEAN, IMAGENET_STD
from torchvision import transforms
from lexonet.models.lexnet import LEXNet

def load_trained_model(weights, device, image_size=224):
    model = LEXNet(pretrained=False, image_size=image_size).to(device)
    state = torch.load(weights, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model

class GradCAM:
    def __init__(self, model, target_layer):
        self.model, self.activations, self.gradients = model, None, None
        self.fh = target_layer.register_forward_hook(self._save_activation)
        self.bh = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inputs, output):
        self.activations = output

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, input_tensor, target_class):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        logits[:, target_class].sum().backward()
        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        lo, hi = float(cam.min()), float(cam.max())
        cam = (cam - lo) / (hi - lo) if hi - lo > 1e-12 else np.zeros_like(cam)
        return cam.astype(np.float32), logits.detach()

    def close(self):
        self.fh.remove(); self.bh.remove()

def generate_gradcam(image_path, weights_path, output_dir, target_class="predicted",
                     alpha=0.40, image_size=224, target_layer="conv_block2"):
    image_path, out = Path(image_path), Path(output_dir)
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1.")
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_trained_model(weights_path, device, image_size)
    layer = dict(model.named_modules()).get(target_layer)
    if layer is None:
        raise ValueError(f"Unknown target layer: {target_layer}")
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)), transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    original = Image.open(image_path).convert("RGB")
    tensor = transform(original).unsqueeze(0).to(device)
    cam_engine = GradCAM(model, layer)
    try:
        with torch.no_grad():
            logits = model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0]
            predicted = int(probabilities.argmax().item())
        target = predicted if target_class == "predicted" else int(target_class)
        if target not in (0, 1):
            raise ValueError("target_class must be 'predicted', '0', or '1'.")
        heatmap, _ = cam_engine.generate(tensor, target)
    finally:
        cam_engine.close()

    stem = image_path.stem
    heat_u8 = np.uint8(np.clip(heatmap * 255, 0, 255))
    Image.fromarray(heat_u8).save(out / f"{stem}_gradcam_heatmap.png")
    np.save(out / f"{stem}_gradcam_heatmap.npy", heatmap)
    base = np.asarray(original.resize((image_size, image_size)), dtype=np.float32) / 255.0
    h = np.clip(heatmap, 0, 1)
    rgb = np.stack([np.clip(1.5-np.abs(4*h-3),0,1),
                    np.clip(1.5-np.abs(4*h-2),0,1),
                    np.clip(1.5-np.abs(4*h-1),0,1)], axis=-1)
    overlay = np.uint8(np.clip(((1-alpha*h[...,None])*base + alpha*h[...,None]*rgb)*255,0,255))
    Image.fromarray(overlay).save(out / f"{stem}_gradcam_overlay.png")
    metadata = {
        "input_image": str(image_path), "weights_file": str(weights_path),
        "architecture": "reconstructed MobileNetV3-Large LEX-Net",
        "target_layer": target_layer, "predicted_class_index": predicted,
        "target_class_index": target, "class_probabilities": probabilities.cpu().tolist(),
        "historical_heatmap": False
    }
    (out / f"{stem}_gradcam_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
