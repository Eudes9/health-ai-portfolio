# ============================================================
# predict.py — RSNA Pneumonia Detection
# ============================================================
# Usage :
#   python predict.py --image radio.dcm
#   python predict.py --image radio.png --show
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision.models as models
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import argparse
import os
import cv2
from PIL import Image

# ── Config ───────────────────────────────────────────────────
MEAN  = 0.4850
STD   = 0.0903
SIZE  = 224

RISK_LEVELS = {
    (0.00, 0.20) : ('🟢 FAIBLE',   'Pas de pneumonie détectée'),
    (0.20, 0.35) : ('🟡 MODÉRÉ',   'Anomalie possible - Surveillance'),
    (0.35, 0.60) : ('🟠 ÉLEVÉ',    'Pneumonie probable - Consultation rapide'),
    (0.60, 1.00) : ('🔴 CRITIQUE', 'Pneumonie très probable - Urgence'),
}

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    'models', 'efficientnet_best_v2.pth'
)


# ── Charger modèle ───────────────────────────────────────────
def load_model(model_path=MODEL_PATH):
    model = models.efficientnet_b0(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(1280, 1)
    )
    model.load_state_dict(
        torch.load(model_path,
                   map_location='cpu',
                   weights_only=False)
    )
    model.eval()
    return model


# ── Charger image ────────────────────────────────────────────
def load_image(image_path):
    ext = os.path.splitext(image_path)[1].lower()

    if ext == '.dcm':
        import pydicom
        dcm = pydicom.dcmread(image_path)
        img = dcm.pixel_array.astype(np.float32)
    else:
        img = np.array(
            Image.open(image_path).convert('L'),
            dtype=np.float32
        )

    img = img / (img.max() + 1e-8)
    img = np.clip(img, 0, 1)
    img = cv2.resize(img, (SIZE, SIZE))
    return img


# ── Prétraiter ───────────────────────────────────────────────
def preprocess(img_raw):
    img_3ch = np.stack(
        [img_raw, img_raw, img_raw], axis=2
    )
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[MEAN, MEAN, MEAN],
            std =[STD,  STD,  STD]
        )
    ])
    return transform(img_3ch).unsqueeze(0)


# ── Grad-CAM ─────────────────────────────────────────────────
class GradCAM:
    def __init__(self, model):
        self.model       = model
        self.activations = None
        self.gradients   = None
        model.features[-1].register_forward_hook(
            lambda m, i, o: setattr(
                self, 'activations', o.detach()
            )
        )
        model.features[-1].register_full_backward_hook(
            lambda m, gi, go: setattr(
                self, 'gradients', go[0].detach()
            )
        )

    def generate(self, tensor):
        output = self.model(tensor)
        prob   = torch.sigmoid(output).item()
        self.model.zero_grad()
        output.backward()
        weights = self.gradients.mean(
            dim=(2, 3), keepdim=True
        )
        cam = F.relu(
            (weights * self.activations).sum(
                dim=1, keepdim=True
            )
        )
        cam = F.interpolate(
            cam, size=(SIZE, SIZE),
            mode='bilinear',
            align_corners=False
        )
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (
            cam.max() - cam.min() + 1e-8
        )
        return cam, prob


# ── Stratification du risque ─────────────────────────────────
def get_risk_level(prob):
    for (low, high), (level, msg) in \
            RISK_LEVELS.items():
        if low <= prob < high:
            return level, msg
    return '🔴 CRITIQUE', 'Pneumonie très probable'


# ── Affichage ────────────────────────────────────────────────
def show_results(img_raw, cam, prob,
                 image_path):
    risk_level, risk_msg = get_risk_level(prob)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(
        f'RSNA Pneumonia Detection\n'
        f'Probabilité : {prob*100:.1f}%  │  '
        f'Risque : {risk_level}',
        fontsize=13, fontweight='bold'
    )

    # Image originale
    axes[0].imshow(img_raw, cmap='gray')
    axes[0].set_title('Radio originale',
                       fontsize=11)
    axes[0].axis('off')

    # Heatmap Grad-CAM
    axes[1].imshow(cam, cmap='jet',
                   vmin=0, vmax=1)
    axes[1].set_title('Grad-CAM\n(zone d\'attention)',
                       fontsize=11)
    axes[1].axis('off')

    # Overlay
    axes[2].imshow(img_raw, cmap='gray')
    axes[2].imshow(cam, cmap='jet',
                   alpha=0.4, vmin=0, vmax=1)
    axes[2].set_title(
        f'{risk_level}\n{risk_msg}',
        fontsize=10,
        color='red' if prob >= 0.35 else 'green'
    )
    axes[2].axis('off')

    plt.tight_layout()

    output_path = f'result_{os.path.basename(image_path)}.png'
    plt.savefig(output_path, dpi=150,
                bbox_inches='tight')
    print(f"✅ Résultat sauvegardé : {output_path}")
    plt.show()


# ── Main ─────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description='RSNA Pneumonia Detection'
    )
    parser.add_argument(
        '--image', type=str, required=True,
        help='Chemin vers la radio (.dcm ou .png)'
    )
    parser.add_argument(
        '--show', action='store_true',
        help='Afficher la visualisation'
    )
    parser.add_argument(
        '--model', type=str,
        default=MODEL_PATH,
        help='Chemin vers le modèle .pth'
    )
    args = parser.parse_args()

    # Charger
    model   = load_model(args.model)
    gradcam = GradCAM(model)

    # Prédire
    img_raw = load_image(args.image)
    tensor  = preprocess(img_raw)
    tensor.requires_grad_(True)

    cam, prob = gradcam.generate(tensor)
    risk_level, risk_msg = get_risk_level(prob)

    # Afficher résultats
    print(f"\n{'='*50}")
    print(f"  RSNA PNEUMONIA DETECTION")
    print(f"{'='*50}")
    print(f"  Image       : {args.image}")
    print(f"  Probabilité : {prob*100:.1f}%")
    print(f"  Risque      : {risk_level}")
    print(f"  Message     : {risk_msg}")
    print(f"{'='*50}\n")

    if args.show:
        show_results(
            img_raw, cam, prob, args.image
        )


if __name__ == '__main__':
    main()