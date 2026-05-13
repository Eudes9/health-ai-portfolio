# ============================================================
# predict.py — ResNet18 CIFAR-10 Inference
# ============================================================
# Usage :
#   python predict.py --image path/to/image.jpg
#   python predict.py --image path/to/image.jpg --show
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision.models as models
import matplotlib.pyplot as plt
import numpy as np
import argparse
import os
import sys
from PIL import Image

# ── Config ───────────────────────────────────────────────────
CLASSES = [
    'airplane', 'automobile', 'bird', 'cat',  'deer',
    'dog',      'frog',       'horse','ship',  'truck'
]

MEAN = (0.4914, 0.4822, 0.4465)
STD  = (0.2470, 0.2435, 0.2616)

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    'models', 'resnet18_best.pth'
)


# ── Modèle ───────────────────────────────────────────────────
def build_model():
    model    = models.resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(512, 10)
    )
    return model


def load_model(model_path=MODEL_PATH):
    if not os.path.exists(model_path):
        print(f"❌ Modèle non trouvé : {model_path}")
        print(f"   Télécharge resnet18_best.pth et")
        print(f"   place-le dans models/")
        sys.exit(1)

    model = build_model()
    model.load_state_dict(
        torch.load(model_path, map_location='cpu')
    )
    model.eval()
    print(f"✅ Modèle chargé : {model_path}")
    return model


# ── Transform ─────────────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])


# ── Prédiction ────────────────────────────────────────────────
def predict(model, image_path):
    """
    Prédit la classe d'une image

    Args :
        model      : modèle ResNet18 chargé
        image_path : chemin vers l'image

    Returns :
        pred_class : classe prédite (string)
        confidence : confiance (float 0-100)
        probs      : probabilités pour les 10 classes
        image      : image PIL originale
    """
    if not os.path.exists(image_path):
        print(f"❌ Image non trouvée : {image_path}")
        sys.exit(1)

    image  = Image.open(image_path).convert('RGB')
    tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        logits = model(tensor)
        probs  = F.softmax(logits, dim=1)
        pred   = probs.argmax().item()
        conf   = probs.max().item() * 100

    return CLASSES[pred], conf, probs.squeeze().numpy(), image


# ── Affichage ─────────────────────────────────────────────────
def show_results(image, pred_class, confidence, probs,
                 image_path):
    """
    Affiche l'image + barres de probabilité
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        f'ResNet18 CIFAR-10 — {os.path.basename(image_path)}',
        fontsize=13, fontweight='bold'
    )

    # Image
    axes[0].imshow(image)
    axes[0].set_title(
        f'Prédiction : {pred_class.upper()}\n'
        f'Confiance  : {confidence:.1f}%',
        fontsize=12, fontweight='bold', color='green'
    )
    axes[0].axis('off')

    # Barres de probabilité
    sorted_idx     = probs.argsort()[::-1]
    sorted_probs   = probs[sorted_idx]
    sorted_classes = [CLASSES[i] for i in sorted_idx]
    colors         = [
        'coral' if CLASSES[i] == pred_class
        else 'steelblue'
        for i in sorted_idx
    ]

    bars = axes[1].barh(
        sorted_classes, sorted_probs * 100,
        color=colors, edgecolor='black', linewidth=0.5
    )

    for bar, prob in zip(bars, sorted_probs):
        axes[1].text(
            bar.get_width() + 0.3,
            bar.get_y() + bar.get_height() / 2,
            f'{prob*100:.1f}%',
            va='center', fontsize=9, fontweight='bold'
        )

    axes[1].set_xlabel('Probabilité (%)')
    axes[1].set_title('Toutes les classes', fontsize=11)
    axes[1].set_xlim(0, 115)
    axes[1].grid(axis='x', alpha=0.3)
    axes[1].invert_yaxis()

    plt.tight_layout()

    # Sauvegarder
    output_path = f'prediction_{os.path.basename(image_path)}.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✅ Résultat sauvegardé : {output_path}")
    plt.show()


# ── Main ──────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description='ResNet18 CIFAR-10 Inference'
    )
    parser.add_argument(
        '--image', type=str, required=True,
        help='Chemin vers l\'image à classifier'
    )
    parser.add_argument(
        '--show', action='store_true',
        help='Afficher la visualisation'
    )
    parser.add_argument(
        '--model', type=str, default=MODEL_PATH,
        help='Chemin vers le modèle .pth'
    )
    args = parser.parse_args()

    # Charger modèle
    model = load_model(args.model)

    # Prédire
    pred_class, confidence, probs, image = predict(
        model, args.image
    )

    # Afficher résultats texte
    print(f"\n{'='*50}")
    print(f"  RÉSULTAT")
    print(f"{'='*50}")
    print(f"  Image      : {args.image}")
    print(f"  Prédiction : {pred_class.upper()}")
    print(f"  Confiance  : {confidence:.1f}%")
    print(f"\n  Top 5 :")
    for i in probs.argsort()[::-1][:5]:
        bar = '█' * int(probs[i] * 30)
        print(f"    {CLASSES[i]:<12} {bar} {probs[i]*100:.1f}%")
    print(f"{'='*50}")

    # Afficher visualisation
    if args.show:
        show_results(
            image, pred_class, confidence,
            probs, args.image
        )


if __name__ == '__main__':
    main()