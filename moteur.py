#!/usr/bin/env python3
"""Moteur d'inference — prototype IA paludisme (Phase 7).

DenseNet121 fige (Phase 4, meilleur des trois modeles), seuil 0,5,
probabilites BRUTES (Phase 6 : la temperature de calibration ne transferait
pas au test, on ne l'applique pas).

Grad-CAM : cartes BRUTES, affichees en echelle absolue commune
(VMAX_GRADCAM, mesure en Phase 6 : max global 0,695 sur les 20 images
officielles). Jamais de renormalisation carte par carte — regle posee
par l'utilisateur le 2026-12-16.

Prototype de recherche uniquement — pas un dispositif medical.
"""
import os

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models

MOYENNES = np.array([0.485, 0.456, 0.406], dtype=np.float32)
ECARTS = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SEUIL = 0.5
HESITATION = (0.40, 0.60)
VMAX_GRADCAM = 0.70

DOSSIER = os.path.dirname(os.path.abspath(__file__))


def charger_modele():
    """Charge DenseNet121 + poids Phase 4 (state_dict, weights_only)."""
    modele = models.densenet121(weights=None)
    modele.classifier = nn.Linear(modele.classifier.in_features, 2)
    etat = torch.load(os.path.join(DOSSIER, "densenet121_meilleur.pt"),
                      map_location="cpu", weights_only=True)
    modele.load_state_dict(etat)
    modele.eval()
    for p in modele.parameters():
        p.requires_grad = True  # gradients pour le Grad-CAM, aucun entrainement
    return modele


def _vers_tenseur(image_pil):
    im = image_pil.convert("RGB").resize((224, 224), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32) / 255.0
    t = torch.from_numpy(
        np.ascontiguousarray(((a - MOYENNES) / ECARTS).transpose(2, 0, 1))
    ).unsqueeze(0)
    return im, t


def analyser(modele, image_pil):
    """Classe une cellule isolee et calcule son Grad-CAM (classe parasitee).

    Retourne un dict : image224 (np), proba, cam (np brute 224x224),
    cam_max, chaleur_dans_cellule (part de la chaleur sur la cellule,
    definie seulement si le fond noir de segmentation est present).
    """
    im, t = _vers_tenseur(image_pil)
    couche = modele.features[-2]  # dernier bloc dense (features[-1] = norme, ReLU en place)
    stockage = {}

    def crochet(module, entree, sortie):
        sortie.retain_grad()
        stockage["act"] = sortie

    crochet_handle = couche.register_forward_hook(crochet)
    logits = modele(t)
    proba = float(torch.softmax(logits.float(), dim=1)[0, 1].detach())
    grads = torch.autograd.grad(logits[0, 1], stockage["act"])[0]
    crochet_handle.remove()

    poids = grads.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((poids * stockage["act"].detach()).sum(dim=1))[0].numpy()
    cam = np.asarray(Image.fromarray(cam).resize((224, 224), Image.BILINEAR),
                     dtype=np.float32)

    arr = np.asarray(im)
    masque_cellule = arr.sum(axis=2) > 30
    chaleur = None
    if masque_cellule.mean() < 0.95 and cam.sum() > 0:
        chaleur = float(cam[masque_cellule].sum() / cam.sum())

    return {"image224": arr, "proba": proba, "cam": cam,
            "cam_max": float(cam.max()), "chaleur_dans_cellule": chaleur}


def cam_vers_rgb(cam):
    """Convertit une CAM brute en image RGB, echelle absolue [0, VMAX_GRADCAM].

    Palette « hot » : noir (aucun signal) -> rouge sombre -> rouge vif
    (signal parasite) -> orange -> jaune -> blanc (signal maximal).
    JAMAIS de bleu : regle posee par l'utilisateur le 2026-12-16 — le
    rouge signifie le parasite ; l'ancienne palette jet peignait le fond
    sans signal en bleu, ce qui se lisait comme une detection.
    """
    x = np.clip(cam / VMAX_GRADCAM, 0.0, 1.0)
    r = np.clip(3 * x, 0, 1)
    g = np.clip(3 * x - 1, 0, 1)
    b = np.clip(3 * x - 2, 0, 1)
    return (np.stack([r, g, b], axis=2) * 255).astype(np.uint8)


def superposition(image224, cam):
    """Superposition facon entrainement : la chaleur est fondue SUR la
    cellule, avec un poids proportionnel au signal (echelle absolue).
    La ou le modele ne regarde pas, la cellule garde ses couleurs
    naturelles ; la ou il regarde, le rouge/jaune eclot exactement sur
    la zone visee. Pas de voile uniforme, pas de bleu."""
    x = np.clip(cam / VMAX_GRADCAM, 0.0, 1.0)
    alpha = (0.85 * x)[..., None]
    chaud = cam_vers_rgb(cam).astype(np.float32)
    base = image224.astype(np.float32)
    return (base * (1 - alpha) + chaud * alpha).astype(np.uint8)
