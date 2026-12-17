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


def _jet(x):
    """Gradient jet : bleu fonce -> bleu -> cyan -> vert -> jaune ->
    orange -> rouge, pour x dans [0, 1]."""
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return (np.stack([r, g, b], axis=2) * 255).astype(np.uint8)


def cam_vers_rgb(cam):
    """CAM brute en RGB, echelle ABSOLUE [0, VMAX_GRADCAM] — presentation
    des RAPPORTS scientifiques (comparaison de la force brute des cartes
    entre images). Gradient jet : la couleur evolue avec l'intensite,
    du bleu fonce (aucun signal) au rouge (signal maximal)."""
    return _jet(np.clip(cam / VMAX_GRADCAM, 0.0, 1.0))


def carte_ponderee(cam, proba):
    """Carte d'AFFICHAGE de l'application (regle decidee par l'utilisateur
    le 2026-12-16) : forme relative de la carte (cam / cam.max) multipliee
    par la probabilite BRUTE du modele. Le pic affiche vaut donc la
    probabilite : une cellule a 99 % deploie le gradient jusqu'au rouge
    sur le parasite ; un cas hesitant a 49 % s'arrete au vert-jaune ; un
    vrai negatif (proba ~ 0) reste bleu fonce — la normalisation seule ne
    peut plus faire rougir un negatif, la probabilite verrouille.
    Retourne un tableau dans [0, 1]."""
    m = float(cam.max()) if cam.size else 0.0
    if m <= 0:
        return np.zeros_like(cam, dtype=np.float32)
    return (cam / m * float(proba)).astype(np.float32)


def cam_ponderee_vers_rgb(cam, proba):
    """Carte ponderee en RGB (gradient jet, pic = probabilite)."""
    return _jet(np.clip(carte_ponderee(cam, proba), 0.0, 1.0))


def superposition(image224, cam, proba):
    """Superposition facon entrainement, version ponderee : le gradient
    (pic = probabilite) est fondu SUR la cellule, melange uniforme comme
    les planches d'entrainement. La cellule reste visible partout ; le
    rouge n'apparait que la ou le modele regarde ET est certain."""
    chaud = cam_ponderee_vers_rgb(cam, proba).astype(np.float32)
    base = image224.astype(np.float32)
    return (0.55 * base + 0.45 * chaud).astype(np.uint8)
