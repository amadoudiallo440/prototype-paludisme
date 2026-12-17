# Prototype IA paludisme — lecture assistée de frottis

Prototype de **recherche** (ce n'est pas un dispositif médical) : lecture
assistée de frottis sanguins pour le paludisme, pensée pour un agent de
santé mobile équipé d'un microscope et d'un téléphone.

Parcours : photo d'un champ de frottis à travers l'oculaire →
segmentation des cellules → galerie des cellules suspectes triées par
probabilité → validation humaine par le technicien → compte-rendu avec
estimation de la parasitémie.

Modèle : DenseNet121 figé (données publiques NIH/NLM, séparation par
patient) — exactitude 96,9 %, sensibilité 97,1 % sur le test interne ;
spécificité externe par cellule de 97,0 % sur les frottis du jeu
NLM Malaria Screener (Soudan). Probabilités brutes, seuil 0,5,
l'humain valide toujours : aucun verdict automatique.

La démonstration utilise des champs soudanais réels pré-segmentés
(segmentation pré-calculée) et un mode « cellule isolée » libre.

Application Streamlit : `app.py` (moteur : `moteur.py`).
