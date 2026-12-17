#!/usr/bin/env python3
"""Prototype IA paludisme — Phase 7 : parcours complet de lecture assistee.

Concu pour l'agent de sante mobile : photo de champ au microscope (fixe ou
a main levee), controle qualite, galerie des cellules suspectes triees par
le modele, validation humaine cellule par cellule, compte-rendu avec
estimation de parasitemie. Le modele TRIE, l'humain DECIDE.

Mode secondaire : classification d'une cellule isolee (demonstration).

PROTOTYPE DE RECHERCHE — pas un dispositif medical. Ne pas utiliser pour
diagnostiquer, decider d'un traitement ou remplacer un professionnel
de sante. Les champs de demonstration sont des frottis reels du dataset
public Sudan (NLM Malaria Screener), segmentes et scores a l'avance
(Phase 5) ; en usage reel, la segmentation et le controle qualite
tourneraient sur l'appareil, hors ligne.
"""
import csv
import datetime
import io
import json
import os

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw

from moteur import SEUIL, VMAX_GRADCAM, analyser, cam_vers_rgb, charger_modele

ICI = os.path.dirname(os.path.abspath(__file__))
DOSSIER_DEMO = os.path.join(ICI, "donnees_demo")
SEUIL_REVUE = 0.30  # au-dela : la cellule est presentee a la revue humaine

EXEMPLES_CELLULE = {
    "Exemple 1 — cellule parasitee (test NIH)": "exemple_1_parasitee.png",
    "Exemple 2 — cas hesitant, proba 0,49 (test NIH)": "exemple_2_hesitant.png",
    "Exemple 3 — fausse alerte connue, proba 0,998 (test NIH)": "exemple_3_fausse_alerte.png",
    "Exemple 4 — cellule non parasitee (test NIH)": "exemple_4_non_parasitee.png",
}


@st.cache_resource
def modele():
    return charger_modele()


@st.cache_data
def charger_champs():
    champs = {}
    for nom in sorted(os.listdir(DOSSIER_DEMO)):
        chemin = os.path.join(DOSSIER_DEMO, nom, "meta.json")
        if os.path.exists(chemin):
            with open(chemin, encoding="utf-8") as f:
                champs[nom] = json.load(f)
    return champs


def champ_avec_marqueurs(meta):
    """Image du champ + cercles sur les cellules a revoir (rouge >= seuil,
    orange = zone d'hesitation elargie pour la revue)."""
    img = Image.open(os.path.join(DOSSIER_DEMO, meta["id"], "champ.jpg")).convert("RGB")
    d = ImageDraw.Draw(img)
    for c in meta["cellules"]:
        if c.get("proba") is None or c["proba"] < SEUIL_REVUE:
            continue
        couleur = "#ff2222" if c["proba"] >= SEUIL else "#ff9900"
        r = max(c["r"], 9)
        d.ellipse([c["x"] - r, c["y"] - r, c["x"] + r, c["y"] + r],
                  outline=couleur, width=3)
    return img


def mode_champ():
    champs = charger_champs()
    titres = {cid: m["titre"] for cid, m in champs.items()}
    cid = st.selectbox("Champ de frottis a examiner",
                       list(champs), format_func=lambda c: titres[c])
    meta = champs[cid]
    st.session_state.setdefault("decisions", {})

    if meta["main_levee"]:
        st.warning("**Photo a main levee** — champ decentre et partiel. En usage "
                   "reel, le controle qualite guiderait la reprise de la photo "
                   "(centrage, nettete, taille des cellules >= 32 px — Phase 6). "
                   "Ici, l'analyse porte sur la partie visible du champ.")
    else:
        st.info("Champ photographie au smartphone a travers l'oculaire "
                "(dataset Sudan, NLM). Segmentation et scores pre-calcules "
                "exactement comme dans l'evaluation externe de la Phase 5.")

    c1, c2, c3, c4 = st.columns(4)
    scorees = [c for c in meta["cellules"] if c.get("proba") is not None]
    a_revoir = [c for c in scorees if c["proba"] >= SEUIL_REVUE and c.get("crop")]
    c1.metric("Cellules detectees (vue)", len(meta["cellules"]))
    c2.metric("Cellules analysees", len(scorees))
    c3.metric("Suspectes a revoir", len(a_revoir))
    c4.metric("Alerte forte (>= 0,5)", sum(1 for c in scorees if c["proba"] >= SEUIL))

    st.image(champ_avec_marqueurs(meta),
             caption="Champ complet — cercles rouges : alerte forte ; orange : a revoir",
             width="stretch")

    st.header("Galerie des cellules suspectes")
    st.caption("Triees du score le plus fort au plus faible. Le modele propose, "
               "vous decidez. Un score n'est pas un diagnostic : validez chaque "
               "cellule a l'oeil, le Grad-CAM montre ou le modele regarde "
               "(echelle absolue commune 0 a %.2f)." % VMAX_GRADCAM)
    decisions = st.session_state["decisions"]
    for rang, c in enumerate(sorted(a_revoir, key=lambda x: -x["proba"]), start=1):
        cle = f"{cid}:{rang}"
        with st.container(border=True):
            col_img, col_info = st.columns([1, 2])
            chemin_crop = os.path.join(DOSSIER_DEMO, cid, c["crop"])
            col_img.image(chemin_crop, caption=f"Suspecte n°{rang}", width="stretch")
            with col_info:
                if c["proba"] >= SEUIL:
                    st.error(f"Score du modele : **{c['proba']:.1%}** (alerte forte)")
                else:
                    st.warning(f"Score du modele : **{c['proba']:.1%}** (zone de revue)")
                etat = decisions.get(cle)
                if etat:
                    st.success(f"Votre decision : **{etat}**")
                b1, b2, b3 = st.columns(3)
                if b1.button("Parasite confirme", key=f"ok_{cle}"):
                    decisions[cle] = "Parasite confirme"
                    st.rerun()
                if b2.button("Pas un parasite", key=f"non_{cle}"):
                    decisions[cle] = "Pas un parasite"
                    st.rerun()
                if b3.button("Incertain", key=f"inc_{cle}"):
                    decisions[cle] = "Incertain"
                    st.rerun()
                with st.expander("Grad-CAM (ou le modele regarde)"):
                    res = analyser(modele(), Image.open(chemin_crop))
                    g1, g2 = st.columns(2)
                    g1.image(cam_vers_rgb(res["cam"]),
                             caption=f"Grad-CAM brut, echelle absolue (max {res['cam_max']:.3f})",
                             width="stretch")
                    sup = (0.55 * res["image224"].astype(np.float32)
                           + 0.45 * cam_vers_rgb(res["cam"]).astype(np.float32))
                    g2.image(sup.astype(np.uint8), caption="Superposition",
                             width="stretch")
                    if res["chaleur_dans_cellule"] is not None:
                        st.caption(f"Chaleur dans la cellule : "
                                   f"{res['chaleur_dans_cellule']:.0%}")

    st.header("Compte-rendu de lecture")
    rangs = {id(c): i + 1 for i, c in enumerate(sorted(a_revoir, key=lambda x: -x["proba"]))}
    confirmees = sum(1 for c in a_revoir if decisions.get(f"{cid}:{rangs[id(c)]}") == "Parasite confirme")
    rejetees = sum(1 for c in a_revoir if decisions.get(f"{cid}:{rangs[id(c)]}") == "Pas un parasite")
    incertaines = sum(1 for c in a_revoir if decisions.get(f"{cid}:{rangs[id(c)]}") == "Incertain")
    en_attente = len(a_revoir) - confirmees - rejetees - incertaines
    parasitemie = 100.0 * confirmees / len(scorees) if scorees else 0.0
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Confirmees", confirmees)
    r2.metric("Rejetees", rejetees)
    r3.metric("Incertaines", incertaines)
    r4.metric("En attente", en_attente)
    st.write(f"**Parasitemie estimee (cellules confirmees / cellules analysees) : "
             f"{parasitemie:.2f} %** — estimation du relecteur, sur {len(scorees)} cellules.")
    if confirmees > 0:
        st.error("Des parasites ont ete **confirmes par le relecteur**. "
                 "Transmettre le compte-rendu au medecin : la decision de "
                 "traitement lui appartient, selon le protocole national.")
    elif en_attente == 0 and len(a_revoir) > 0:
        st.success("Tous les suspects ont ete revus, aucun parasite confirme. "
                   "Cela ne vaut **pas** diagnostic negatif : d'autres champs "
                   "de la lame restent a examiner.")
    if st.button("Reinitialiser les decisions de ce champ"):
        for c in a_revoir:
            decisions.pop(f"{cid}:{rangs[id(c)]}", None)
        st.rerun()

    journal = []
    for c in a_revoir:
        journal.append({"champ": cid, "rang_suspect": rangs[id(c)],
                        "proba_modele": round(c["proba"], 4),
                        "decision_relecteur": decisions.get(f"{cid}:{rangs[id(c)]}", "")})
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(journal[0].keys()))
    w.writeheader()
    w.writerows(journal)
    st.download_button("Exporter le compte-rendu (CSV)", buf.getvalue().encode("utf-8"),
                       file_name=f"compte_rendu_{cid}.csv", mime="text/csv")

    with st.expander("Verite terrain de ce champ (a ne regarder qu'apres la revue)"):
        st.write(f"Annotations expertes OMS (dataset Sudan) : **{meta['cellules_gt']} cellules** "
                 f"comptees sur le champ entier, **{meta['infectees_gt']} infectees**. "
                 f"Categorie du patient : {meta['categorie']} (site {meta['site']}). "
                 "Rappel : la parasitemie reelle d'un frottis mince est faible — "
                 "la plupart des cellules d'un patient positif sont saines.")


def afficher_cellule(nom, image_pil):
    res = analyser(modele(), image_pil)
    proba = res["proba"]
    st.subheader(nom)
    c1, c2, c3 = st.columns(3)
    c1.image(res["image224"], caption="Cellule (224x224)", width="stretch")
    c2.image(cam_vers_rgb(res["cam"]),
             caption=f"Grad-CAM brut — echelle absolue 0 a {VMAX_GRADCAM:.2f} "
                     f"(max de cette carte : {res['cam_max']:.3f})",
             width="stretch")
    sup = (0.55 * res["image224"].astype(np.float32)
           + 0.45 * cam_vers_rgb(res["cam"]).astype(np.float32))
    c3.image(sup.astype(np.uint8), caption="Superposition", width="stretch")
    if 0.40 <= proba <= 0.60:
        st.warning(f"**Cas hesitant** — probabilite parasitée : {proba:.1%} "
                   "(zone 40-60 %). Revue experte requise.")
    elif proba >= SEUIL:
        st.error(f"Classe predite : **Parasitee** — probabilite brute {proba:.1%}.")
    else:
        st.success(f"Classe predite : **Non parasitee** — probabilite "
                   f"parasitee brute {proba:.1%}.")
    if res["chaleur_dans_cellule"] is not None:
        st.caption(f"Chaleur Grad-CAM dans la cellule : {res['chaleur_dans_cellule']:.0%}")
    st.session_state.setdefault("journal_cellules", []).append({
        "horodatage": datetime.datetime.now().isoformat(timespec="seconds"),
        "fichier": nom, "proba_parasitee": round(proba, 6),
        "classe": "Parasitee" if proba >= SEUIL else "Non parasitee"})


def mode_cellule():
    choix = st.selectbox("Exemple du test NIH", ["—"] + list(EXEMPLES_CELLULE))
    if choix != "—":
        afficher_cellule(choix, Image.open(os.path.join(ICI, "exemples", EXEMPLES_CELLULE[choix])))
    fichiers = st.file_uploader("…ou deposer des images de cellules isolees (PNG/JPG)",
                                type=["png", "jpg", "jpeg"], accept_multiple_files=True)
    for f in fichiers or []:
        afficher_cellule(f.name, Image.open(io.BytesIO(f.getvalue())))
    journal = st.session_state.get("journal_cellules", [])
    if journal:
        st.dataframe(journal, width="stretch")


def main():
    st.set_page_config(page_title="Prototype IA paludisme — lecture assistee",
                       page_icon="🔬", layout="wide")
    st.title("🔬 Prototype IA paludisme — lecture assistee de frottis")
    st.error("**Prototype de recherche uniquement.** Pas un dispositif medical : "
             "ne pas utiliser pour diagnostiquer, decider d'un traitement ou "
             "remplacer un professionnel de sante. Le modele trie les cellules "
             "suspectes ; **la decision reste humaine**.")

    with st.sidebar:
        st.header("Usage vise : agent de sante mobile")
        st.markdown(
            "Photo du frottis au smartphone a travers l'oculaire du microscope "
            "(fixe ou **a main levee**), controle qualite de l'image, galerie "
            "des cellules suspectes, validation par l'agent, compte-rendu "
            "pour le medecin. Version terrain a terme : **hors ligne**, "
            "sur le telephone.")
        st.header("Modele")
        st.markdown(
            "- **DenseNet121** fige (Phase 4) — seuil 0,5, probabilites brutes\n"
            "- Test NIH : exactitude **96,9 %**, sensibilite **97,1 %**, "
            "specificite **96,8 %**\n"
            "- Externe Soudan : specificite par cellule **97,0 %** (Phase 5)\n"
            "- Robustesse (Phase 6) : >= **32 px/cellule**, eviter flou fort "
            "et coloration rouge")
        st.header("Demonstration")
        st.markdown(
            "Champs reels du dataset Sudan (NLM), segmentes et scores lors "
            "de la Phase 5 — aucun calcul de segmentation en direct dans "
            "cette demonstration hebergee.")

    mode = st.radio("Mode", ["Lecture assistee — champ de frottis",
                             "Cellule isolee (demonstration du modele)"],
                    horizontal=True)
    if mode.startswith("Lecture"):
        mode_champ()
    else:
        mode_cellule()


if __name__ == "__main__":
    main()
