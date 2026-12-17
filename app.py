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
from PIL import Image, ImageDraw, ImageFont
from streamlit_image_coordinates import streamlit_image_coordinates

from moteur import SEUIL, VMAX_GRADCAM, analyser, cam_ponderee_vers_rgb, charger_modele, superposition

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


LARGEUR_AFFICHAGE = 1000  # px : largeur d'affichage du champ (clic mappable)


def suspectes_triees(meta):
    """La liste exacte de la galerie : cellules scorees >= seuil de revue,
    avec crop, triees du score le plus fort au plus faible. Le rang (1..n)
    est le MEME sur le champ (pastilles numerotees) et dans la galerie."""
    scorees = [c for c in meta["cellules"] if c.get("proba") is not None]
    return sorted((c for c in scorees if c["proba"] >= SEUIL_REVUE and c.get("crop")),
                  key=lambda x: -x["proba"])


def champ_avec_marqueurs(meta, suspectes, rang_selectionne=None):
    """Image du champ + cercles numerotes sur les cellules a revoir
    (rouge >= seuil, orange = zone de revue). Le numero de la pastille est
    le rang dans la galerie. La cellule selectionnee est surlignee en
    jaune, cercle epais."""
    img = Image.open(os.path.join(DOSSIER_DEMO, meta["id"], "champ.jpg")).convert("RGB")
    d = ImageDraw.Draw(img)
    police = ImageFont.load_default(size=34)
    for rang, c in enumerate(suspectes, start=1):
        selectionnee = (rang == rang_selectionne)
        couleur = "#ffd400" if selectionnee else ("#ff2222" if c["proba"] >= SEUIL else "#ff9900")
        r = max(c["r"], 9)
        d.ellipse([c["x"] - r, c["y"] - r, c["x"] + r, c["y"] + r],
                  outline=couleur, width=7 if selectionnee else 3)
        # Pastille numerotee en haut a gauche du cercle (ramenee dans
        # l'image pour les cellules au bord, sinon elle est rognee)
        texte = str(rang)
        boite = d.textbbox((0, 0), texte, font=police)
        tw, th = boite[2] - boite[0], boite[3] - boite[1]
        rayon_pastille = max(tw, th) // 2 + 7
        bx = min(max(c["x"] - r, rayon_pastille + 2), img.width - rayon_pastille - 2)
        by = min(max(c["y"] - r, rayon_pastille + 2), img.height - rayon_pastille - 2)
        d.ellipse([bx - rayon_pastille, by - rayon_pastille,
                   bx + rayon_pastille, by + rayon_pastille],
                  fill=couleur, outline="white", width=2)
        d.text((bx - tw / 2 - boite[0], by - th / 2 - boite[1]), texte,
               font=police, fill="black" if selectionnee else "white")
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
    a_revoir = suspectes_triees(meta)
    c1.metric("Cellules detectees (vue)", len(meta["cellules"]))
    c2.metric("Cellules analysees", len(scorees))
    c3.metric("Suspectes a revoir", len(a_revoir))
    c4.metric("Alerte forte (>= 0,5)", sum(1 for c in scorees if c["proba"] >= SEUIL))

    # --- Champ cliquable : chaque pastille numerotee renvoie a la carte
    # de meme numero dans la galerie ci-dessous.
    cle_sel = f"sel_{cid}"
    rang_sel = st.session_state.get(cle_sel)
    img_champ = champ_avec_marqueurs(meta, a_revoir, rang_sel)
    facteur = img_champ.width / LARGEUR_AFFICHAGE
    img_affichee = img_champ.resize(
        (LARGEUR_AFFICHAGE, round(img_champ.height / facteur)))
    st.caption("Champ complet — cercles rouges : alerte forte ; orange : a revoir. "
               "**Cliquez sur une cellule encerclée** : sa pastille porte le numero "
               "de sa fiche dans la galerie ci-dessous.")
    clic = streamlit_image_coordinates(img_affichee, key=f"coords_{cid}")
    if clic:
        signature = (clic["x"], clic["y"])
        if st.session_state.get(f"dernier_clic_{cid}") != signature:
            st.session_state[f"dernier_clic_{cid}"] = signature
            x0, y0 = clic["x"] * facteur, clic["y"] * facteur
            meilleur, dist_min = None, None
            for rang, c in enumerate(a_revoir, start=1):
                dist = ((c["x"] - x0) ** 2 + (c["y"] - y0) ** 2) ** 0.5
                if dist_min is None or dist < dist_min:
                    meilleur, dist_min = rang, dist
            if meilleur is not None and dist_min <= max(70, 2.2 * a_revoir[meilleur - 1]["r"]):
                st.session_state[cle_sel] = meilleur
                st.rerun()

    rang_sel = st.session_state.get(cle_sel)
    if rang_sel and 1 <= rang_sel <= len(a_revoir):
        c_sel = a_revoir[rang_sel - 1]
        etat_sel = st.session_state["decisions"].get(f"{cid}:{rang_sel}")
        col_vignette, col_texte = st.columns([1, 5])
        col_vignette.image(os.path.join(DOSSIER_DEMO, cid, c_sel["crop"]),
                           width="stretch")
        col_texte.info(
            f"**Cellule sélectionnée sur le champ : n°{rang_sel}** — "
            f"score du modèle : **{c_sel['proba']:.1%}**. "
            f"Sa fiche complète (validation et Grad-CAM) est la carte "
            f"**n°{rang_sel}** de la galerie ci-dessous."
            + (f" Votre décision actuelle : **{etat_sel}**." if etat_sel else ""))

    st.header("Galerie des cellules suspectes")
    if rang_sel:
        st.caption(f"👉 Cellule sélectionnée sur le champ : **n°{rang_sel}** "
                   "(carte surlignée ci-dessous).")
    st.caption("Triees du score le plus fort au plus faible. Le modele propose, "
               "vous decidez. Un score n'est pas un diagnostic : validez chaque "
               "cellule a l'oeil. Le Grad-CAM montre ou le modele regarde, avec "
               "une intensite ponderee par la probabilite de la cellule : le "
               "pic de couleur vaut le score du modele (99 % -> rouge sur le "
               "parasite ; ~0 % -> bleu fonce, aucun signal).")
    decisions = st.session_state["decisions"]
    for rang, c in enumerate(a_revoir, start=1):
        cle = f"{cid}:{rang}"
        with st.container(border=True):
            col_img, col_info = st.columns([1, 2])
            chemin_crop = os.path.join(DOSSIER_DEMO, cid, c["crop"])
            col_img.image(chemin_crop, caption=f"Suspecte n°{rang}", width="stretch")
            with col_info:
                if rang == rang_sel:
                    st.success("👉 **Sélectionnée sur le champ** — c'est la cellule "
                               "que vous avez cliquée ci-dessus.")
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
                    g1.image(cam_ponderee_vers_rgb(res["cam"], res["proba"]),
                             caption=f"Grad-CAM pondere par la probabilite — pic {res['proba']:.0%} "
                                     f"(max brut de la carte : {res['cam_max']:.3f})",
                             width="stretch")
                    g2.image(superposition(res["image224"], res["cam"], res["proba"]),
                             caption="Superposition (facon entrainement, ponderee)",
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
    c2.image(cam_ponderee_vers_rgb(res["cam"], res["proba"]),
             caption=f"Grad-CAM pondere par la probabilite — pic {res['proba']:.0%} "
                     f"(max brut de la carte : {res['cam_max']:.3f})",
             width="stretch")
    c3.image(superposition(res["image224"], res["cam"], res["proba"]),
             caption="Superposition (facon entrainement, ponderee)", width="stretch")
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
