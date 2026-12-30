#!/usr/bin/env python3
"""ESSAI d'une vraie vidéo (jamais lancé en production) : remplace worker.py sur UNE machine louée pour ça.

Lit ESSAI_PLAN (JSON posé à la création de la machine) :
    {"videoUrl", "audioUrl", "journalUrl", "versions": [{"nom", "depart": "photo" | "video", "args": [...], "uploadUrl"}]}
Fabrique chaque version avec generate.py, la dépose AUSSITÔT (une version ratée n'empêche pas les autres), dépose le
journal, puis demande l'arrêt de la machine. Il ne réclame jamais un travail de production. Un battement (progress
sans jobId) part pendant tout l'essai : si la machine se tait, le serveur l'arrête.
Les adresses signées ne sont jamais écrites dans le journal.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import worker as w  # noqa: E402

DOSSIER = "/workspace/essai"
DELAI_VERSION_S = 2400
ARGS_PERMIS = {"--video-start-step", "--video-audio-scale"}


def lire_plan(texte: str | None) -> dict:
    p = json.loads(texte or "null")
    if not isinstance(p, dict):
        raise ValueError("ESSAI_PLAN absent")
    for champ in ("videoUrl", "audioUrl", "journalUrl"):
        if not str(p.get(champ, "")).startswith("https://"):
            raise ValueError(f"{champ} absent ou invalide")
    versions = p.get("versions")
    if not isinstance(versions, list) or not versions:
        raise ValueError("aucune version")
    for v in versions:
        if not re.fullmatch(r"[a-z0-9-]{1,40}", str(v.get("nom", ""))) or v.get("depart") not in ("photo", "video"):
            raise ValueError("version invalide")
        if not str(v.get("uploadUrl", "")).startswith("https://"):
            raise ValueError("uploadUrl absent ou invalide")
        args = v.get("args", [])
        if len(args) % 2 or any(a not in ARGS_PERMIS for a in args[::2]):
            raise ValueError("réglage inconnu")
    return p


def commande(v: dict, video: str, photo: str, audio: str, sortie: str) -> list[str]:
    depart = ["--video", video] if v["depart"] == "video" else ["--image", photo]
    return [sys.executable, w.GENERATE, *depart, "--audio", audio, "--output", sortie, *map(str, v.get("args", []))]


def masquer(texte: str) -> str:
    secret = os.environ.get("WORKER_SECRET")
    if secret:
        texte = texte.replace(secret, "***")
    return re.sub(r"https://\S+\?\S+", "<adresse signée>", texte)


def deposer_journal(url: str, lignes: list[str]) -> None:
    try:
        req = urllib.request.Request(url, data=masquer("\n".join(lignes)).encode(), method="PUT", headers={"Content-Type": "text/plain"})
        urllib.request.urlopen(req, timeout=60).read()
    except Exception as e:
        w.log(f"journal non déposé : {type(e).__name__}")


def main() -> int:
    base, secret = w.lire_env("MASSCONTENT_BASE_URL"), w.lire_env("WORKER_SECRET")
    if not base or not secret:
        return 2
    machine = w.lire_env("RUNPOD_POD_ID") or w.lire_env("NOVITA_WORKER_NAME") or "inconnue"
    serveur = w.Serveur(base, secret, machine, "runpod")
    lignes: list[str] = []
    fini = threading.Event()

    def dire(m: str) -> None:
        lignes.append(f"{time.strftime('%H:%M:%S', time.gmtime())} {m}")
        w.log(masquer(m))

    def battre() -> None:
        while True:
            try:
                serveur.post("progress", {"machineId": machine, "etape": "essai"}, delai=15)
            except Exception as e:
                w.log(f"battement non envoyé : {type(e).__name__}")
            if fini.wait(45):
                return

    threading.Thread(target=battre, daemon=True).start()
    reussies, plan = 0, None
    try:
        plan = lire_plan(os.environ.get("ESSAI_PLAN"))
        os.makedirs(DOSSIER, exist_ok=True)
        video, photo, audio = (os.path.join(DOSSIER, n) for n in ("depart.mp4", "photo.png", "voix.wav"))
        w.telecharger(plan["videoUrl"], video)
        w.telecharger(plan["audioUrl"], audio)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", video, "-frames:v", "1", photo], check=True, timeout=60)
        for v in plan["versions"]:
            debut, sortie = time.monotonic(), os.path.join(DOSSIER, f"{v['nom']}.mp4")
            dire(f"version {v['nom']} : début")
            try:
                r = subprocess.run(commande(v, video, photo, audio, sortie), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, timeout=DELAI_VERSION_S)
                lignes.extend(r.stdout.splitlines()[-40:])
                if r.returncode != 0:
                    raise RuntimeError(f"generate.py a rendu {r.returncode}")
                w.deposer(sortie, v["uploadUrl"])
                reussies += 1
                dire(f"version {v['nom']} : faite en {time.monotonic() - debut:.0f} s")
            except Exception as e:
                dire(f"version {v['nom']} : ÉCHEC {type(e).__name__} {str(e)[:500]}")
            finally:
                w.liberer_comfy()
                deposer_journal(plan["journalUrl"], lignes)
    except Exception as e:
        dire(f"essai impossible : {type(e).__name__} {str(e)[:500]}")
        if plan:
            deposer_journal(plan["journalUrl"], lignes)
    fini.set()
    # Une machine payée à la minute ne reste jamais allumée : on insiste jusqu'à l'accord du serveur.
    for _ in range(30):
        try:
            code, _rep = serveur.post("terminate", {"machineId": machine, "reason": f"essai fini, {reussies} version(s)"})
            if 200 <= code <= 299 or code == 404:
                return 0
        except Exception as e:
            w.log(f"terminate non envoyé : {type(e).__name__}")
        time.sleep(20)
    return 0


if __name__ == "__main__":
    sys.exit(main())
