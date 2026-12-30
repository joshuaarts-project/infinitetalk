"""Tests de l'essai « vraie vidéo » (aucun GPU, aucun réseau) : python3 -m unittest discover -s tests"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import essai_video as e  # noqa: E402

PLAN = {"videoUrl": "https://s/v?sig=1", "audioUrl": "https://s/a?sig=1", "journalUrl": "https://s/j?sig=1", "versions": [
    {"nom": "photo", "depart": "photo", "args": [], "uploadUrl": "https://s/1?sig=1"},
    {"nom": "video-2", "depart": "video", "args": ["--video-start-step", "2"], "uploadUrl": "https://s/2?sig=1"}]}


class Plan(unittest.TestCase):
    def test_refuse_un_plan_incomplet_ou_un_reglage_inconnu(self):
        self.assertEqual(len(e.lire_plan(json.dumps(PLAN))["versions"]), 2)
        for change in ({"videoUrl": ""}, {"versions": []}, {"versions": [{**PLAN["versions"][0], "args": ["--output", "/x"]}]},
                       {"versions": [{**PLAN["versions"][0], "nom": "../x"}]}):
            with self.assertRaises(ValueError):
                e.lire_plan(json.dumps({**PLAN, **change}))
        with self.assertRaises(ValueError):
            e.lire_plan(None)

    def test_commande(self):
        c = e.commande(PLAN["versions"][1], "v.mp4", "p.png", "a.wav", "s.mp4")
        self.assertEqual(c[2:4], ["--video", "v.mp4"])
        self.assertEqual(c[-2:], ["--video-start-step", "2"])
        self.assertIn("--image", e.commande(PLAN["versions"][0], "v.mp4", "p.png", "a.wav", "s.mp4"))

    def test_les_adresses_signees_ne_sont_jamais_ecrites(self):
        self.assertNotIn("sig=1", e.masquer("raté https://s/v?sig=1 fin"))


class Deroule(unittest.TestCase):
    def lancer(self, codes):
        appels, depots = [], []
        def post(_self, chemin, corps, delai=30):
            appels.append((chemin, corps.get("reason")))
            return 200, None
        vrai = subprocess.run
        def run(cmd, **k):
            if "ffmpeg" in cmd[0]:
                return vrai(["true"])
            return subprocess.CompletedProcess(cmd, codes.pop(0), stdout="gen DONE")
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.dict(os.environ, {"MASSCONTENT_BASE_URL": "https://x", "WORKER_SECRET": "s", "RUNPOD_POD_ID": "pod", "ESSAI_PLAN": json.dumps(PLAN)}), \
             mock.patch.object(e, "DOSSIER", d), mock.patch.object(e.w.Serveur, "post", post), \
             mock.patch.object(e.w, "telecharger", lambda u, c: None), mock.patch.object(e.w, "liberer_comfy", lambda: None), \
             mock.patch.object(e.w, "deposer", lambda f, u: depots.append(u)), mock.patch.object(e, "deposer_journal", lambda u, l: None), \
             mock.patch.object(e.subprocess, "run", run):
            self.assertEqual(e.main(), 0)
        return appels, depots

    def test_une_version_ratee_n_empeche_pas_l_autre_et_la_machine_s_arrete(self):
        appels, depots = self.lancer([4, 0])
        self.assertEqual(depots, ["https://s/2?sig=1"])
        self.assertEqual(appels[-1], ("terminate", "essai fini, 1 version(s)"))
        self.assertNotIn("claim", [c for c, _ in appels])  # jamais un travail de production


if __name__ == "__main__":
    unittest.main()
