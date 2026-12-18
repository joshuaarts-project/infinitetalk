"""Tests des parties PURES de worker.py : rejeu du dépôt, progression, réponse du serveur."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import worker as w  # noqa: E402


class FausseHorloge:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def dormir(self, s):
        self.t += s


def envoi(codes, horloge, duree_essai=5):
    appels = []

    def f(fichier, url, duree_max):
        appels.append(duree_max)
        horloge.t += duree_essai
        return codes[len(appels) - 1]
    return f, appels


class Depot(unittest.TestCase):
    def test_qui_rejouer(self):
        for c in (None, 408, 429, 500, 502, 503, 504):
            self.assertTrue(w.code_a_rejouer(c), c)
        for c in (400, 401, 403, 404, 411, 413):
            self.assertFalse(w.code_a_rejouer(c), c)

    def test_plan_4_essais_dans_960_s(self):
        plan = w.plan_depot()
        self.assertEqual(len(plan), 4)
        self.assertLessEqual(sum(a + d for a, d in plan), 960 + 1e-6)

    def test_reussit_au_3e_essai_apres_coupure_et_503(self):
        h = FausseHorloge()
        f, appels = envoi([None, 503, 200], h)
        self.assertEqual(w.deposer("x.mp4", "https://s3/x", f, h.dormir, h), 200)
        self.assertEqual(len(appels), 3)

    def test_jamais_rejoue_sur_un_refus_net(self):
        h = FausseHorloge()
        f, appels = envoi([403, 200], h)
        with self.assertRaises(RuntimeError):
            w.deposer("x.mp4", "https://s3/x", f, h.dormir, h)
        self.assertEqual(len(appels), 1)

    def test_au_plus_4_essais_et_960_s(self):
        h = FausseHorloge()
        f, appels = envoi([500] * 10, h, duree_essai=200)
        with self.assertRaises(RuntimeError):
            w.deposer("x.mp4", "https://s3/x", f, h.dormir, h)
        self.assertLessEqual(len(appels), 4)
        self.assertLessEqual(h.t, 960 + 200)  # le dernier essai démarré avant l'échéance reste borné par max-time

    def test_l_url_n_apparait_jamais_dans_le_journal(self):
        h = FausseHorloge()
        f, _ = envoi([None, 500, 200], h)
        import io
        import contextlib
        sortie = io.StringIO()
        with contextlib.redirect_stdout(sortie):
            w.deposer("x.mp4", "https://s3/x?X-Amz-Signature=SECRET", f, h.dormir, h)
        self.assertNotIn("SECRET", sortie.getvalue())


class Divers(unittest.TestCase):
    def test_progression_et_rythme(self):
        lignes = ["gen travail", "gen PROGRESSION images=72/1017", "bruit", "gen PROGRESSION images=144/1017"]
        self.assertEqual(w.lire_progression(lignes), (144, 1017))
        self.assertIsNone(w.lire_progression(["rien"]))
        self.assertEqual(w.rythme_par_minute(144, 120), 72.0)

    def test_reponse_vide_ou_travail(self):
        self.assertIsNone(w.extraire_travail(None))
        self.assertIsNone(w.extraire_travail({}))
        self.assertIsNone(w.extraire_travail({"job": None}))
        t = {"jobId": "j1", "imageUrl": "https://a", "audioUrl": "https://b", "uploadUrl": "https://c"}
        self.assertEqual(w.extraire_travail({"job": t}), t)
        self.assertEqual(w.extraire_travail(t), t)
        with self.assertRaises(ValueError):
            w.verifier_travail({**t, "uploadUrl": "http://pas-chiffre"})

    def test_valeur_pas_remplie_comptee_absente(self):
        os.environ["ESSAI_W"] = "REMPLACE_ICI_X"
        self.assertIsNone(w.lire_env("ESSAI_W"))
        os.environ["IDLE_ESSAI"] = "abc"
        self.assertEqual(w.entier_env("IDLE_ESSAI", 600), 600)


if __name__ == "__main__":
    unittest.main()
