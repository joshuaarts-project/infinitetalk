"""Tests des parties PURES de generate.py (aucun GPU, aucun ComfyUI) : python3 -m unittest discover -s tests"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import generate as g  # noqa: E402

GO = g.GO


class Fenetres(unittest.TestCase):
    def test_toujours_81_plus_72k(self):
        for centiemes in range(1, 6001):  # de 0,01 s à 60 s
            n = g.images_alignees(centiemes / 100)
            self.assertEqual((n - 81) % 72, 0, centiemes)
            self.assertGreaterEqual(n, 81)

    def test_couvre_tout_l_audio_sans_fenetre_de_trop(self):
        for centiemes in range(1, 6001):
            d = centiemes / 100
            n, audio = g.images_alignees(d), g.images_audio(d)
            self.assertGreaterEqual(n, audio)
            if n > 81:
                self.assertLess(n - 72, audio, d)  # une fenêtre de moins ne suffirait pas

    def test_exemples(self):
        self.assertEqual(g.images_alignees(1.0), 81)
        self.assertEqual(g.images_alignees(81 / 25), 81)       # 3,24 s pile : une fenêtre
        self.assertEqual(g.images_alignees(81 / 25 + 0.01), 153)
        self.assertEqual(g.images_alignees(40.0), 1017)         # 1 000 images → 81 + 72 × 13
        self.assertEqual(g.images_alignees(28.3), 729)

    def test_audio_complete_jusqu_a_la_fin_de_la_derniere_fenetre(self):
        self.assertAlmostEqual(g.duree_alignee_s(40.0), 1017 / 25)
        self.assertGreaterEqual(g.duree_alignee_s(28.3), 28.3)


class Memoire(unittest.TestCase):
    def test_rife_seulement_si_3_fois_les_images_avec_marge(self):
        n, w, h = 1017, 720, 1280
        besoin = 3 * n * w * h * 12 * 1.6
        self.assertTrue(g.rife_possible(int(besoin) + 1, n, w, h))
        self.assertFalse(g.rife_possible(int(besoin) - 1, n, w, h))

    def test_blockswap_et_attention(self):
        self.assertEqual(g.blocs_a_decharger(32 * GO), 10)
        self.assertEqual(g.blocs_a_decharger(24 * GO), 20)
        self.assertEqual(g.attention((12, 0)), "sageattn")
        self.assertEqual(g.attention((8, 9)), "sdpa")
        self.assertEqual(g.attention(None), "sdpa")

    def test_refus_sous_le_plancher_physique(self):
        self.assertIsNotNone(g.raison_refus(200 * GO, 16 * GO, 81, 720, 1280))        # carte trop petite
        self.assertIsNotNone(g.raison_refus(20 * GO, 32 * GO, 81, 720, 1280))         # mémoire vive trop faible
        self.assertIsNone(g.raison_refus(64 * GO, 32 * GO, 1017, 720, 1280))


class Progression(unittest.TestCase):
    def test_images_faites_d_apres_le_journal(self):
        j = "x\rSampling audio indices 0-81: 50%\rSampling audio indices 72-153: 25%\n"
        self.assertEqual(g.images_faites(j, 1017), 72)
        self.assertEqual(g.images_faites("rien", 1017), 0)
        self.assertEqual(g.images_faites("Sampling audio indices 2000-2081", 1017), 1017)


class Graphe(unittest.TestCase):
    def test_reglages_fixes(self):
        gr = g.graphe_generation("i.png", "a.wav", 153, 720, 1280, 32 * GO, (12, 0), "it-x", 7)
        s = gr["14"]["inputs"]
        self.assertEqual((s["steps"], s["scheduler"], s["shift"]), (4, "euler", 3.0))
        self.assertEqual(gr["11"]["inputs"]["attention_mode"], "sageattn")
        self.assertEqual(gr["11"]["inputs"]["model"], "Wan2_1-I2V-14B-720p_fp8_e4m3fn_scaled_KJ.safetensors")
        self.assertEqual(gr["10"]["inputs"]["blocks_to_swap"], 10)
        self.assertEqual(gr["13"]["inputs"]["colormatch"], "mkl")
        self.assertEqual(gr["13"]["inputs"]["frame_window_size"], 81)
        self.assertEqual(gr["13"]["inputs"]["motion_frame"], 9)
        self.assertEqual(gr["7"]["inputs"]["num_frames"], 153)
        self.assertEqual(gr["7"]["inputs"]["audio_scale"], 1.0)
        self.assertIn("calmly speaking", gr["12"]["inputs"]["positive_prompt"])
        tout = str(gr)
        self.assertNotIn("sageattn_3", tout)
        self.assertNotIn("WanVideoTorchCompileSettings", tout)

    def test_liens_valides(self):
        gr = g.graphe_generation("i.png", "a.wav", 81, 720, 1280, 24 * GO, (8, 9), "it-x", 1)
        for noeud in list(gr.values()) + list(g.graphe_rife("/x.mp4", "p").values()):
            for v in noeud["inputs"].values():
                if isinstance(v, list):
                    self.assertTrue(v[0] in gr or v[0] in ("1", "2", "3"))


if __name__ == "__main__":
    unittest.main()
