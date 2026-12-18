"""Dépôt RÉEL par curl PUT contre un petit serveur local : coupures et 503 rejoués, 403 jamais rejoué."""
import http.server
import os
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import worker as w  # noqa: E402


class Serveur(http.server.BaseHTTPRequestHandler):
    reponses: list = []
    recus: list = []

    def do_PUT(self):
        corps = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        Serveur.recus.append((self.headers.get("Content-Type"), len(corps)))
        code = Serveur.reponses.pop(0) if Serveur.reponses else 200
        self.send_response(code)
        self.end_headers()

    def log_message(self, *a):
        pass


class DepotCurl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = http.server.HTTPServer(("127.0.0.1", 0), Serveur)
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.httpd.server_port}/depot?X-Amz-Signature=abc"
        cls.f = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        cls.f.write(b"\x00" * 300_000)
        cls.f.close()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        os.unlink(cls.f.name)

    def setUp(self):
        Serveur.recus.clear()

    def test_503_puis_429_puis_200(self):
        Serveur.reponses[:] = [503, 429, 200]
        self.assertEqual(w.deposer(self.f.name, self.url, dormir=lambda s: None), 200)
        self.assertEqual(len(Serveur.recus), 3)
        self.assertEqual(Serveur.recus[-1], ("video/mp4", 300_000))  # fichier entier, bon type

    def test_403_jamais_rejoue(self):
        Serveur.reponses[:] = [403, 200]
        with self.assertRaises(RuntimeError):
            w.deposer(self.f.name, self.url, dormir=lambda s: None)
        self.assertEqual(len(Serveur.recus), 1)

    def test_coupure_reseau_rejouee(self):
        self.assertIsNone(w._curl_put(self.f.name, "http://127.0.0.1:1/rien", 5))  # personne n'écoute


if __name__ == "__main__":
    unittest.main()
