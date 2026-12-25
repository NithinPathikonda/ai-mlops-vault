"""Checks that the code in each lesson does what its guide claims."""

import contextlib
import importlib.util
import io
import json
import random
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent


def load(relative_path):
    """Import a lesson by path, because folders like 01-foundations aren't valid package names."""
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gd = load("01-foundations/01-gradient-descent/gradient_descent.py")
embeddings = load("04-generative-ai-llms/01-embeddings/demo.py")
rag = load("04-generative-ai-llms/02-rag/rag_from_scratch.py")
vectors = load("04-generative-ai-llms/03-vector-databases/vector_store.py")


class DemoTests(unittest.TestCase):
    def test_every_demo_runs(self):
        for module in (gd, embeddings, rag, vectors):
            with self.subTest(module.__name__), mock.patch("sys.argv", ["demo"]):
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    module.main()
                self.assertTrue(output.getvalue())


class GradientDescentTests(unittest.TestCase):
    def test_gradients_match_numerical_estimate(self):
        xs, ys = gd.make_data()
        dw, db = gd.gradients(xs, ys, 1.0, -1.0)
        h = 1e-5

        def loss(w, b):
            return gd.mean_squared_error(xs, ys, w, b)

        self.assertAlmostEqual(dw, (loss(1 + h, -1) - loss(1 - h, -1)) / (2 * h), places=4)
        self.assertAlmostEqual(db, (loss(1, -1 + h) - loss(1, -1 - h)) / (2 * h), places=4)

    def test_recovers_exact_line_without_noise(self):
        w, b, _ = gd.train(*gd.make_data(noise=0), steps=2000)
        self.assertAlmostEqual(w, 3, places=3)
        self.assertAlmostEqual(b, 2, places=3)


class RagTests(unittest.TestCase):
    def setUp(self):
        self.rag = rag.SimpleRAGSystem(rag.COMPANY_DOCUMENTS)

    def test_retrieves_expected_document(self):
        for question, expected in (
            ("Can we deploy our code to Kubernetes on Friday afternoon?", "doc_eng_03"),
            ("How many sick days do I get as an employee?", "doc_hr_01"),
            ("How is data drift monitored for our FastAPI models?", "doc_mlops_04"),
        ):
            with self.subTest(question):
                self.assertEqual(self.rag.retrieve(question)[0][1]["id"], expected)

    def test_chunks_overlap_and_keep_every_sentence(self):
        chunks = rag.chunk_text("One two. Three four. Five six.", max_words=4)
        self.assertEqual(chunks, ["One two. Three four.", "Three four. Five six."])

    def test_unrelated_question_retrieves_nothing(self):
        prompt, matches = self.rag.generate_augmented_prompt("zebra xylophone")
        self.assertEqual(matches, [])
        self.assertIn("No relevant documents found", prompt)

    def test_generate_answer_calls_chat_api(self):
        reply = io.BytesIO(json.dumps({"choices": [{"message": {"content": "10 days"}}]}).encode())
        with mock.patch("urllib.request.urlopen", return_value=reply) as urlopen:
            self.assertEqual(rag.generate_answer("prompt"), "10 days")
        self.assertTrue(urlopen.call_args.args[0].full_url.endswith("/v1/chat/completions"))


class VectorStoreTests(unittest.TestCase):
    def test_metadata_filter(self):
        store = vectors.VectorStore(2)
        store.add("a", [1, 0], {"team": "hr"})
        store.add("b", [0, 1], {"team": "it"})
        self.assertEqual(store.search([1, 0], where={"team": "it"})[0], [(0.0, "b")])

    def test_probing_every_group_matches_exact_search(self):
        rng = random.Random(0)
        store = vectors.VectorStore(4)
        for i in range(200):
            store.add(i, [rng.gauss(0, 1) for _ in range(4)])
        store.build_index(10)
        self.assertEqual(store.search([1, 2, 3, 4], probe=10), store.search([1, 2, 3, 4]))
        self.assertLess(store.search([1, 2, 3, 4], probe=1)[1], 200)

    def test_rejects_bad_vectors(self):
        store = vectors.VectorStore(2)
        for bad in ([1], [0, 0]):
            with self.subTest(bad), self.assertRaises(ValueError):
                store.add("x", bad)


if __name__ == "__main__":
    unittest.main()
