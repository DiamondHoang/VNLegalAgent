"""Resume must produce byte-identical output to an uninterrupted run.

A checkpoint that silently changes the result is worse than no checkpoint:
the run completes, the numbers look plausible, and nothing says the matrix
was stitched together from two passes that disagreed. These tests crash the
embedder on purpose and compare the resumed matrix against the clean one.

No GPU and no FlagEmbedding needed - a deterministic fake stands in for the
model, which is the point: what is under test is the bookkeeping, not BGE-M3.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import unittest

import numpy as np

from embed_variants import embed_into, load_checkpoint, npy_shape, save_checkpoint


class Boom(RuntimeError):
    """Stands in for an OOM, a power cut or a Ctrl-C."""


class FakeModel:
    """Deterministic vectors derived from the text, so runs are comparable."""

    def __init__(self, fail_after: int | None = None, dim: int = 8) -> None:
        self.fail_after = fail_after
        self.dim = dim
        self.encoded = 0

    def encode(self, texts, **kwargs):
        if self.fail_after is not None and self.encoded >= self.fail_after:
            raise Boom("simulated crash")
        out = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vector = np.frombuffer(digest[: self.dim], dtype="uint8").astype("float32")
            out.append(vector + 1.0)
        self.encoded += len(texts)
        return {"dense_vecs": np.vstack(out)}


class ResumeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.mkdtemp()
        self.texts = [f"điều khoản số {i} về xử phạt" for i in range(37)]
        self.ckpt = os.path.join(self.dir, "ckpt.json")

    def tearDown(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)

    def _run(self, model, done: int, state: dict, path: str) -> None:
        embed_into(
            model,
            self.texts,
            out_path=path,
            key="V0",
            done=done,
            batch_size=4,
            max_length=512,
            float16=True,
            checkpoint_path=self.ckpt,
            state=state,
        )

    def test_clean_run_fills_every_row(self) -> None:
        path = os.path.join(self.dir, "clean.npy")
        state = {"fingerprint": "x", "done": {}}
        self._run(FakeModel(), 0, state, path)
        matrix = np.load(path)
        self.assertEqual(matrix.shape, (len(self.texts), 8))
        self.assertEqual(state["done"]["V0"], len(self.texts))
        # every row normalised, none left as zeros
        np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1.0, rtol=1e-5)

    def test_resumed_run_equals_clean_run(self) -> None:
        clean_path = os.path.join(self.dir, "clean.npy")
        self._run(FakeModel(), 0, {"fingerprint": "x", "done": {}}, clean_path)
        clean = np.load(clean_path)

        resumed_path = os.path.join(self.dir, "resumed.npy")
        state = {"fingerprint": "x", "done": {}}
        with self.assertRaises(Boom):
            self._run(FakeModel(fail_after=12), 0, state, resumed_path)

        done = state["done"]["V0"]
        self.assertGreater(done, 0, "nothing was checkpointed before the crash")
        self.assertLess(done, len(self.texts), "the fake did not actually crash")

        self._run(FakeModel(), done, state, resumed_path)
        np.testing.assert_array_equal(np.load(resumed_path), clean)

    def test_partial_rows_survive_the_crash_on_disk(self) -> None:
        path = os.path.join(self.dir, "partial.npy")
        state = {"fingerprint": "x", "done": {}}
        with self.assertRaises(Boom):
            self._run(FakeModel(fail_after=12), 0, state, path)
        self.assertTrue(os.path.exists(path))
        written = np.load(path)[: state["done"]["V0"]]
        self.assertTrue((np.linalg.norm(written, axis=1) > 0).all())

    def test_rerunning_a_finished_variant_is_a_no_op(self) -> None:
        path = os.path.join(self.dir, "done.npy")
        state = {"fingerprint": "x", "done": {}}
        self._run(FakeModel(), 0, state, path)
        before = np.load(path).copy()
        model = FakeModel()
        self._run(model, state["done"]["V0"], state, path)
        self.assertEqual(model.encoded, 0, "it re-encoded an already finished variant")
        np.testing.assert_array_equal(np.load(path), before)


def written(**done):
    return {"fingerprint_corpus": "C", "fingerprint_queries": "Q", "done": done}


class CheckpointStateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "ckpt.json")

    def tearDown(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_absent_checkpoint_starts_clean(self) -> None:
        state, invalid = load_checkpoint(self.path, "C", "Q", restart=False, out_dir=self.dir, n_rows=5002)
        self.assertEqual(state["done"], {})
        self.assertFalse(invalid)

    def test_matching_fingerprints_resume(self) -> None:
        save_checkpoint(self.path, written(V0=10, queries=59))
        state, invalid = load_checkpoint(self.path, "C", "Q", restart=False, out_dir=self.dir, n_rows=5002)
        self.assertEqual(state["done"]["V0"], 10)
        self.assertEqual(state["done"]["queries"], 59)
        self.assertFalse(invalid)

    def test_changed_corpus_refuses_rather_than_mixing(self) -> None:
        # A different seed, model or char cap makes the two halves of a
        # matrix incomparable, and nothing downstream could tell.
        save_checkpoint(self.path, written(V0=10))
        with self.assertRaises(SystemExit) as caught:
            load_checkpoint(self.path, "DIFFERENT", "Q", restart=False, out_dir=self.dir, n_rows=5002)
        self.assertIn("--restart", str(caught.exception))

    def test_a_bigger_gold_set_keeps_every_chunk_vector(self) -> None:
        # The whole point of splitting the fingerprint: adding questions is
        # how this experiment gains power, and it must not cost the hours
        # already spent embedding 5.002 chunks three ways.
        save_checkpoint(self.path, written(V0=5002, V1=5002, V2=5002, queries=59))
        state, invalid = load_checkpoint(self.path, "C", "Q_BIGGER", restart=False, out_dir=self.dir, n_rows=5002)
        self.assertTrue(invalid)
        self.assertEqual(state["done"]["V0"], 5002)
        self.assertEqual(state["done"]["V1"], 5002)
        self.assertEqual(state["done"]["V2"], 5002)
        self.assertNotIn("queries", state["done"], "stale query rows were kept")

    def test_rewording_one_question_also_invalidates_the_queries(self) -> None:
        # Same count, different text: index i would otherwise keep a vector
        # belonging to the old wording.
        save_checkpoint(self.path, written(V0=5002, queries=59))
        _, invalid = load_checkpoint(self.path, "C", "Q_REWORDED", restart=False, out_dir=self.dir, n_rows=5002)
        self.assertTrue(invalid)

    def test_restart_ignores_a_mismatched_checkpoint(self) -> None:
        save_checkpoint(self.path, written(V0=10))
        state, _ = load_checkpoint(self.path, "DIFFERENT", "Q", restart=True, out_dir=self.dir, n_rows=5002)
        self.assertEqual(state["done"], {})

    def _write_matrix(self, name: str, rows: int, dim: int = 4) -> None:
        np.save(os.path.join(self.dir, name), np.zeros((rows, dim), dtype="float32"))

    def test_npy_shape_reads_a_header_without_numpy(self) -> None:
        self._write_matrix("emb_V0.npy", 123, dim=7)
        self.assertEqual(npy_shape(os.path.join(self.dir, "emb_V0.npy")), (123, 7))
        self.assertIsNone(npy_shape(os.path.join(self.dir, "nope.npy")))

    def test_a_legacy_checkpoint_keeps_verified_chunk_matrices(self) -> None:
        # The real case this had to handle: the old single fingerprint folded
        # the question count into the corpus hash, so it can never equal the
        # new corpus hash. Refusing on that basis would delete the very hours
        # the split exists to protect.
        for variant in ("V0", "V1", "V2"):
            self._write_matrix(f"emb_{variant}.npy", 5002)
        save_checkpoint(
            self.path,
            {"fingerprint": "OLD", "done": {"V0": 5002, "V1": 5002, "V2": 5002, "queries": 59}},
        )
        state, invalid = load_checkpoint(
            self.path, "NEW_CORPUS_FP", "Q", restart=False, out_dir=self.dir, n_rows=5002
        )
        self.assertEqual(state["done"]["V0"], 5002)
        self.assertEqual(state["done"]["V2"], 5002)
        self.assertTrue(invalid, "queries cannot be trusted from the old format")
        self.assertNotIn("queries", state["done"])
        self.assertNotIn("fingerprint", state)
        self.assertEqual(state["fingerprint_corpus"], "NEW_CORPUS_FP")

    def test_a_legacy_checkpoint_with_a_wrong_sized_matrix_is_refused(self) -> None:
        # Adopting on trust would be worse than refusing: the rows would be
        # scored against the wrong chunks and nothing would say so.
        self._write_matrix("emb_V0.npy", 4000)
        self._write_matrix("emb_V1.npy", 5002)
        self._write_matrix("emb_V2.npy", 5002)
        save_checkpoint(
            self.path,
            {"fingerprint": "OLD", "done": {"V0": 5002, "V1": 5002, "V2": 5002}},
        )
        with self.assertRaises(SystemExit) as caught:
            load_checkpoint(
                self.path, "NEW", "Q", restart=False, out_dir=self.dir, n_rows=5002
            )
        self.assertIn("4000 rows", str(caught.exception))

    def test_a_legacy_checkpoint_missing_a_matrix_is_refused(self) -> None:
        self._write_matrix("emb_V0.npy", 5002)
        save_checkpoint(self.path, {"fingerprint": "OLD", "done": {"V0": 5002}})
        with self.assertRaises(SystemExit) as caught:
            load_checkpoint(
                self.path, "NEW", "Q", restart=False, out_dir=self.dir, n_rows=5002
            )
        self.assertIn("missing", str(caught.exception))

    def test_write_is_atomic(self) -> None:
        save_checkpoint(self.path, written(V0=1))
        save_checkpoint(self.path, written(V0=2))
        self.assertFalse(os.path.exists(self.path + ".tmp"))
        with open(self.path, encoding="utf-8") as handle:
            self.assertEqual(json.load(handle)["done"]["V0"], 2)


if __name__ == "__main__":
    unittest.main()
