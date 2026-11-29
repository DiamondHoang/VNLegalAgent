import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from processing import embedding_common as c


def tokenizer():
    tok = Tokenizer(models.WordLevel({'<pad>': 0, '<unk>': 1, '<s>': 2, '</s>': 3, 'text': 4}, unk_token='<unk>'))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(single='<s> $A </s>', special_tokens=[('<s>', 2), ('</s>', 3)])
    return tok


class Session:
    def __init__(self, invalid=None):
        self.invalid = invalid
        self.feeds = []

    def get_inputs(self):
        return [SimpleNamespace(name=n, type='tensor(int64)') for n in ('input_ids', 'attention_mask')]

    def get_outputs(self):
        return [SimpleNamespace(name='hidden', shape=['batch', 'sequence', 1024])]

    def run(self, outputs, feed):
        self.feeds.append(feed)
        b, s = feed['input_ids'].shape
        values = np.ones((b, s, 1024), dtype=np.float32)
        if self.invalid == 'zero':
            values[:] = 0
        if self.invalid == 'nan':
            values[:] = np.nan
        if self.invalid == 'shape':
            return [values[:, :, :2]]
        return [values]


def encoder(_=None):
    return c.Encoder(Session(), tokenizer(), {'artifact': 'fixture'})


def row(n=0, hierarchy=None, content='text'):
    return dict(chunk_id=str(n), doc_id='doc', chunk_type='điểm', hierarchy_path=hierarchy or {}, content_text=content)


class EmbeddingTests(unittest.TestCase):
    def test_atomic_json_retries_windows_lock_and_preserves_old_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'checkpoint.json'
            target.write_text('{"completed":1}')
            replace = c.os.replace
            locked = PermissionError('locked')
            locked.winerror = 5
            calls = []

            def transient(source, dest):
                calls.append(source)
                if len(calls) < 3:
                    raise locked
                replace(source, dest)

            with patch.object(c.os, 'replace', side_effect=transient), patch.object(c.time, 'sleep'):
                c.atomic_json(target, {'completed': 2})
            self.assertEqual(json.loads(target.read_text())['completed'], 2)
            self.assertEqual(len(calls), 3)
            with patch.object(c.os, 'replace', side_effect=locked), patch.object(c.time, 'sleep'), self.assertRaises(PermissionError):
                c.atomic_json(target, {'completed': 3})
            self.assertEqual(json.loads(target.read_text())['completed'], 2)
            self.assertEqual(list(Path(folder).iterdir()), [target])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'chunks.json'
        self.source.write_text(json.dumps([row(i) for i in range(3)]), encoding='utf-8')

    def args(self, variant='V1', *extra):
        return c.parser(variant).parse_args(['--input', str(self.source), '--output', str(self.root / f'{variant}.jsonl'), *extra])

    def run_variant(self, variant='V1', extra=(), factory=encoder):
        with contextlib.redirect_stdout(io.StringIO()):
            return c.run(self.args(variant, *extra), variant, factory)

    def test_encoder_pooling_padding_batches_and_invalid_values(self):
        enc = encoder()
        for texts in (['text', 'text text'], ['text']):
            v = enc.embed(texts)
            self.assertEqual(v.shape, (len(texts), 1024))
            np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1)
        self.assertEqual(enc.session.feeds[0]['attention_mask'].tolist(), [[1, 1, 1, 0], [1, 1, 1, 1]])
        for kind in ('zero', 'nan', 'shape'):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                c.Encoder(Session(kind), tokenizer(), {}).embed(['text'])
        session = Session()
        session.get_inputs = lambda: [SimpleNamespace(name='bad', type='tensor(int64)')]
        with self.assertRaises(ValueError):
            c.Encoder(session, tokenizer(), {})

    def test_local_loader_and_token_capacity(self):
        folder = self.root / 'model'
        (folder / 'onnx').mkdir(parents=True)
        (folder / c.MODEL_FILE).write_bytes(b'fixture')
        (folder / c.GPU_MODEL_FILE).write_bytes(b'gpu-fixture')
        tokenizer().save(str(folder / 'tokenizer.json'))
        (folder / 'config.json').write_text('{"max_position_embeddings":8194}')
        (folder / 'tokenizer_config.json').write_text('{"model_max_length":8192}')
        args = self.args('V1', '--model-dir', str(folder))
        with patch('onnxruntime.get_available_providers', return_value=['CPUExecutionProvider']), patch('onnxruntime.InferenceSession', return_value=Session()) as session:
            enc = c.load_encoder(args)
            self.assertIn('tokenizer.json', enc.identity['artifacts'])
            self.assertEqual(session.call_args.kwargs['providers'], ['CPUExecutionProvider'])
            enc.embed(['text'])
        gpu_session = Session()
        gpu_session.get_providers = lambda: ['CUDAExecutionProvider', 'CPUExecutionProvider']
        with patch('onnxruntime.get_available_providers', return_value=['CUDAExecutionProvider', 'CPUExecutionProvider']), patch('onnxruntime.InferenceSession', return_value=gpu_session) as session:
            enc = c.load_encoder(args)
            self.assertEqual(enc.identity['weights'], 'FP32')
            self.assertEqual(session.call_args.kwargs['providers'][0], 'CUDAExecutionProvider')
        with patch('onnxruntime.get_available_providers', return_value=['CUDAExecutionProvider']), patch('onnxruntime.InferenceSession', side_effect=[RuntimeError('CUDA unavailable'), Session()]) as session:
            self.assertEqual(c.load_encoder(args).identity['weights'], 'INT8')
            self.assertEqual(session.call_count, 2)
        args.device = 'gpu'
        with patch('onnxruntime.get_available_providers', return_value=['CPUExecutionProvider']):
            with self.assertRaisesRegex(ValueError, 'GPU requested'):
                c.load_encoder(args)
        args.device = 'auto'
        args.max_length = 8193
        with self.assertRaisesRegex(ValueError, 'capacity'):
            c.load_encoder(args)
        session = Session()
        session.get_outputs = lambda: [SimpleNamespace(name='bad', shape=[1, 1024])]
        with self.assertRaises(ValueError):
            c.Encoder(session, tokenizer(), {})

    def test_streaming_validation_and_source_identity(self):
        self.assertEqual([r['chunk_id'] for r in c.selected_rows(self.source, 2)], ['0', '1'])
        original = c.digest(self.source)
        self.source.write_text('[{}]', encoding='utf-8')
        self.assertNotEqual(c.digest(self.source), original)
        with self.assertRaises(ValueError):
            list(c.selected_rows(self.source))
        for bad in ('{}', '[{},]', '[{}', '[{}] trailing', '[{} {}]'):
            self.source.write_text(bad, encoding='utf-8')
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                list(c.iter_rows(self.source))
        self.source.write_text(json.dumps([row(), row()]), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            list(c.selected_rows(self.source))
        with self.assertRaises(ValueError):
            self.run_variant(extra=('--limit', '0'))

    def test_rendering_and_token_boundaries(self):
        hierarchy = {'điều': {'nhãn': 'Điều 1', 'tiêu_đề': 'Chung', 'khoản': {'nhãn': 'Khoản 2', 'điểm': {'nhãn': 'Điểm a'}}}}
        r = row(hierarchy=hierarchy, content='  text\n')
        count = encoder().count_tokens
        text, reduced = c.render(r, 'V2', count, 100)
        self.assertEqual(text, 'Điều 1. Chung > Khoản 2 > Điểm a\n  text\n')
        self.assertFalse(reduced)
        self.assertEqual(c.render(r, 'V1', count, 100)[0], r['content_text'])
        self.assertEqual(c.render(row(), 'V2', count, 3), ('text', False))
        self.assertEqual(c.render(r, 'V2', count, 3), (r['content_text'], True))
        with self.assertRaisesRegex(ValueError, '0'):
            c.render(r, 'V1', count, 2)

    def test_independent_exports_completed_resume_and_metadata(self):
        source_hash = c.digest(self.source)
        a = self.run_variant('V1')
        b = self.run_variant('V2')
        self.assertEqual(a['comparison_identity'], b['comparison_identity'])
        first = (self.root / 'V1.jsonl').read_bytes()
        self.run_variant('V1')
        self.assertEqual((self.root / 'V1.jsonl').read_bytes(), first)
        rows1 = [json.loads(s) for s in first.splitlines()]
        rows2 = [json.loads(s) for s in (self.root / 'V2.jsonl').read_bytes().splitlines()]
        self.assertEqual([r['chunk_id'] for r in rows1], [r['chunk_id'] for r in rows2])
        self.assertEqual(rows1[0]['dense_vector'], rows2[0]['dense_vector'])
        self.assertEqual(rows1[0]['hierarchy_path'], {})
        self.assertEqual(a['completed'], a['selected'])
        self.assertGreater(a['chunks_per_second'], 0)
        self.assertEqual(c.digest(self.source), source_hash)

    def test_crash_tail_recovery_both_variants(self):
        real_atomic = c.atomic_json
        for variant in ('V1', 'V2'):
            def fail(path, value):
                if str(path).endswith('checkpoint.json') and value['completed'] == 2:
                    raise OSError('simulated power loss')
                real_atomic(path, value)
            with patch.object(c, 'atomic_json', side_effect=fail), self.assertRaises(OSError):
                self.run_variant(variant)
            self.run_variant(variant)
            exported = [json.loads(s) for s in (self.root / f'{variant}.jsonl').read_text().splitlines()]
            self.assertEqual([r['chunk_id'] for r in exported], ['0', '1', '2'])

    def test_resume_rejects_changes_and_corruption_without_mutation(self):
        self.run_variant()
        out = self.root / 'V1.jsonl'
        saved = out.read_bytes()
        for extra in (('--limit', '2'), ('--max-length', '100')):
            with self.assertRaisesRegex(ValueError, 'Incompatible'):
                self.run_variant(extra=extra)
            self.assertEqual(out.read_bytes(), saved)
        enc = encoder()
        enc.identity = {'artifact': 'changed'}
        with self.assertRaises(ValueError):
            self.run_variant(factory=lambda _: enc)
        self.source.write_text(self.source.read_text() + ' ', encoding='utf-8')
        with self.assertRaises(ValueError):
            self.run_variant()
        self.source.write_text(self.source.read_text()[:-1], encoding='utf-8')
        out.write_bytes(b'x' + saved[1:])
        with self.assertRaisesRegex(ValueError, 'corrupt'):
            self.run_variant()
        out.write_bytes(saved[:10])
        with self.assertRaises(ValueError):
            self.run_variant()

    def test_collisions_locks_restart_and_missing_state(self):
        self.run_variant('V1')
        self.run_variant('V2')
        v2 = (self.root / 'V2.jsonl').read_bytes()
        self.run_variant(extra=('--restart',))
        self.assertEqual((self.root / 'V2.jsonl').read_bytes(), v2)
        original = self.source.read_bytes()
        with self.assertRaisesRegex(ValueError, 'collision'):
            self.run_variant(extra=('--restart', '--checkpoint', str(self.source)))
        self.assertEqual(self.source.read_bytes(), original)
        with self.assertRaises(ValueError):
            self.run_variant('V1', extra=('--restart', '--output', str(self.root / 'V2.jsonl')))
        with self.assertRaisesRegex(ValueError, 'Metadata'):
            self.run_variant('V1', extra=('--metadata', str(self.root / 'V2.metadata.json')))
        lock = Path(str(self.root / 'V1.jsonl') + '.lock')
        with c.run_lock(lock), self.assertRaisesRegex(ValueError, 'lock'):
            self.run_variant()
        (self.root / 'V1.checkpoint.json').unlink()
        with self.assertRaisesRegex(ValueError, 'without checkpoint'):
            self.run_variant()

    def test_overflow_does_not_commit_partial_batch(self):
        self.source.write_text(json.dumps([row(0), row(1, content='text text text')]), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '1'):
            self.run_variant(extra=('--max-length', '3', '--batch-size', '2'))
        self.assertEqual((self.root / 'V1.jsonl').stat().st_size, 0)

    def test_cli_from_other_directory(self):
        for variant in ('v1', 'v2'):
            command = c.ROOT / f'processing/embed_document_chunks_{variant}.py'
            result = subprocess.run([sys.executable, str(command), '--help'], cwd=self.root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('--model-dir', result.stdout)
            # Inject a deterministic encoder without adding a fake mode to the product CLI.
            code = "import sys; sys.path.insert(0, sys.argv[1]); from processing import embedding_common as c; from tests.test_embedding import encoder; c.load_encoder=encoder; c.run(c.parser(sys.argv[2]).parse_args(sys.argv[3:]), sys.argv[2], encoder)"
            result = subprocess.run([sys.executable, '-c', code, str(c.ROOT), variant.upper(), '--input', str(self.source), '--output', str(self.root / f'{variant}.jsonl'), '--limit', '2'], cwd=self.root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(len((self.root / f'{variant}.jsonl').read_bytes().splitlines()), 2)


if __name__ == '__main__':
    unittest.main()
