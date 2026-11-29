import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from notebooks.kaggle import embed_kaggle as k
from processing import embedding_common as common
from tests.test_embedding import encoder, row


class KaggleEmbeddingTests(unittest.TestCase):
    def test_zip_variants_batching_resume_and_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / 'chunks.zip'
            rows = [row(i, hierarchy={'điều': {'nhãn': 'Điều 1'}}) for i in range(3)]
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr('../nested/document_chunks.json', json.dumps(rows, ensure_ascii=False))
                z.writestr('../unwanted.txt', 'not extracted')
            for variant in ('V1', 'V2'):
                output = root / f'{variant}.jsonl'
                argv = ['--variant', variant, '--zip', str(archive), '--work-dir', str(root / 'input'),
                        '--output', str(output), '--batch-size', '2']
                with patch.object(k, 'KaggleInt8Encoder', encoder), contextlib.redirect_stdout(io.StringIO()):
                    first = k.kaggle_main(argv)
                    saved = output.read_bytes()
                    second = k.kaggle_main(argv + ['--batch-size', '1'])
                self.assertEqual(first['completed'], 3)
                self.assertEqual(second['completed'], 3)
                self.assertEqual(output.read_bytes(), saved)
                self.assertEqual([json.loads(s)['variant'] for s in saved.splitlines()], [variant] * 3)
                for r in rows:
                    self.assertEqual(k.render(r, variant, len, 8192), common.render(r, variant, len, 8192))
            self.assertFalse((root / 'unwanted.txt').exists())

    def test_ambiguous_zip_requires_explicit_member(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / 'chunks.zip'
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr('a/document_chunks.json', '[]')
                z.writestr('b/document_chunks.json', '[{}]')
            with self.assertRaisesRegex(ValueError, '--zip-member'):
                k.zip_input(archive, None, root / 'work')
            selected = k.zip_input(archive, 'a/document_chunks.json', root / 'work')
            self.assertEqual(selected.read_text(), '[]')


if __name__ == '__main__':
    unittest.main()
