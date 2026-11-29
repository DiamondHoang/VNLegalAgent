import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from lxml import etree

from processing import chunk_documents as c


class ChunkTests(unittest.TestCase):
    def chunks(self, source, title='Title'):
        return c.complete_chunks('test', source, {'title': title}, Counter())

    def assert_bounded(self, chunks):
        for chunk in chunks:
            if not chunk['hierarchy_path']:
                self.assertTrue(c.fits(chunk['content_text']))

    def test_hierarchy(self):
        long = 'Nội dung dài ' * 400
        chunks = self.chunks('<p>Chương I. Chung</p><p>Mục 1. Quy định</p>'
                             '<p>Tiểu mục 1. Chi tiết</p><p>Điều 1. Phạm vi</p>'
                             '<p>1. ' + long + '</p><p>a) Ngắn.</p>'
                             '<p>Điều 2. Khác</p><p>Riêng biệt.</p>')
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0]['content_text'], long.strip())
        self.assertEqual(chunks[1]['content_text'], 'Ngắn.')
        hierarchy = json.dumps(chunks[1]['hierarchy_path'], ensure_ascii=False)
        for level in c.HIERARCHY_LEVELS:
            self.assertIn(level, hierarchy)
        self.assertNotIn('khoản', json.dumps(chunks[2]['hierarchy_path'], ensure_ascii=False))
        self.assertIn('Phạm vi', hierarchy)

    def test_unstructured(self):
        text = ' '.join('word' + str(i) for i in range(1400))
        chunks = self.chunks('<p>PHỤ LỤC</p><p>' + text + '</p>')
        self.assert_bounded(chunks)
        self.assertEqual(c.normalize_text(' '.join(x['content_text'] for x in chunks)), 'PHỤ LỤC ' + text)
        merged = c.split_oversized([c.make_chunk('x', i, None, {}, t)
                                   for i, t in enumerate(['first', 'second'])], 'x')
        self.assertEqual(len(merged), 1)

    def test_tables(self):
        for value in [' '.join('v'+str(i) for i in range(1200)), '&<>' * 1800]:
            from html import escape
            source = '<table><tr><th>HEADER</th></tr><tr><td>' + escape(value) + '</td><td>END</td></tr></table>'
            parts = c.split_table(source)
            self.assertTrue(parts)
            visible = []
            for part in parts:
                self.assertTrue(c.fits(part))
                if part.startswith('<table'):
                    root = etree.fromstring(part.encode())
                    self.assertIn('HEADER', ''.join(root.itertext()))
                    visible.extend(root.xpath('.//td/text()'))
                    self.assertTrue(root.xpath('.//td/@data-col'))
                else:
                    visible.append(part)
            joined = c.normalize_text(' '.join(visible))
            if ' ' in value:
                self.assertEqual(joined, c.normalize_text(value + ' END'))
            else:
                # A token longer than the bound must span fragments.
                self.assertEqual(''.join(joined.split()), value + 'END')
        rows = ''.join('<tr><td>row%d</td></tr>' % i for i in range(200))
        self.assert_bounded(self.chunks('<table><tr><th>H</th></tr>' + rows + '</table>'))

    def test_fallback_and_sanitize(self):
        self.assertEqual(self.chunks('')[0]['content_text'], 'Title')
        self.assertEqual(self.chunks('<div>Visible</div>')[0]['content_text'], 'Visible')
        self.assertEqual(self.chunks('<p>Điều 1. Heading only</p>')[0]['content_text'], 'Điều 1. Heading only')
        self.assertEqual(self.chunks('<script>bad</script><p>Good<img src="x"></p>')[0]['content_text'], 'Good')
        with self.assertRaisesRegex(ValueError, 'test'):
            self.chunks('', '')

    def test_cli_repeatability(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            content, metadata = root/'content.parquet', root/'metadata.parquet'
            pq.write_table(pa.Table.from_pylist([{'id': 'a', 'content_html': '<p>Text</p>'}, {'id': 'b', 'content_html': '<p>Other</p>'}]), content)
            pq.write_table(pa.Table.from_pylist([{'id': 'a', 'title': 'A', 'loai_van_ban': ''}, {'id': 'b', 'title': 'B', 'loai_van_ban': ''}]), metadata)
            before = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (content, metadata)]
            outputs = []
            for i in range(2):
                output = root/f'out{i}.json'
                result = subprocess.run([sys.executable, str(c.ROOT/'processing/chunk_documents.py'), '--content', str(content), '--metadata', str(metadata), '--output', str(output), '--limit', '1'], check=True, capture_output=True, text=True)
                self.assertIn('documents=1', result.stdout)
                outputs.append(json.loads(output.read_text(encoding='utf-8')))
            self.assertEqual(outputs[0], outputs[1])
            self.assertEqual(len({x['chunk_id'] for x in outputs[0]}), len(outputs[0]))
            self.assertEqual(before, [hashlib.sha256(p.read_bytes()).hexdigest() for p in (content, metadata)])


if __name__ == '__main__':
    unittest.main()
