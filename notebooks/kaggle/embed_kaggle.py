"""Standalone Kaggle runner: bundled project streaming/rendering/checkpoint helpers."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import itertools
import json
import os
from pathlib import Path
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'Xenova/bge-m3'
MODEL_FILE = 'onnx/model_int8.onnx'
GPU_MODEL_FILE = 'onnx/model.onnx'
LEVELS = ('chương', 'mục', 'tiểu_mục', 'điều', 'khoản', 'điểm')


def digest(path, size=None):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while size is None or size > 0:
            block = f.read(min(size, 1 << 20) if size is not None else 1 << 20)
            if not block:
                if size:
                    raise ValueError('Output shorter than committed offset')
                break
            h.update(block)
            if size is not None:
                size -= len(block)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as f:
            name = f.name
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        # Windows scanners/readers can briefly deny replacement even after our
        # temporary file is closed. Keep the old checkpoint until replace wins.
        for attempt in range(8):
            try:
                os.replace(name, path)
                break
            except PermissionError as exc:
                if getattr(exc, 'winerror', None) not in (5, 32, 33) or attempt == 7:
                    raise
                time.sleep(min(0.05 * 2 ** attempt, 0.5))
    finally:
        if name and Path(name).exists():
            Path(name).unlink()


def iter_rows(path):
    """Strict streaming JSON array reader; memory scales with largest record."""
    decoder = json.JSONDecoder()
    with Path(path).open(encoding='utf-8') as f:
        buf = ''
        eof = False

        def fill():
            nonlocal buf, eof
            part = f.read(1 << 16)
            eof = not part
            buf += part

        def whitespace():
            nonlocal buf
            while True:
                buf = buf.lstrip()
                if buf or eof:
                    return
                fill()

        whitespace()
        if not buf.startswith('['):
            raise ValueError('Input must be a JSON array')
        buf = buf[1:]
        first = True
        while True:
            whitespace()
            if buf.startswith(']'):
                buf = buf[1:]
                break
            if not first:
                if not buf.startswith(','):
                    raise ValueError('Expected comma or array end')
                buf = buf[1:]
                whitespace()
            while True:
                try:
                    row, end = decoder.raw_decode(buf)
                    break
                except json.JSONDecodeError:
                    if eof:
                        raise ValueError('Malformed or incomplete chunk array') from None
                    fill()
            if not isinstance(row, dict):
                raise ValueError('Chunk must be an object')
            buf = buf[end:]
            first = False
            yield row
        whitespace()
        if buf:
            raise ValueError('Trailing data after array')


def selected_rows(path, limit=None):
    seen = set()
    for row in itertools.islice(iter_rows(path), limit):
        for key in ('chunk_id', 'doc_id', 'chunk_type', 'hierarchy_path', 'content_text'):
            if key not in row:
                raise ValueError(f'Missing chunk field: {key}')
        if not isinstance(row['chunk_id'], str) or not row['chunk_id']:
            raise ValueError('chunk_id must be a nonempty string')
        if row['chunk_id'] in seen:
            raise ValueError(f'Duplicate chunk ID: {row["chunk_id"]}')
        seen.add(row['chunk_id'])
        if not isinstance(row['content_text'], str) or not isinstance(row['hierarchy_path'], dict):
            raise ValueError(f'Invalid content/hierarchy: {row["chunk_id"]}')
        yield row


def hierarchy_labels(node):
    labels = []
    while isinstance(node, dict):
        label = node.get('nhãn', '')
        title = node.get('tiêu_đề', '')
        if isinstance(label, str) and label.strip():
            labels.append(label.strip() + ('. ' + title.strip() if isinstance(title, str) and title.strip() else ''))
        node = next((node[k] for k in LEVELS if isinstance(node.get(k), dict)), None)
    return labels


def render(row, variant, count_tokens, max_length):
    content = row['content_text']
    if count_tokens(content) > max_length:
        raise ValueError(f'Content exceeds token limit: {row["chunk_id"]}')
    labels = hierarchy_labels(row['hierarchy_path']) if variant == 'V2' else []
    reduced = False
    while labels:
        text = ' > '.join(labels) + '\n' + content
        if count_tokens(text) <= max_length:
            return text, reduced
        labels.pop(0)
        reduced = True
    return content, reduced








def paths_for(args):
    args.input = args.input.resolve()
    args.output = args.output.resolve()
    args.checkpoint = (args.checkpoint or args.output.with_suffix('.checkpoint.json')).resolve()
    args.metadata = (args.metadata or args.output.with_suffix('.metadata.json')).resolve()
    lock = Path(str(args.output) + '.lock')
    paths = [args.input, args.output, args.checkpoint, args.metadata, lock]
    for i, path in enumerate(paths):
        for other in paths[:i]:
            if path == other or (path.exists() and other.exists() and os.path.samefile(path, other)):
                raise ValueError('Input/output/state path collision')
            if path in other.parents or other in path.parents:
                raise ValueError('Input/output/state paths cannot contain one another')
    return lock


@contextmanager
def run_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise ValueError(f'Writer lock exists: {path}; check owner before removing stale lock') from None
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump({'pid': os.getpid(), 'created': time.time()}, f)
        yield
    finally:
        path.unlink()


def run(args, variant, encoder_factory):
    for key in ('batch_size', 'threads', 'max_length', 'limit'):
        value = getattr(args, key)
        if value is not None and value < 1:
            raise ValueError(f'{key} must be positive')
    lock = paths_for(args)
    source_hash = digest(args.input)
    selected = sum(1 for _ in selected_rows(args.input, args.limit))
    encoder = encoder_factory(args)
    common = {'source_sha256': source_hash, 'limit': args.limit, 'encoder': encoder.identity,
              'max_length': args.max_length, 'content_policy': 'preserve-or-fail', 'schema': 1}
    signature = identity({**common, 'variant': variant, 'renderer': 1})
    with run_lock(lock):
        state_files = (args.output, args.checkpoint, args.metadata)
        if args.metadata.exists():
            existing_metadata = json.loads(args.metadata.read_text(encoding='utf-8'))
            if existing_metadata.get('variant') != variant:
                raise ValueError('Metadata target belongs to another variant')
        if args.restart:
            # Refuse resetting artifacts identified as belonging to another variant.
            for state_path in (args.checkpoint, args.metadata):
                if state_path.exists() and json.loads(state_path.read_text(encoding='utf-8')).get('variant') != variant:
                    raise ValueError('Restart target belongs to another variant')
            if args.output.exists() and args.output.stat().st_size:
                with args.output.open(encoding='utf-8') as f:
                    if json.loads(f.readline()).get('variant') != variant:
                        raise ValueError('Restart output belongs to another variant')
            for path in state_files:
                path.unlink(missing_ok=True)
        if args.checkpoint.exists():
            state = json.loads(args.checkpoint.read_text(encoding='utf-8'))
            if state.get('signature') != signature:
                raise ValueError('Incompatible checkpoint: source, selection, variant, or encoder changed')
            if not args.output.exists() or digest(args.output, state['offset']) != state['output_sha256']:
                raise ValueError('Committed output is missing or corrupt')
            with args.output.open('rb') as f:
                count = 0
                while f.tell() < state['offset']:
                    line = f.readline()
                    if not line.endswith(b'\n'):
                        raise ValueError('Invalid committed JSONL boundary')
                    json.loads(line)
                    count += 1
                if f.tell() != state['offset'] or count != state['completed'] or count > selected:
                    raise ValueError('Invalid committed row count')
        else:
            if any(p.exists() for p in state_files):
                raise ValueError('Existing artifacts without checkpoint; use explicit --restart')
            state = {'signature': signature, 'variant': variant, 'completed': 0, 'offset': 0,
                     'output_sha256': hashlib.sha256(b'').hexdigest(), 'inference_seconds': 0., 'prefix_reduced': 0}
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.touch()
            atomic_json(args.checkpoint, state)
        with args.output.open('r+b') as f:
            f.truncate(state['offset'])
            f.seek(state['offset'])
            running_hash = hashlib.sha256()
            with args.output.open('rb') as committed:
                for block in iter(lambda: committed.read(1 << 20), b''):
                    running_hash.update(block)
            rows = itertools.islice(selected_rows(args.input, args.limit), state['completed'], None)
            while batch := list(itertools.islice(rows, args.batch_size)):
                rendered = [render(r, variant, encoder.count_tokens, args.max_length) for r in batch]
                start = time.perf_counter()
                vectors = encoder.embed([text for text, _ in rendered])
                elapsed = time.perf_counter() - start
                payload = b''.join((json.dumps({**row, 'dense_vector': vec.tolist(), 'variant': variant}, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8') for row, vec in zip(batch, vectors, strict=True))
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
                running_hash.update(payload)
                state.update(completed=state['completed'] + len(batch), offset=f.tell(),
                             output_sha256=running_hash.hexdigest(),
                             inference_seconds=state['inference_seconds'] + elapsed,
                             prefix_reduced=state['prefix_reduced'] + sum(reduced for _, reduced in rendered))
                atomic_json(args.checkpoint, state)
                print(f'{variant}: {state["completed"]}/{selected} chunks', flush=True)
        metadata = {**state, 'comparison_identity': identity(common), 'configuration': common,
                    'selected': selected, 'batch_size': args.batch_size, 'threads': args.threads,
                    'chunks_per_second': state['completed'] / state['inference_seconds'] if state['inference_seconds'] else 0,
                    'output': str(args.output), 'checkpoint': str(args.checkpoint), 'metadata': str(args.metadata)}
        atomic_json(args.metadata, metadata)
        print(json.dumps(metadata, ensure_ascii=False, indent=2))
        return metadata



# Kaggle adapter. The streaming/checkpoint helpers above are a bundled snapshot
# of processing/embedding_common.py so this single file works without the repo.
def zip_input(archive, member, work_dir):
    """Copy only the chosen JSON member, never extract archive paths."""
    import shutil
    import zipfile
    work_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        matches = [i for i in z.infolist() if not i.is_dir() and
                   (i.filename == member if member else Path(i.filename).name == 'document_chunks.json')]
        if len(matches) != 1:
            raise ValueError('ZIP must contain exactly one document_chunks.json; use --zip-member for an exact member path')
        destination = work_dir / 'document_chunks.json'
        with tempfile.NamedTemporaryFile(dir=work_dir, delete=False) as f:
            temporary = Path(f.name)
            try:
                with z.open(matches[0]) as source:
                    shutil.copyfileobj(source, f, length=1 << 20)
            except BaseException:
                f.close()
                temporary.unlink(missing_ok=True)
                raise
        try:
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    return destination


class KaggleInt8Encoder:
    def __init__(self, args):
        import importlib.metadata
        import torch
        from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
        if not torch.cuda.is_available():
            raise ValueError('CUDA GPU required. Enable GPU T4 in Kaggle Notebook settings.')
        if not 0 <= args.gpu_id < torch.cuda.device_count():
            raise ValueError('Invalid --gpu-id')
        if torch.cuda.get_device_capability(args.gpu_id) < (7, 5):
            raise ValueError('bitsandbytes LLM.int8 requires Turing/T4 or newer; Kaggle P100 is unsupported')
        self.torch = torch
        self.device = torch.device(f'cuda:{args.gpu_id}')
        self.tokenizer = AutoTokenizer.from_pretrained(
            'BAAI/bge-m3', revision=args.revision, cache_dir=args.cache_dir)
        self.model = AutoModel.from_pretrained(
            'BAAI/bge-m3', revision=args.revision, cache_dir=args.cache_dir,
            quantization_config=BitsAndBytesConfig(load_in_8bit=True),
            device_map={'': args.gpu_id}, torch_dtype=torch.float16,
            attn_implementation='sdpa').eval()
        import bitsandbytes as bnb
        if not any(isinstance(m, bnb.nn.Linear8bitLt) for m in self.model.modules()):
            raise ValueError('Model contains no INT8 linear layers; refusing unquantized execution')
        if any(p.device != self.device for p in self.model.parameters()):
            raise ValueError('Model is not entirely on the requested CUDA GPU')
        capacity = min(8192, self.model.config.max_position_embeddings - 2,
                       self.tokenizer.model_max_length)
        if args.max_length > capacity:
            raise ValueError(f'Token limit exceeds model capacity {capacity}')
        self.identity = {
            'repository': 'BAAI/bge-m3', 'revision': self.model.config._commit_hash,
            'tokenizer_sha256': hashlib.sha256(self.tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
            'pooling': 'CLS', 'normalization': 'L2', 'dimensions': 1024,
            'weights': 'bitsandbytes-LLM.int8 (other layers FP16)',
            'quantization': self.model.config.quantization_config.to_dict(),
            'packages': {name: importlib.metadata.version(name) for name in
                         ('torch', 'transformers', 'bitsandbytes', 'accelerate')},
        }
        print(f'GPU: {torch.cuda.get_device_name(args.gpu_id)}; BGE-M3 INT8 linear layers / FP16 other layers', flush=True)

    def count_tokens(self, text):
        return len(self.tokenizer.encode(text, truncation=False))

    def embed(self, texts):
        torch = self.torch
        inputs = self.tokenizer(texts, padding=True, truncation=False, return_tensors='pt').to(self.device)
        try:
            with torch.inference_mode():
                hidden = self.model(**inputs).last_hidden_state
                vectors = hidden[:, 0, :].float()
                norms = vectors.norm(dim=1, keepdim=True)
                if vectors.shape != (len(texts), 1024) or not torch.isfinite(vectors).all() or not torch.isfinite(norms).all() or (norms <= 0).any():
                    raise ValueError('Invalid GPU embeddings')
                vectors = vectors / norms
                return vectors.cpu().numpy()
        except torch.cuda.OutOfMemoryError as exc:
            raise ValueError('GPU out of memory. Resume with a smaller --batch-size; no content is truncated.') from exc


def kaggle_main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--metadata', type=Path)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--max-length', type=int, default=8192)
    p.add_argument('--limit', type=int)
    p.add_argument('--revision', default='main')
    p.add_argument('--cache-dir', type=Path, default=Path('/kaggle/working/model-cache'))
    p.add_argument('--restart', action='store_true')
    p.set_defaults(threads=1, model_dir=None, device='gpu')
    p.description = 'Standalone Kaggle BGE-M3 INT8 CUDA embedding from ZIP (V1 or V2)'
    p.add_argument('--variant', choices=('V1', 'V2', 'v1', 'v2'), required=True)
    p.add_argument('--zip', type=Path, required=True, help='ZIP containing document_chunks.json')
    p.add_argument('--zip-member', help='Exact JSON member path when archive is ambiguous')
    p.add_argument('--work-dir', type=Path, default=Path('/kaggle/working/embedding-input'))
    p.add_argument('--gpu-id', type=int, default=0, help='One GPU is used; no automatic multi-GPU sharding')
    p.set_defaults(output=None, batch_size=4, cache_dir=Path('/kaggle/working/model-cache'))
    args = p.parse_args(argv)
    variant = args.variant.upper()
    if args.output is None:
        args.output = Path(f'/kaggle/working/document_chunk_embeddings.{variant}.jsonl')
    args.input = zip_input(args.zip, args.zip_member, args.work_dir)
    try:
        return run(args, variant, KaggleInt8Encoder)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == '__main__':
    kaggle_main()
