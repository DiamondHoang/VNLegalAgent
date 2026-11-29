"""Shared CPU embedding runner. No dependency on the sibling project."""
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


class Encoder:
    def __init__(self, session, tokenizer, encoder_identity):
        self.session, self.tokenizer, self.identity = session, tokenizer, encoder_identity
        tokenizer.no_truncation()
        tokenizer.no_padding()
        inputs = session.get_inputs()
        self.names = {i.name for i in inputs}
        if not {'input_ids', 'attention_mask'} <= self.names or self.names - {'input_ids', 'attention_mask', 'token_type_ids'}:
            raise ValueError('Unsupported ONNX input signature')
        if any(i.type != 'tensor(int64)' for i in inputs):
            raise ValueError('Expected int64 ONNX inputs')
        outputs = session.get_outputs()
        candidates = [o for o in outputs if len(o.shape) == 3 and o.shape[-1] == 1024]
        if len(candidates) != 1:
            raise ValueError('Expected one token hidden-state output with dimension 1024')
        self.output_name = candidates[0].name

    def count_tokens(self, text):
        return len(self.tokenizer.encode(text).ids)

    def embed(self, texts):
        import numpy as np
        enc = self.tokenizer.encode_batch(texts)
        width = max(len(e.ids) for e in enc)
        pad = self.tokenizer.token_to_id('<pad>')
        if pad is None:
            raise ValueError('Missing XLM-R padding token')
        feeds = {
            'input_ids': np.array([e.ids + [pad] * (width - len(e.ids)) for e in enc], dtype=np.int64),
            'attention_mask': np.array([[1] * len(e.ids) + [0] * (width - len(e.ids)) for e in enc], dtype=np.int64),
            'token_type_ids': np.array([e.type_ids + [0] * (width - len(e.ids)) for e in enc], dtype=np.int64),
        }
        hidden = self.session.run([self.output_name], {k: feeds[k] for k in self.names})[0]
        if hidden.shape != (len(texts), width, 1024):
            raise ValueError('Invalid hidden-state shape')
        vectors = hidden[:, 0, :].astype(np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(vectors).all() or not np.isfinite(norms).all() or (norms <= 0).any():
            raise ValueError('Invalid embedding values or norm')
        vectors /= norms
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
            raise ValueError('Embedding normalization failed')
        return vectors


def load_encoder(args):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    from huggingface_hub import snapshot_download
    device = getattr(args, 'device', 'auto')
    available = ort.get_available_providers()
    use_gpu = device != 'cpu' and 'CUDAExecutionProvider' in available
    if device == 'gpu' and not use_gpu:
        raise ValueError('GPU requested but CUDAExecutionProvider is unavailable; install compatible onnxruntime-gpu and CUDA/cuDNN')
    if use_gpu and args.model_dir and not (args.model_dir / GPU_MODEL_FILE).is_file():
        if device == 'gpu':
            raise ValueError(f'GPU requires {GPU_MODEL_FILE} in --model-dir')
        print(f'GPU model {GPU_MODEL_FILE} missing locally; using CPU INT8', flush=True)
        use_gpu = False
    model_file = GPU_MODEL_FILE if use_gpu else MODEL_FILE
    if args.model_dir:
        folder = args.model_dir.resolve()
        revision = None
    else:
        folder = Path(snapshot_download(MODEL, revision=args.revision, cache_dir=args.cache_dir,
                                       allow_patterns=[model_file, 'tokenizer.json', 'config.json', 'tokenizer_config.json']))
        revision = folder.name
    files = [model_file, 'tokenizer.json', 'config.json', 'tokenizer_config.json']
    hashes = {name: digest(folder / name) for name in files}
    config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
    tok_config = json.loads((folder / 'tokenizer_config.json').read_text(encoding='utf-8'))
    capacity = min(8192, config.get('max_position_embeddings', 8194) - 2, tok_config.get('model_max_length', 8192))
    if args.max_length > capacity:
        raise ValueError(f'Token limit exceeds model capacity {capacity}')
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.threads
    opts.enable_mem_pattern = False
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if use_gpu else ['CPUExecutionProvider']
    try:
        if use_gpu:
            ort.preload_dlls()
        session = ort.InferenceSession(str(folder / model_file), opts, providers=providers)
        if use_gpu and 'CUDAExecutionProvider' not in session.get_providers():
            raise RuntimeError('CUDA provider failed to initialize')
    except Exception as exc:
        if not use_gpu or device == 'gpu':
            raise
        print(f'GPU initialization failed ({exc}); using CPU INT8', flush=True)
        from copy import copy
        cpu_args = copy(args)
        cpu_args.device = 'cpu'
        return load_encoder(cpu_args)
    print(f'Embedding backend: {"CUDA FP32 (CPU fallback for unsupported ops)" if use_gpu else "CPU INT8"}', flush=True)
    model_identity = {'repository': MODEL, 'revision': revision, 'artifacts': hashes,
                      'pooling': 'CLS', 'normalization': 'L2', 'dimensions': 1024, 'weights': 'FP32' if use_gpu else 'INT8'}
    return Encoder(session, Tokenizer.from_file(str(folder / 'tokenizer.json')), model_identity)


def parser(variant):
    p = argparse.ArgumentParser(description=f'{variant}: BGE-M3 INT8 dense embeddings on CPU')
    p.add_argument('--input', type=Path, default=ROOT / 'data/processed/document_chunks.json')
    p.add_argument('--output', type=Path, default=ROOT / f'data/processed/document_chunk_embeddings.{variant}.jsonl')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--metadata', type=Path)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--device', choices=('auto', 'cpu', 'gpu'), default='auto',
                   help='auto: CUDA FP32 when available, otherwise CPU INT8; gpu requires CUDA')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--max-length', type=int, default=8192)
    p.add_argument('--limit', type=int)
    p.add_argument('--model-dir', type=Path)
    p.add_argument('--cache-dir', type=Path, default=ROOT / 'data/models')
    p.add_argument('--revision', default='main')
    p.add_argument('--restart', action='store_true')
    return p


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


def run(args, variant, encoder_factory=load_encoder):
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


def main(variant):
    args = parser(variant).parse_args()
    try:
        run(args, variant)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
