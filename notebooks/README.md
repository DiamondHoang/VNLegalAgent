# BGE-M3 Embedding on Colab and Kaggle

## Google Colab

1. Create `training` in **My Drive** and upload the files below. For a different Drive folder, edit `TRAINING_DIR` in the notebook.

   ```text
   My Drive/
     training/
       embed_kaggle.py
       requirements-kaggle.txt
       document_chunks.zip
   ```

   Copy [embed_kaggle.py](kaggle/embed_kaggle.py) and [requirements-kaggle.txt](kaggle/requirements-kaggle.txt) from this repository. The ZIP must contain a single `document_chunks.json` in JSON-array format. To use the JSON directly, upload it and set `DATA = TRAINING_DIR / "document_chunks.json"`. If the ZIP has multiple candidates, set `ZIP_MEMBER` to the exact member path.

2. Upload [embed-colab.ipynb](colab/embed-colab.ipynb) via **File > Upload notebook** in Colab. Under **Runtime > Change runtime type**, select a **T4 GPU** or newer.
3. Run the cells in order and authorize the Drive mount. Choose `VARIANT = "V1"` for content only or `"V2"` for hierarchy plus content. Start with `BATCH_SIZE = 4`, lowering it to 2 or 1 if GPU memory runs out. Set `LIMIT = 16` for a smoke run with separate output files.

The JSONL, checkpoint, and metadata are saved under `My Drive/training/outputs/`. Temporary input extraction and the model cache use Colab's local disk.

To resume, run the notebook with the same input content, variant, limit, model revision, and package versions. Keep the JSONL and checkpoint together. Batch size can change. If a disconnected runtime leaves a `.jsonl.lock` file, verify the previous process has stopped before removing that lock from Drive. Use a separate output path for changed inputs or model settings.

## Kaggle

Notebooks: [V1](kaggle/embed-v1.ipynb) and [V2](kaggle/embed-v2.ipynb).

Standalone script for **V1** (content only) or **V2** (hierarchy + content).
Uses bitsandbytes INT8 linear layers on GPU, with FP16 for other layers.

### Setup

1. Upload `embed_kaggle.py`, `requirements-kaggle.txt`, and your chunks ZIP as Kaggle Dataset inputs, then attach them with **Add Input**.
2. Enable **Internet** and select **GPU T4** or newer. P100 is unsupported.
3. Install dependencies, keeping Kaggle's preinstalled CUDA PyTorch:

```python
%pip install -r /kaggle/input/your-script/requirements-kaggle.txt
```

Restart the kernel if libraries were already imported. Copy actual file paths from the Input panel.

The notebooks include a cell that builds `/kaggle/working/document_chunks.zip` from an attached raw JSON file. If you attached a ZIP, skip that cell and point `ZIP_PATH` in the embedding cell directly at the ZIP under `/kaggle/input`.

### Run

```python
import subprocess
import sys

VARIANT = 'V2'  # V1 or V2
BATCH_SIZE = 4
SCRIPT = '/kaggle/input/your-script/embed_kaggle.py'
ZIP_PATH = '/kaggle/input/your-chunks/document_chunks.zip'

subprocess.run([
    sys.executable, '-u', SCRIPT,
    '--variant', VARIANT,
    '--zip', ZIP_PATH,
    '--batch-size', str(BATCH_SIZE),
], check=True)
```

- ZIP must contain one `document_chunks.json` in the project's JSON-array format. Use `--zip-member folder/file.json` to select a specific member.
- Start with batch 4; reduce to 2 or 1 if GPU memory runs out.
- `--gpu-id 0` selects one GPU. A second process can use `--gpu-id 1` with a separate output.
- For a smoke run, add `--limit 16 --output /kaggle/working/smoke.V2.jsonl`.

### Output and Resume

Outputs: `/kaggle/working/document_chunk_embeddings.V1.*` or `V2.*`:
JSONL vectors, checkpoint, and metadata. Vectors have 1,024 dimensions and are L2 normalized; content is never silently truncated.

Rerun the same command to resume. Batch size may change; input, variant, limit, model revision, and library versions must match. Use a new output when changing these settings. `--restart` erases the selected output and state.

Download or save outputs before ending the session. To resume in a new session, restore both JSONL and checkpoint to writable output paths. **Save & Run All starts a new run** and does not automatically inherit the current session's checkpoint.

### Export large outputs

1. Once embedding finishes, run only the final export cell with `PART = 0`. It checks the JSONL against its completion metadata, removes the generated input copies from `/kaggle/working`, and verifies the ZIP it creates. Each ZIP contains up to 1 GiB of the original JSONL before compression.
2. Download the ZIP from the cell link or **Output**. Confirm the download completed and the file size matches the byte count printed by the cell.
3. Increase `PART` by one and rerun only the export cell. This removes the earlier ZIPs from Kaggle to make space. Keep the downloaded ZIPs on your machine and the original JSONL on Kaggle until the merge succeeds.
4. Repeat until you have all parts. The export cell prints the expected size of the merged JSONL.

Run the following Python code **on your machine**. Set `parts_dir` to the folder containing the ZIPs and run from the directory where you want the reconstructed JSONL. Allow enough free space for the full JSONL alongside the downloaded ZIPs. Use the variant that matches your files.

```python
from pathlib import Path
from shutil import copyfileobj, disk_usage
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

parts_dir = Path.home() / "Downloads"
output = Path("document_chunk_embeddings.V1.jsonl")
parts = sorted(parts_dir.glob(f"{output.name}.part*-of-*.zip"))
if not parts:
    raise RuntimeError("No ZIP parts found.")

total = int(parts[0].stem.rsplit("-of-", 1)[1])
expected_parts = [
    parts_dir / f"{output.name}.part{i:03d}-of-{total:03d}.zip"
    for i in range(total)
]
if parts != expected_parts:
    raise RuntimeError("ZIP parts are missing or have unexpected names.")
if output.exists():
    raise FileExistsError(output)

expected_size = 0
for index, part in enumerate(parts):
    with ZipFile(part) as z:
        member, = z.infolist()
        if member.filename != part.stem or not 0 < member.file_size <= 1024**3:
            raise RuntimeError(f"Unexpected ZIP contents: {part.name}")
        if index < total - 1 and member.file_size != 1024**3:
            raise RuntimeError(f"Incomplete ZIP part: {part.name}")
        expected_size += member.file_size

if disk_usage(output.parent).free < expected_size:
    raise RuntimeError(f"Need {expected_size:,} free bytes to merge the ZIPs.")

with NamedTemporaryFile(dir=output.parent, suffix=".jsonl.tmp", delete=False) as target:
    temporary = Path(target.name)
    try:
        for part in parts:
            with ZipFile(part) as z, z.open(part.stem) as source:
                copyfileobj(source, target, length=4 * 1024**2)
        target.close()
        if temporary.stat().st_size != expected_size:
            raise RuntimeError("Merged JSONL size does not match the ZIP contents.")
        temporary.rename(output)
    finally:
        target.close()
        temporary.unlink(missing_ok=True)

print(f"{output.resolve()} ({expected_size:,} bytes)")
```
