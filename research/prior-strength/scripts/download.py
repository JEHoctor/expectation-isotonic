"""Download the whole CalArena dataset into the Hugging Face cache, if the disk can hold it."""

import shutil
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

files = HfApi().dataset_info("probkit/CalArena", files_metadata=True).siblings
total = sum(f.size or 0 for f in files)
free = shutil.disk_usage(Path.home()).free
for f in files:
    print(f"{(f.size or 0) / 1e6:10.1f} MB  {f.rfilename}")
print(f"total {total / 1e9:.2f} GB, free {free / 1e9:.1f} GB", flush=True)
if free < 2 * total:
    raise SystemExit("not enough free disk space")
print("downloaded to", snapshot_download("probkit/CalArena", repo_type="dataset"))
