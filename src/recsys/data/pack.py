"""Pack processed data into one compressed archive and fetch it back on another machine.

    recsys data-pack                                   -> data/recsys-data-v1.tar.zst (+ printed sha256)
    recsys data-fetch --url <link or path> --sha256 <sha256>   (e.g. a Google Drive link)
`recsys train` also fetches it by itself if $RECSYS_DATA_URL (and optionally $RECSYS_DATA_SHA256) is set.
"""

from __future__ import annotations

import io
import json
import shutil
import tarfile
import tempfile
from pathlib import Path

import zstandard as zstd

from recsys.data.download import sha256_file
from recsys.paths import data_root, processed_dir

ARCHIVE_NAME = "recsys-data-v1.tar.zst"


def pack(datasets: list[str] | None = None, out: Path | None = None) -> Path:
    src = processed_dir()
    names = datasets or sorted(p.name for p in src.iterdir() if p.is_dir())
    if not names:
        raise FileNotFoundError(f"nothing to pack in {src}; run `recsys data prepare` first")
    out = out or (data_root() / ARCHIVE_NAME)
    manifest = {}
    for n in names:
        for f in sorted((src / n).iterdir()):
            manifest[f"{n}/{f.name}"] = sha256_file(f)
    cctx = zstd.ZstdCompressor(level=19, threads=-1)
    with open(out, "wb") as fh, cctx.stream_writer(fh) as zw, tarfile.open(fileobj=zw, mode="w|") as tar:
        data = json.dumps(manifest, indent=2).encode()
        info = tarfile.TarInfo("MANIFEST.json")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
        for n in names:
            tar.add(src / n, arcname=n)
    digest = sha256_file(out)
    print(f"[pack] {out} ({out.stat().st_size / 1e6:.1f} MB) sha256={digest}")
    print(f"[pack] datasets: {names}")
    return out


def unpack(archive: Path, dst: Path | None = None, expected_sha256: str | None = None) -> list[str]:
    dst = dst or processed_dir()
    if expected_sha256:
        got = sha256_file(archive)
        if got != expected_sha256:
            raise ValueError(f"sha256 mismatch for {archive}: {got} != {expected_sha256}")
    dst.mkdir(parents=True, exist_ok=True)
    dctx = zstd.ZstdDecompressor()
    with open(archive, "rb") as fh, dctx.stream_reader(fh) as zr, tarfile.open(fileobj=zr, mode="r|") as tar:
        tar.extractall(dst, filter="data")
    manifest = json.loads((dst / "MANIFEST.json").read_text())
    for rel, digest in manifest.items():
        if sha256_file(dst / rel) != digest:
            raise ValueError(f"corrupted file after unpack: {rel}")
    names = sorted({rel.split("/")[0] for rel in manifest})
    print(f"[fetch] unpacked {names} into {dst}")
    return names


def is_ready(dataset: str) -> bool:
    d = processed_dir() / dataset
    return (d / "interactions.parquet").exists() and (d / "items.parquet").exists()


def fetch(url: str, expected_sha256: str | None = None, force: bool = False) -> None:
    """Download the archive (Google Drive link or any http URL / local path) and unpack it.
    Skipped if the same archive (same url and sha256) was already unpacked; a new link or sha256
    triggers a fresh download."""
    marker = processed_dir() / "SOURCE.json"
    source = {"url": url, "sha256": expected_sha256 or ""}
    if not force and marker.exists() and json.loads(marker.read_text()) == source:
        print("[fetch] this archive is already unpacked")
        return
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / ARCHIVE_NAME
        if Path(url).exists():
            shutil.copy(url, target)
        elif "drive.google.com" in url:
            import re

            import gdown

            m = re.search(r"/d/([A-Za-z0-9_-]+)|[?&]id=([A-Za-z0-9_-]+)", url)
            if not m:
                raise ValueError(f"cannot find a Google Drive file id in {url}")
            gdown.download(id=m.group(1) or m.group(2), output=str(target), quiet=False)
        else:
            from recsys.data.download import _download

            _download(url, target)
        unpack(target, expected_sha256=expected_sha256)
    marker.write_text(json.dumps(source))
