"""Validate readout identity independently of the machine-specific file path."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path


def sha256(path):
    path = Path(path).resolve()
    stat = path.stat()
    return _digest(str(path), stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=32)
def _digest(path, size, mtime_ns):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def same_readout(saved_path, requested_path, saved_sha256=None):
    if Path(saved_path).resolve() == Path(requested_path).resolve():
        return True
    expected = saved_sha256
    if not expected:
        manifest = Path(__file__).resolve().parents[3] / 'configs/readout_identity.json'
        identities = json.loads(manifest.read_text())
        expected = identities.get(hashlib.sha256(str(saved_path).encode()).hexdigest())
    if not expected:
        raise ValueError('Relocating this readout requires its recorded SHA256 identity')
    return sha256(requested_path) == expected
