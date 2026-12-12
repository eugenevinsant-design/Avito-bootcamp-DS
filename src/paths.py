from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data'
ARTIFACTS_DIR = ROOT / 'artifacts'
PACK_SCRIPT = ROOT / 'scripts' / 'pack_submission.py'

def code_fingerprint():
    paths = sorted(p for folder in ('src', 'scripts', 'experiments') for p in (ROOT / folder).rglob('*.py'))
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
