"""Check that the published JSON records carry the same numbers as the originals.

The records were published with their free-text notes translated into English, local data directories replaced
by neutral paths under DATA_ROOT/, the machine name in the provenance stamps replaced by a neutral label, and one
key renamed with the neutral prefix INTERNAL_. Everything else is untouched. This script computes, for each
record listed in PAYLOAD_SHA256, the sha256 of its "payload": the canonical JSON with every free-text string
replaced by a fixed placeholder and every key starting with INTERNAL_ replaced by a fixed key. A string counts as
free text when it has four or more words, names a .md note, starts with DATA_ROOT, or is the value of one of the
machine-name keys listed in ATTRIBUTION_KEYS. Numbers, booleans, nulls, all other keys, structure, short labels,
identifiers, relative data paths and sha256 values all enter the digest.

PAYLOAD_SHA256 lists the digest of each ORIGINAL record, computed before publication. A match shows that the
cleaning changed prose, paths and labels only.

Usage (from the repository root):  python verify_payload.py
"""
import hashlib
import json
import pathlib
import sys

PLACEHOLDER = "<text>"
NEUTRAL_PREFIX = "INTERNAL_"
NEUTRAL_KEY = "INTERNAL_KEY"
DATA_ROOT = "DATA_ROOT"
ATTRIBUTION_KEYS = {"host", "host_carimbo"}


def is_free_text(s, key=None):
    return (len(s.split()) >= 4 or ".md" in s or s.startswith(DATA_ROOT) or s.startswith(NEUTRAL_PREFIX)
            or key in ATTRIBUTION_KEYS)


def mask(o, key=None):
    if isinstance(o, dict):
        return {(NEUTRAL_KEY if k.startswith(NEUTRAL_PREFIX) else k): mask(v, k) for k, v in o.items()}
    if isinstance(o, list):
        return [mask(v, key) for v in o]
    if isinstance(o, str) and is_free_text(o, key):
        return PLACEHOLDER
    return o


def payload_sha256(path):
    text = pathlib.Path(path).read_text(encoding="utf-8")
    docs = [json.loads(line) for line in text.splitlines() if line.strip()] if str(path).endswith(".jsonl") \
        else [json.loads(text)]
    canon = "\n".join(json.dumps(mask(d), sort_keys=True, ensure_ascii=False, separators=(",", ":")) for d in docs)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def main():
    root = pathlib.Path(__file__).resolve().parent
    expected = {}
    for line in (root / "PAYLOAD_SHA256").read_text().splitlines():
        if line.strip():
            digest, rel = line.split(None, 1)
            expected[rel.strip()] = digest
    bad = 0
    for rel, digest in sorted(expected.items()):
        ok = payload_sha256(root / rel) == digest
        bad += not ok
        if not ok:
            print(f"MISMATCH {rel}")
    print(f"{len(expected) - bad}/{len(expected)} records: payload identical to the original")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
