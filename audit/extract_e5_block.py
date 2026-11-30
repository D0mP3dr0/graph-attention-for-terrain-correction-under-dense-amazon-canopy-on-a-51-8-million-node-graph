"""Write the record `auditar_e2_e5.json` published in this repository.

The full record produced by `auditar_e2_e5.py` holds two blocks: `e5_guarda_g2`, the observation-channel guard
used in the paper (protocol section), and a second block that belongs to a separate analysis outside the scope of
this paper. This script keeps the provenance stamp, the `e5_guarda_g2` block unchanged, and only the source
entries that block reads (the two training records named in `e5_guarda_g2.arquivos`). It adds an `_extract`
block with the sha256 of the full record it was cut from. No value inside `e5_guarda_g2` is recomputed.

Usage:  python extract_e5_block.py <full auditar_e2_e5.json> <output.json>
"""
import hashlib
import json
import sys
from pathlib import Path


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    raw = src.read_bytes()
    full = json.loads(raw.decode("utf-8"))
    block = full["e5_guarda_g2"]
    used = set(block["arquivos"].values())
    sources = [f for f in full["_fontes"] if f["caminho"] in used]
    if len(sources) != len(used):
        raise RuntimeError("a file named in e5_guarda_g2.arquivos is missing from _fontes")
    record = {
        "_proveniencia": full["_proveniencia"],
        "_fontes": sources,
        "_extract": {
            "kept": ["_proveniencia", "e5_guarda_g2"],
            "sources_kept": sorted(used),
            "n_blocks_dropped": len([k for k in full if not k.startswith("_") and k != "e5_guarda_g2"]),
            "full_record_sha256": hashlib.sha256(raw).hexdigest(),
            "note": "excerpt of the full record: only the observation-channel guard (E5) used in the paper",
        },
        "e5_guarda_g2": block,
    }
    out.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(sources)} sources kept)")


if __name__ == "__main__":
    main()
