#!/usr/bin/env python3
"""larp's neural rendering package: kgnr.dll, its settings, and the data of a release of this project.

    package.py <unpacked release> <kgnr.dll> <out.zip>

The zip unpacks into the launcher's bin folder as dlssnr\\. No model is in it: the launcher makes the models from the
player's own nvngx_dlssnr.dll, and the faster ones with the release's difference files (dlssnr\\model-tools\\*.delta).
The same inputs make the same zip.
"""
import hashlib
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    release, kgnr, out = map(Path, sys.argv[1:4])
    files = {"kgnr.dll": kgnr.read_bytes(),
             "DLSSNR-AMD-LICENSE.txt": (ROOT / "LICENSE").read_bytes(),
             "DLSSNR-AMD-THIRD_PARTY.md": (ROOT / "THIRD_PARTY.md").read_bytes()}
    ini = (release / "dlssnr-amd.ini").read_text(encoding="utf-8-sig")
    # LocalTone 0: at 1 the network lights small bright lights differently each frame, and the title's lit windows flicker.
    for key, value in (("Model", " = CC_SMALL_FP8_OPTIMIZED"), ("LocalTone", "=0.000")):
        ini, n = re.subn(rf"(?m)^{key}\s*=.*$", key + value, ini)
        assert n == 1, f"one {key} line"
    files["dlssnr-amd.ini"] = ini.encode()
    for p in sorted(release.glob("*/*.delta")):
        files["model-tools/" + p.name] = p.read_bytes()
    data = release / "dlssnr-amd"
    for p in sorted(data.rglob("*")):
        rel = p.relative_to(release).as_posix()
        # the models a player's DLL makes, and what a run leaves behind
        if p.is_dir() or rel.startswith("dlssnr-amd/aco-cache/") or rel.endswith("/pipeline.cache"):
            continue
        if p.suffix == ".bin" and (p.parent == data or p.stat().st_size > 16 << 20):
            continue
        files[rel] = p.read_bytes()
    for name, b in files.items():
        assert not b.startswith(b"NRMODEL1"), f"{name} is a model"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, b in sorted(files.items()):
            i = zipfile.ZipInfo("dlssnr/" + name, (2026, 1, 1, 0, 0, 0))
            i.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(i, b)
    b = out.read_bytes()
    print(f"{out}: {len(files)} files, {len(b)} bytes, sha256 {hashlib.sha256(b).hexdigest()}")
    print(f"kgnr.dll sha256 {hashlib.sha256(files['kgnr.dll']).hexdigest()}")


if __name__ == "__main__":
    main()
