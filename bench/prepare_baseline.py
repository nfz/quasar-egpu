"""Reconstruct the frozen pre-optimization Python overlay without changing existing files."""
import argparse, hashlib, json, os, shutil, subprocess, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT/'patches/pre100'
MANIFEST = json.loads((ARCHIVE/'manifest.json').read_text())

def verify(base):
  for path, digest in MANIFEST.items():
    if not (base/path).is_file() or hashlib.sha256((base/path).read_bytes()).hexdigest() != digest:
      raise RuntimeError(f"Pre-optimization file differs: {path}")

def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--out', type=Path, default=ROOT/'build/pre100')
  args = parser.parse_args()
  out = args.out.resolve()
  if not out.is_relative_to(ROOT/'build'): parser.error('--out must be under this workspace build/')
  if out.exists():
    verify(out)
    print(f"Verified existing baseline {out}")
    return
  reference = Path(os.environ.get('TINYGRAD_REFERENCE', str(ROOT.parent / 'tinygrad'))).resolve()
  out.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
    stage = Path(tmp)/'baseline'
    tree = stage/'src'
    tree.mkdir(parents=True)
    for path in MANIFEST:
      if not path.startswith('src/'): continue
      rel = Path(path).relative_to('src')
      (tree/rel).parent.mkdir(parents=True,exist_ok=True)
      if (reference/rel).is_file(): shutil.copy2(reference/rel,tree/rel)
    subprocess.run(['git','-C',str(tree),'apply','--include=tinygrad/**',str(ARCHIVE/'01-client-metal.patch')],check=True)
    shutil.copy2(ARCHIVE/'tinygpu_overlay.py',stage/'tinygpu_overlay.py')
    verify(stage)
    stage.rename(out)
  print(f"Rebuilt and byte-verified pre-optimization baseline {out}")

if __name__ == '__main__': main()
