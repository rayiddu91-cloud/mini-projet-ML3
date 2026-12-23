"""Téléchargement public, vérification de l'archive et version."""
import argparse, hashlib, urllib.request
from pathlib import Path
from .data import DOWNLOAD, SHA256
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--out",default="data/olist.zip"); a=ap.parse_args()
    p=Path(a.out); p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        tmp=p.with_suffix(".part")
        with urllib.request.urlopen(DOWNLOAD,timeout=120) as r, tmp.open("wb") as f:
            import shutil
            shutil.copyfileobj(r,f)
        if hashlib.sha256(tmp.read_bytes()).hexdigest()!=SHA256:
            tmp.unlink()
            raise RuntimeError("Archive source différente; utiliser la version 2 auditée.")
        tmp.replace(p)
    assert hashlib.sha256(p.read_bytes()).hexdigest()==SHA256,"SHA-256 différent"
    print(p,"OK",SHA256)
if __name__=="__main__": main()
