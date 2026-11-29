import json
import tarfile
import urllib.request
from pathlib import Path

# linkler mvtec'in kendi indirme sayfasindan, kategori kategori indirip aciyorum
if __name__ == "__main__":
    linkler = json.loads(Path("mvtec_linkler.json").read_text())
    hedef = Path("data/mvtec")
    hedef.mkdir(parents=True, exist_ok=True)
    for ad, url in linkler.items():
        if (hedef / ad).exists():
            continue
        arsiv = Path("data") / (ad + ".tar.xz")
        print("indiriliyor", ad, flush=True)
        urllib.request.urlretrieve(url, arsiv)
        with tarfile.open(arsiv) as t:
            t.extractall(hedef, filter="data")
        arsiv.unlink()
