import json
import tarfile
import urllib.error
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
        # site python'dan gelen istegi geri cevirebiliyor, elle indirilip data'ya konan arsivi de aciyorum
        if not arsiv.exists():
            print("indiriliyor", ad, flush=True)
            yarim = arsiv.with_suffix(".yarim")
            try:
                urllib.request.urlretrieve(url, yarim)
            except urllib.error.HTTPError as h:
                print(ad, "inmedi, kod", h.code, "- tarayicidan indirip data klasorune koymak gerekiyor:", url, flush=True)
                continue
            yarim.replace(arsiv)
        with tarfile.open(arsiv) as t:
            t.extractall(hedef, filter="data")
        arsiv.unlink()
