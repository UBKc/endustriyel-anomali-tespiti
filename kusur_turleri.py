import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

# her kusur turunu sadece saglam test goruntuleriyle karsilastiriyorum, hangi kusurun zor oldugunu gormek icin
if __name__ == "__main__":
    dosyalar = sorted(Path("sonuclar").glob("*_ornek.npz"))
    # harita yoksa eldeki sonucun ustune bos dosya yazmasin
    if not dosyalar:
        raise SystemExit("sonuclar klasorunde _ornek.npz yok, once calistir.py calismali")
    sonuc = {}
    for f in dosyalar:
        z = np.load(f)
        tur = np.array([d.replace("\\", "/").split("/")[1] for d in z["dosya"]])
        sonuc[f.name.replace("_ornek.npz", "")] = {
            t: {"adet": int((tur == t).sum()),
                "goruntu_auroc": round(roc_auc_score(z["etiket"][(tur == "good") | (tur == t)],
                                                     z["skor"][(tur == "good") | (tur == t)]), 3)}
            for t in sorted(set(tur) - {"good"})}
    Path("sonuclar/kusur_turleri.json").write_text(json.dumps(sonuc, indent=2), encoding="utf-8")
    en_zor = sorted(((v["goruntu_auroc"], k, t) for k, d in sonuc.items() for t, v in d.items()))[:8]
    for a, k, t in en_zor:
        print(k, t, a)
