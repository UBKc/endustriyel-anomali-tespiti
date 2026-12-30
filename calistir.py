import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from patchcore import PatchCore, donusum, maske_donusum

KATEGORILER = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
               "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]


def goruntu(yol):
    return donusum(Image.open(yol).convert("RGB"))


def test_listesi(kok):
    liste = []
    for tur in sorted((kok / "test").iterdir()):
        for f in sorted(tur.glob("*.png")):
            if tur.name == "good":
                liste.append((f, None, 0, tur.name))
            else:
                m = kok / "ground_truth" / tur.name / (f.stem + "_mask.png")
                liste.append((f, m, 1, tur.name))
    return liste


def kategori(model, kok, cikti, batch):
    egitim = sorted((kok / "train" / "good").glob("*.png"))
    t0 = time.time()
    yukleyici = (torch.stack([goruntu(f) for f in egitim[i:i + batch]]) for i in range(0, len(egitim), batch))
    tum, banka = model.egit(yukleyici)
    egitim_sn = time.time() - t0

    liste = test_listesi(kok)
    skorlar, etiketler, haritalar, maskeler = [], [], [], []
    sure = []
    for f, m, y, _ in liste:
        x = goruntu(f).unsqueeze(0)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.time()
        h, s = model.skor(x)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        sure.append(time.time() - t)
        skorlar.append(float(s[0]))
        etiketler.append(y)
        haritalar.append(h[0].cpu().numpy().astype(np.float32))
        if m is None:
            maskeler.append(np.zeros((224, 224), np.uint8))
        else:
            maskeler.append((maske_donusum(Image.open(m).convert("L"))[0].numpy() > 0.5).astype(np.uint8))

    piksel_skor = np.concatenate([h.ravel() for h in haritalar])
    piksel_etiket = np.concatenate([m.ravel() for m in maskeler])
    sonuc = {
        "goruntu_auroc": round(roc_auc_score(etiketler, skorlar), 4),
        "piksel_auroc": round(roc_auc_score(piksel_etiket, piksel_skor), 4),
        "egitim_goruntu": len(egitim),
        "test_goruntu": len(liste),
        "hatali_test": int(sum(etiketler)),
        "tum_yama": tum,
        "banka_yama": banka,
        "egitim_sn": round(egitim_sn, 1),
        # ilk goruntu isinma oldugu icin ortalamaya katmiyorum
        "cikarim_ms": round(1000 * float(np.mean(sure[1:])), 1),
    }
    # gorsel ve kusur turu analizi icin butun test haritalarini sakliyorum
    np.savez_compressed(cikti / (kok.name + "_ornek.npz"),
                        skor=np.array(skorlar), etiket=np.array(etiketler),
                        dosya=np.array([str(f.relative_to(kok)) for f, _, _, _ in liste]),
                        harita=np.stack(haritalar).astype(np.float16), maske=np.stack(maskeler))
    return sonuc


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--veri", default="data/mvtec")
    p.add_argument("--cikti", default="sonuclar")
    p.add_argument("--oran", type=float, default=0.1)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--kategoriler", nargs="*", default=KATEGORILER)
    p.add_argument("--agirliksiz", action="store_true")
    a = p.parse_args()

    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    cikti = Path(a.cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    dosya = cikti / "sonuclar.json"
    hepsi = json.loads(dosya.read_text()) if dosya.exists() else {}
    for k in a.kategoriler:
        # sonuclar.json repoda hazir geliyor ama haritalar gelmiyor, ikisi de varsa geciyorum
        if k in hepsi and (cikti / (k + "_ornek.npz")).exists():
            print(k, "zaten var, geciyorum", flush=True)
            continue
        model = PatchCore(cihaz, oran=a.oran, agirlik=not a.agirliksiz)
        hepsi[k] = kategori(model, Path(a.veri) / k, cikti, a.batch)
        print(k, json.dumps(hepsi[k]), flush=True)
        dosya.write_text(json.dumps(hepsi, indent=2), encoding="utf-8")
        del model
        if cihaz == "cuda":
            torch.cuda.empty_cache()

    ozet = {"ortalama_goruntu_auroc": round(float(np.mean([hepsi[k]["goruntu_auroc"] for k in KATEGORILER if k in hepsi])), 4),
            "ortalama_piksel_auroc": round(float(np.mean([hepsi[k]["piksel_auroc"] for k in KATEGORILER if k in hepsi])), 4),
            "cihaz": torch.cuda.get_device_name(0) if cihaz == "cuda" else "cpu"}
    (cikti / "ozet.json").write_text(json.dumps(ozet, indent=2), encoding="utf-8")
    print(json.dumps(ozet), flush=True)
