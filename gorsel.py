import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from patchcore import ORTALAMA, SAPMA, donusum


def geri_cevir(x):
    return np.clip(x.permute(1, 2, 0).numpy() * SAPMA + ORTALAMA, 0, 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--veri", default="data/mvtec")
    p.add_argument("--sonuc", default="sonuclar")
    p.add_argument("--kategoriler", nargs="*", default=["bottle", "cable", "hazelnut", "metal_nut", "screw", "carpet"])
    a = p.parse_args()

    sonuclar = json.loads((Path(a.sonuc) / "sonuclar.json").read_text())
    satir = len(a.kategoriler)
    fig, eks = plt.subplots(satir, 3, figsize=(7.5, 2.5 * satir))
    for i, k in enumerate(a.kategoriler):
        d = np.load(Path(a.sonuc) / (k + "_ornek.npz"))
        # hatali goruntuler icinde ortanca skorlu olani seciyorum, en kolay ornegi secip gostermek yaniltici olur
        hatali = np.where(d["etiket"] == 1)[0]
        j = hatali[np.argsort(d["skor"][hatali])[len(hatali) // 2]]
        img = geri_cevir(donusum(Image.open(Path(a.veri) / k / str(d["dosya"][j]).replace("\\", "/")).convert("RGB")))
        h = d["harita"][j].astype(np.float32)
        eks[i, 0].imshow(img)
        eks[i, 1].imshow(d["maske"][j], cmap="gray")
        eks[i, 2].imshow(img)
        eks[i, 2].imshow(h, cmap="jet", alpha=0.5)
        eks[i, 0].set_ylabel("%s\nAUROC %.3f" % (k, sonuclar[k]["goruntu_auroc"]), fontsize=9)
        for e in eks[i]:
            e.set_xticks([])
            e.set_yticks([])
    eks[0, 0].set_title("goruntu", fontsize=10)
    eks[0, 1].set_title("gercek kusur", fontsize=10)
    eks[0, 2].set_title("anomali haritasi", fontsize=10)
    plt.tight_layout()
    plt.savefig(Path(a.sonuc) / "ornekler.png", dpi=110)
    print("kaydedildi")
