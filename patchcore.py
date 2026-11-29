import torch
import torch.nn.functional as F
import torchvision
from torchvision import transforms

ORTALAMA = [0.485, 0.456, 0.406]
SAPMA = [0.229, 0.224, 0.225]

donusum = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(ORTALAMA, SAPMA),
])

maske_donusum = transforms.Compose([
    transforms.Resize(256, interpolation=transforms.InterpolationMode.NEAREST),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])


class PatchCore:
    def __init__(self, cihaz, oran=0.1, boyut=1024, agirlik=True):
        self.cihaz = cihaz
        self.oran = oran
        self.boyut = boyut
        w = torchvision.models.Wide_ResNet50_2_Weights.IMAGENET1K_V1 if agirlik else None
        self.ag = torchvision.models.wide_resnet50_2(weights=w).to(cihaz).eval()
        self.banka = None

    @torch.no_grad()
    def ozellik(self, x):
        # layer2 ve layer3 ciktilarini aliyorum, layer4 imagenete fazla ozel oldugu icin kullanmiyorum
        a = self.ag
        x = a.maxpool(a.relu(a.bn1(a.conv1(x))))
        l2 = a.layer2(a.layer1(x))
        l3 = a.layer3(l2)
        # her yamaya komsularini da katmak icin 3x3 ortalama
        l2 = F.avg_pool2d(l2, 3, 1, 1)
        l3 = F.avg_pool2d(l3, 3, 1, 1)
        l3 = F.interpolate(l3, size=l2.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([l2, l3], 1)
        b, c, h, w = f.shape
        f = f.permute(0, 2, 3, 1).reshape(-1, c)
        f = F.adaptive_avg_pool1d(f.unsqueeze(1), self.boyut).squeeze(1)
        return f, (h, w)

    @torch.no_grad()
    def coreset(self, f):
        # greedy coreset: her adimda bankaya en uzak yamayi ekliyorum
        # hiz icin once rastgele izdusumle 128 boyuta indiriyorum
        n = len(f)
        k = max(1, int(n * self.oran))
        g = torch.Generator().manual_seed(0)
        p = torch.randn(f.shape[1], 128, generator=g).to(self.cihaz)
        z = torch.cat([f[i:i + 65536].to(self.cihaz) @ p for i in range(0, n, 65536)])
        secilen = [0]
        mesafe = torch.cdist(z, z[0:1]).squeeze(1)
        for _ in range(k - 1):
            i = int(torch.argmax(mesafe))
            secilen.append(i)
            mesafe = torch.minimum(mesafe, torch.cdist(z, z[i:i + 1]).squeeze(1))
        return f[torch.tensor(secilen)]

    @torch.no_grad()
    def egit(self, yukleyici):
        parcalar = []
        for x in yukleyici:
            f, _ = self.ozellik(x.to(self.cihaz))
            parcalar.append(f.cpu())
        tum = torch.cat(parcalar)
        self.banka = self.coreset(tum).to(self.cihaz)
        return len(tum), len(self.banka)

    @torch.no_grad()
    def skor(self, x):
        f, (h, w) = self.ozellik(x.to(self.cihaz))
        # her yamanin bankadaki en yakin komsusuna uzakligi o yamanin anomali skoru
        d = torch.cat([torch.cdist(f[i:i + 4096], self.banka).min(1).values for i in range(0, len(f), 4096)])
        harita = d.reshape(x.shape[0], 1, h, w)
        harita = F.interpolate(harita, size=x.shape[-2:], mode="bilinear", align_corners=False)
        harita = torchvision.transforms.functional.gaussian_blur(harita, 33, 4.0)
        return harita[:, 0], harita.flatten(1).max(1).values
