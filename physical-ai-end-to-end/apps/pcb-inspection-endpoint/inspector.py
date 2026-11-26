"""Load a trained inspector package and score board images with it. Inference only."""
import base64
import io

import numpy as np
import torch

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def normalise(batch, device):
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    return (batch.to(device).float() / 255.0 - mean) / std


def to_tensor(image_bytes, size):
    from PIL import Image
    im = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((size, size), Image.BILINEAR)
    return torch.from_numpy(np.asarray(im).transpose(2, 0, 1).copy())


def overlay_jpeg(image, heat, low, high):
    """The anomaly map drawn over the board, as a base64 JPEG."""
    from matplotlib import cm
    from PIL import Image
    base = Image.fromarray(image.permute(1, 2, 0).numpy())
    norm = np.clip((heat - low) / max(high - low, 1e-6), 0, 1)
    colour = Image.fromarray((cm.inferno(norm)[..., :3] * 255).astype("uint8")).resize(base.size, Image.BILINEAR)
    alpha = Image.fromarray((norm * 200).astype("uint8")).resize(base.size, Image.BILINEAR)
    out = io.BytesIO()
    Image.composite(colour, base, alpha).save(out, format="JPEG", quality=85)
    return base64.b64encode(out.getvalue()).decode()


class Inspector:
    def __init__(self, path, device):
        self.device = device
        self.package = torch.load(path, map_location="cpu")
        self.kind = self.package["kind"]
        self.size = int(self.package["image_size"])
        self.threshold = float(self.package["threshold"])
        if self.kind == "classifier":
            from transformers import AutoConfig, AutoModelForImageClassification
            config = AutoConfig.from_pretrained(self.package["base_model"], num_labels=2,
                                                id2label={0: "good", 1: "defective"},
                                                label2id={"good": 0, "defective": 1})
            self.model = AutoModelForImageClassification.from_config(config)
            self.model.load_state_dict(self.package["state_dict"])
            self.model.to(device).eval()
        else:
            import torchvision
            net = torchvision.models.wide_resnet50_2(weights="IMAGENET1K_V1").to(device).eval()
            self.net = net
            self.proj = self.package["projection"].to(device)
            self.banks = {b: p["bank"].to(device).float() for b, p in self.package["boards"].items()}

    def _patches(self, batch):
        import torch.nn.functional as F
        net = self.net
        x = normalise(batch, self.device)
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        f2 = net.layer2(net.layer1(x))
        f3 = net.layer3(f2)
        f2 = F.avg_pool2d(f2, 3, 1, 1)
        f3 = F.interpolate(F.avg_pool2d(f3, 3, 1, 1), size=f2.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([f2, f3], dim=1)
        n, c, h, w = f.shape
        return f.permute(0, 2, 3, 1).reshape(n, h * w, c) @ self.proj, (h, w)

    def inspect(self, image_bytes, board=None):
        image = to_tensor(image_bytes, self.size)
        with torch.no_grad():
            if self.kind == "classifier":
                logits = self.model(pixel_values=normalise(image[None], self.device)).logits
                score = float(torch.softmax(logits, -1)[0, 1])
                heat = None
            else:
                f, (h, w) = self._patches(image[None])
                best = None
                for name in ([board] if board in self.banks else sorted(self.banks)):
                    part = self.package["boards"][name]
                    d = torch.cdist(f[0], self.banks[name]).min(dim=1).values.reshape(h, w).cpu().numpy()
                    d = (d - part["centre"]) / part["spread"]
                    if best is None or d.max() < best[1].max():
                        best = (name, d)
                board, heat = best
                score = float(heat.max())
        answer = {"label": "defective" if score >= self.threshold else "good",
                  "score": round(score, 4), "threshold": round(self.threshold, 4),
                  "kind": self.kind, "board": board}
        if heat is not None:
            answer["heatmap"] = overlay_jpeg(image, heat, self.threshold * 0.5, self.threshold * 3)
        return answer
