"""Shared names and helpers for the circuit-board inspection example.

The data is the public VisA dataset (CC BY 4.0): photographs of four types of
circuit board, each one labelled good or defective, with a mask marking where
the defect is.
"""
import csv
import os
import re

PROJECT = "PCB Inspection"
DATASET = "pcb-inspection"
BOARDS = ("pcb1", "pcb2", "pcb3", "pcb4")
LABELS = {"good": 0, "defective": 1}

# The three saved dataviews. A dataview is a stored query over a dataset version.
DATAVIEWS = {"train": "pcb-train", "val": "pcb-validation", "test": "pcb-test"}

VISA_URL = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
CACHE = os.environ.get("PCB_CACHE", os.path.expanduser("~/.cache/pcb-inspection"))

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def download_visa():
    """Fetch the four circuit-board subsets of VisA. Returns a list of dicts:
    {"path", "board", "label", "defects", "mask"}."""
    root = os.path.join(CACHE, "visa")
    os.makedirs(root, exist_ok=True)
    if not any("image_anno.csv" in files for _d, _s, files in os.walk(root)):
        import tarfile
        import urllib.request
        keep = re.compile(r"(^|/)pcb[1-4]/")
        print("downloading the circuit-board images from VisA ...", flush=True)
        with urllib.request.urlopen(VISA_URL) as resp:
            with tarfile.open(fileobj=resp, mode="r|*") as tar:
                for member in tar:
                    if member.isfile() and keep.search(member.name) and ".." not in member.name:
                        dest = os.path.join(root, member.name.lstrip("/"))
                        os.makedirs(os.path.dirname(dest), exist_ok=True)
                        with tar.extractfile(member) as src, open(dest, "wb") as out:
                            out.write(src.read())
    items = []
    for board in BOARDS:
        anno = None
        for d, _dirs, files in os.walk(root):
            if os.path.basename(d) == board and "image_anno.csv" in files:
                anno = os.path.join(d, "image_anno.csv")
        if not anno:
            raise SystemExit("VisA %s has no image_anno.csv" % board)
        base = os.path.dirname(os.path.dirname(anno))
        with open(anno, newline="") as fh:
            for row in csv.DictReader(fh):
                image = os.path.join(base, row["image"])
                if not os.path.exists(image):
                    continue
                raw = (row.get("label") or "").strip().lower()
                good = raw == "normal"
                mask = os.path.join(base, row["mask"]) if row.get("mask") else None
                items.append({
                    "path": image,
                    "board": board,
                    "label": "good" if good else "defective",
                    "defects": [] if good else sorted({d.strip() for d in raw.split(",") if d.strip()}),
                    "mask": mask if mask and os.path.exists(mask) else None,
                })
    return items


def load_image(path, size):
    """One image as a uint8 tensor, 3 x size x size."""
    import numpy as np
    import torch
    from PIL import Image
    im = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    return torch.from_numpy(np.asarray(im).transpose(2, 0, 1).copy())


def normalise(batch, device):
    """uint8 batch -> float batch with the ImageNet mean and deviation."""
    import torch
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    return (batch.to(device).float() / 255.0 - mean) / std


def read_dataview(name, size, limit=0):
    """Read every board image a saved dataview selects.

    Returns (images, labels, boards, uris): a uint8 tensor N x 3 x size x size,
    a list of 0/1 labels, the board type of each image, and where it is stored.
    """
    import torch
    from clearml import Task
    from clearml.hyperdatasets import DataView

    dataview = DataView.get(dataview_name=name)
    # Attach the dataview to the running task, so the task records its data.
    task = Task.current_task()
    if task:
        task.set_dataview(dataview)
    # Download every image the dataview selects into the local cache, in parallel.
    dataview.prefetch_local_sources(num_workers=16)
    images, labels, boards, uris = [], [], [], []
    for entry in dataview.get_iterator():
        sub = entry.sub_data_entries[0]
        meta = entry_metadata(entry)
        images.append(load_image(sub.get_local_source(raise_on_error=True), size))
        labels.append(LABELS[meta["label"]])
        boards.append(meta["board"])
        uris.append(sub.source)
        if limit and len(images) >= limit:
            break
        if len(images) % 500 == 0:
            print("  %s: %d images read" % (name, len(images)), flush=True)
    print("%s: %d images, %d defective" % (name, len(images), sum(labels)), flush=True)
    return torch.stack(images), labels, boards, uris


def entry_metadata(entry):
    """The metadata dict of a data entry, whichever SDK attribute carries it."""
    for attr in ("metadata", "_metadata"):
        meta = getattr(entry, attr, None)
        if isinstance(meta, dict):
            return meta
    return {}


def build_model(name):
    """A pretrained image model with a new two-class head: good or defective."""
    from transformers import AutoModelForImageClassification
    return AutoModelForImageClassification.from_pretrained(
        name, num_labels=2, id2label={0: "good", 1: "defective"},
        label2id={"good": 0, "defective": 1}, ignore_mismatched_sizes=True)


def defect_probability(model, images, device, batch_size=64):
    """The model's probability that each board is defective."""
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            logits = model(pixel_values=normalise(images[i:i + batch_size], device)).logits
            out.append(torch.softmax(logits, -1)[:, 1].float().cpu())
    return torch.cat(out).numpy()


def threshold_for_false_alarms(labels, scores, max_false_alarm_rate):
    """The lowest threshold whose false-alarm rate on good boards stays within the limit."""
    import numpy as np
    labels, scores = np.asarray(labels), np.asarray(scores)
    good = np.sort(scores[labels == 0])
    if not len(good):
        return 0.5
    allowed = int(np.floor(max_false_alarm_rate * len(good)))
    # everything strictly above this score is called defective
    cut = good[len(good) - allowed - 1]
    return float(np.nextafter(cut, 1.0))


def rates(labels, scores, threshold):
    """Catch rate (recall on defective boards) and false-alarm rate at a threshold."""
    import numpy as np
    labels, scores = np.asarray(labels), np.asarray(scores)
    called = scores >= threshold
    return {
        "catch_rate": float(called[labels == 1].mean()) if (labels == 1).any() else 0.0,
        "false_alarm_rate": float(called[labels == 0].mean()) if (labels == 0).any() else 0.0,
    }


# --------------------------------------------------------------------------
# Anomaly detection (PatchCore). Learn what a good board looks like; anything
# that does not match is scored as an anomaly, patch by patch.
# --------------------------------------------------------------------------
def feature_extractor(device):
    """A pretrained network, used as it is. It is never trained here."""
    import torch
    import torchvision
    net = torchvision.models.wide_resnet50_2(weights="IMAGENET1K_V1").to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)

    def patches(batch):
        """uint8 images -> one feature vector per image patch: N x (H*W) x 1536, and (H, W)."""
        import torch.nn.functional as F
        x = normalise(batch, device)
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        f2 = net.layer2(net.layer1(x))
        f3 = net.layer3(f2)
        f2 = F.avg_pool2d(f2, 3, 1, 1)
        f3 = F.interpolate(F.avg_pool2d(f3, 3, 1, 1), size=f2.shape[-2:], mode="bilinear",
                           align_corners=False)
        f = torch.cat([f2, f3], dim=1)
        n, c, h, w = f.shape
        return f.permute(0, 2, 3, 1).reshape(n, h * w, c), (h, w)

    return patches


def projection(dim_in, dim_out, seed=0):
    """A fixed random projection: shorter vectors, nearly the same distances."""
    import torch
    g = torch.Generator().manual_seed(seed)
    return torch.randn(dim_in, dim_out, generator=g) / (dim_out ** 0.5)


def coreset(points, keep, device):
    """Pick `keep` points that cover the rest: repeatedly take the point
    farthest from everything chosen so far."""
    import torch
    points = points.to(device).float()
    chosen = [int(torch.randint(len(points), (1,)).item())]
    distance = torch.cdist(points, points[chosen[-1]][None]).squeeze(1)
    for _ in range(keep - 1):
        chosen.append(int(torch.argmax(distance).item()))
        distance = torch.minimum(distance, torch.cdist(points, points[chosen[-1]][None]).squeeze(1))
    return points[chosen].half().cpu()


def anomaly_maps(patches_fn, proj, bank, images, device, batch_size=16):
    """Distance from every patch of every image to the nearest patch of a good board.
    Returns (image scores, maps N x H x W)."""
    import torch
    bank = bank.to(device).float()
    proj = proj.to(device)
    scores, maps = [], []
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            f, (h, w) = patches_fn(images[i:i + batch_size])
            f = f @ proj
            d = torch.cdist(f.reshape(-1, f.shape[-1]), bank).min(dim=1).values
            d = d.reshape(len(f), h, w)
            maps.append(d.cpu())
            scores.append(d.flatten(1).max(dim=1).values.cpu())
    return torch.cat(scores).numpy(), torch.cat(maps).numpy()


def heat_overlay(image, heat, low, high):
    """The anomaly map drawn over the board image. image: uint8 3xHxW tensor."""
    import numpy as np
    from matplotlib import cm
    from PIL import Image
    base = Image.fromarray(image.permute(1, 2, 0).numpy())
    norm = np.clip((heat - low) / max(high - low, 1e-6), 0, 1)
    colour = (cm.inferno(norm)[..., :3] * 255).astype("uint8")
    colour = Image.fromarray(colour).resize(base.size, Image.BILINEAR)
    alpha = Image.fromarray((norm * 200).astype("uint8")).resize(base.size, Image.BILINEAR)
    return Image.composite(colour, base, alpha)


def load_scorer(path, device):
    """Open a saved model package and return score(images, boards) -> (scores, maps or None)."""
    import torch
    package = torch.load(path, map_location="cpu")
    if package["kind"] == "classifier":
        model = build_model(package["base_model"])
        model.load_state_dict(package["state_dict"])
        model.to(device)

        def score(images, boards=None):
            return defect_probability(model, images, device), None
    else:
        import numpy as np
        patches_fn = feature_extractor(device)

        def score(images, boards):
            scores = np.zeros(len(images), dtype="float32")
            maps = [None] * len(images)
            for board in sorted(set(boards)):
                idx = [i for i, b in enumerate(boards) if b == board]
                part = package["boards"][board]
                s, m = anomaly_maps(patches_fn, package["projection"], part["bank"],
                                    images[idx], device)
                # Put every board type on one scale: 0 is a typical good board.
                s = (s - part["centre"]) / part["spread"]
                for j, i in enumerate(idx):
                    scores[i] = s[j]
                    maps[i] = (m[j] - part["centre"]) / part["spread"]
            return scores, maps
    return package, score
