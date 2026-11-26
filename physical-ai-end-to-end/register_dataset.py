"""Step 1. Register the board images as a hyper-dataset.

A hyper-dataset does not copy the images into a database. It stores one
ENTRY per image: where the image is, its labels, and any metadata we choose.
The server indexes the entries, so later we can ask questions of the data
("how many defective pcb3 boards do we have?") without downloading an image.
"""
import os

from clearml import Task
from clearml.hyperdatasets import DataEntryImage, DataSubEntryImage, HyperDataset

from common import CACHE, DATASET, PROJECT, download_visa

task = Task.init(project_name=PROJECT, task_name="1 - Register board images",
                 task_type=Task.TaskTypes.data_processing, output_uri=True)
params = {"version": "v1-raw", "max_side": 768, "limit_per_board": 0}
task.connect(params)


def shrink(path, max_side):
    """Save a smaller copy for training and viewing. Returns (path, width, height, scale)."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    scale = min(1.0, float(max_side) / max(im.size))
    if scale < 1.0:
        im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
    parts = path.replace("\\", "/").split("/")
    name = "_".join(parts[-5:]).rsplit(".", 1)[0] + ".jpg"
    out = os.path.join(CACHE, "small", name)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    im.save(out, quality=90)
    return out, im.width, im.height, scale


def defect_boxes(mask_path, scale):
    """The mask marks defective pixels. Turn each marked region into a box."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage
    mask = np.asarray(Image.open(mask_path).convert("L")) > 0
    regions, _count = ndimage.label(mask)
    boxes = []
    for rows, cols in ndimage.find_objects(regions):
        w, h = cols.stop - cols.start, rows.stop - rows.start
        if w * h >= 64:
            boxes.append([cols.start * scale, rows.start * scale, w * scale, h * scale])
    return boxes


# A published version never changes, so registering it twice would be a mistake.
if HyperDataset.exists(dataset_name=DATASET, version_name=params["version"], project_name=PROJECT):
    print("%s / %s is already registered. Nothing to do." % (DATASET, params["version"]), flush=True)
    raise SystemExit(0)

items = download_visa()
if params["limit_per_board"]:
    kept, seen = [], {}
    for it in items:
        k = (it["board"], it["label"])
        seen[k] = seen.get(k, 0) + 1
        if seen[k] <= int(params["limit_per_board"]):
            kept.append(it)
    items = kept

# Give every image a stable number from 0 to 99, spread evenly within each
# board type and label. Step 2 uses it to split the data without copying it.
import random  # noqa: E402

groups = {}
for it in items:
    groups.setdefault((it["board"], it["label"]), []).append(it)
for key in sorted(groups):
    members = sorted(groups[key], key=lambda it: it["path"])
    random.Random(42).shuffle(members)
    for rank, it in enumerate(members):
        it["bucket"] = int(100 * rank / len(members))

entries = []
for n, item in enumerate(items):
    small, width, height, scale = shrink(item["path"], int(params["max_side"]))

    # One entry per board image. The metadata is ours to define.
    entry = DataEntryImage(metadata={
        "board": item["board"],
        "label": item["label"],
        "defects": item["defects"],
        "bucket": item["bucket"],
        "source_file": "/".join(item["path"].replace("\\", "/").split("/")[-5:]),
    })
    image = DataSubEntryImage(name="image", source=small, width=width, height=height)
    entry.add_sub_entries([image])

    # A box around each defect, labelled with the kind of defect, so a person
    # reviewing the data can see what is wrong and where.
    if item["mask"]:
        kind = item["defects"][0] if len(item["defects"]) == 1 else "defect"
        for box in defect_boxes(item["mask"], scale):
            image.add_annotation(box2d_xywh=box, labels=[kind])
    entries.append(entry)
    if (n + 1) % 500 == 0:
        print("prepared %d of %d images" % (n + 1, len(items)), flush=True)

# Create the dataset and its first version, then upload and register the entries.
dataset = HyperDataset(project_name=PROJECT, dataset_name=DATASET,
                       version_name=params["version"],
                       description="Circuit-board images from the inspection camera (VisA)")
# The image files are uploaded to this workspace's file store. The entries
# then point at the uploaded copies, so any worker can read them.
storage = task.get_logger().get_default_upload_destination()
errors = dataset.add_data_entries(entries, upload_local_files_destination=storage)
failed = len(errors["upload"]) + len(errors["register"])
if failed:
    raise SystemExit("%d entries failed to register: %s" % (failed, list(errors.items())[:3]))

# Publishing seals the version. From here on it cannot change.
dataset.commit_version(publish=True)

good = sum(1 for i in items if i["label"] == "good")
task.get_logger().report_single_value("images", len(items))
task.get_logger().report_single_value("good", good)
task.get_logger().report_single_value("defective", len(items) - good)
print("registered %d images (%d good, %d defective) as %s / %s"
      % (len(items), good, len(items) - good, DATASET, params["version"]), flush=True)
print("dataset id %s, version id %s" % (dataset.dataset_id, dataset.version_id), flush=True)
