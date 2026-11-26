"""Step 2. Split the data into training, validation and test sets.

    training    the model learns from these images.
    validation  we watch these during training, to know when to stop and
                where to put the decision threshold.
    test        held back until the very end. The model is scored on it once.

The split is stratified: every board type, and both good and defective
boards, appear in each set in the same proportion.

The split is written into a new dataset version, as a `split` field on every
entry. Then three dataviews are saved. A dataview is a query, not a copy:
"the entries of this version where split is train".
"""
import random
from collections import defaultdict

from clearml import Task
from clearml.hyperdatasets import DataView, HyperDataset, HyperDatasetManagement

from common import DATASET, DATAVIEWS, PROJECT, entry_metadata

task = Task.init(project_name=PROJECT, task_name="2 - Split into train, validation and test",
                 task_type=Task.TaskTypes.data_processing)
params = {"from_version": "v1-raw", "to_version": "v2-split",
          "train": 0.70, "validation": 0.15, "test": 0.15, "seed": 42}
task.connect(params)

source = HyperDatasetManagement.get(dataset_name=DATASET, version_name=params["from_version"],
                                    project_name=PROJECT)

# Read every entry of the source version. Only metadata moves; no image is downloaded.
everything = DataView(name="all of %s" % params["from_version"], auto_connect_with_task=False)
everything.add_query(project_id=source.project_id, dataset_id=source.dataset_id,
                     version_id=source.version_id)
entries = list(everything.get_iterator())
print("read %d entries from %s" % (len(entries), params["from_version"]), flush=True)

# Group by board type and label, then split each group the same way.
groups = defaultdict(list)
for entry in entries:
    meta = entry_metadata(entry)
    groups[(meta["board"], meta["label"])].append(entry)

rng = random.Random(int(params["seed"]))
counts = defaultdict(lambda: defaultdict(int))
for key in sorted(groups):
    members = sorted(groups[key], key=lambda e: entry_metadata(e)["source_file"])
    rng.shuffle(members)
    n_test = round(len(members) * float(params["test"]))
    n_val = round(len(members) * float(params["validation"]))
    for i, entry in enumerate(members):
        split = "test" if i < n_test else "val" if i < n_test + n_val else "train"
        entry_metadata(entry)["split"] = split
        counts[split][key] += 1

# A new version, with the first as its parent. Entries keep their identity,
# so the new version records only what changed: the split field.
target = HyperDataset(project_name=PROJECT, dataset_name=DATASET,
                      version_name=params["to_version"], parent_id=source.version_id,
                      description="v1-raw plus a train / validation / test split")
errors = target.add_data_entries(entries)
failed = len(errors["upload"]) + len(errors["register"])
if failed:
    raise SystemExit("%d entries failed to update" % failed)
target.commit_version(publish=True)

# One saved dataview per split.
for split, name in DATAVIEWS.items():
    dataview = DataView(name=name, description="The %s split of %s" % (split, params["to_version"]),
                        auto_connect_with_task=False, project_name=PROJECT)
    dataview.add_query(project_id=target.project_id, dataset_id=target.dataset_id,
                       version_id=target.version_id, frame_query='meta.split:"%s"' % split)
    dataview.store(project_name=PROJECT)
    print("dataview %s: %d entries" % (name, dataview.get_count()), flush=True)

# A table of the split, on the task.
rows = [["board", "label", "train", "validation", "test"]]
for key in sorted(groups):
    rows.append([key[0], key[1], counts["train"][key], counts["val"][key], counts["test"][key]])
task.get_logger().report_table("split", "images per board type and label", iteration=0,
                               table_plot=rows)
for split in ("train", "val", "test"):
    task.get_logger().report_single_value("%s images" % split, sum(counts[split].values()))
print("wrote %s" % params["to_version"], flush=True)
