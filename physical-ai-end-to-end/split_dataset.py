"""Step 2. Split the data into training, validation and test sets.

    training    the model learns from these images.
    validation  we watch these during training, to know when to stop and
                where to put the decision threshold.
    test        held back until the very end. The model is scored on it once.

Nothing is copied. Every image was given a stable number from 0 to 99 when
it was registered, spread evenly within each board type and label. A split
is a saved query over that number, called a dataview:

    training    bucket  0 to 69
    validation  bucket 70 to 84
    test        bucket 85 to 99

Because the number is spread evenly within each group, the split is
stratified: every board type, and both good and defective boards, appear in
each set in the same proportion.
"""
from collections import defaultdict

from clearml import Task
from clearml.hyperdatasets import DataView, HyperDatasetManagement

from common import DATASET, DATAVIEWS, PROJECT, entry_metadata

task = Task.init(project_name=PROJECT, task_name="2 - Split into train, validation and test",
                 task_type=Task.TaskTypes.data_processing)
params = {"version": "v1-raw", "train_until": 70, "validation_until": 85}
task.connect(params)

dataset = HyperDatasetManagement.get(dataset_name=DATASET, version_name=params["version"],
                                     project_name=PROJECT)
ranges = {
    "train": (0, int(params["train_until"]) - 1),
    "val": (int(params["train_until"]), int(params["validation_until"]) - 1),
    "test": (int(params["validation_until"]), 99),
}

counts = defaultdict(lambda: defaultdict(int))
for split, (low, high) in ranges.items():
    # A dataview: this dataset version, filtered by a query on the metadata.
    try:
        dataview = DataView.get(dataview_name=DATAVIEWS[split])      # already saved: use it
    except ValueError:
        dataview = DataView(name=DATAVIEWS[split], auto_connect_with_task=False, project_name=PROJECT,
                            description="The %s split of %s: bucket %d to %d"
                                        % (split, params["version"], low, high))
        dataview.add_query(project_id=dataset.project_id, dataset_id=dataset.dataset_id,
                           version_id=dataset.version_id,
                           frame_query="meta.bucket:[%d TO %d]" % (low, high))
        dataview.store(project_name=PROJECT)

    # Check the split. Only metadata is read here; no image is downloaded.
    for entry in dataview.get_iterator():
        meta = entry_metadata(entry)
        counts[split][(meta["board"], meta["label"])] += 1
    print("dataview %s: %d images" % (DATAVIEWS[split], sum(counts[split].values())), flush=True)

keys = sorted({k for split in counts.values() for k in split})
rows = [["board", "label", "train", "validation", "test"]]
for key in keys:
    rows.append([key[0], key[1], counts["train"][key], counts["val"][key], counts["test"][key]])
task.get_logger().report_table("split", "images per board type and label", iteration=0,
                               table_plot=rows)
for split, title in (("train", "training"), ("val", "validation"), ("test", "test")):
    task.get_logger().report_single_value("%s images" % title, sum(counts[split].values()))
    task.get_logger().report_single_value(
        "%s defective" % title, sum(n for k, n in counts[split].items() if k[1] == "defective"))
