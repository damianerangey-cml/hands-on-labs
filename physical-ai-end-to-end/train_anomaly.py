"""Step 3b. An anomaly detector: learn what a GOOD board looks like.

A classifier needs examples of every defect. On a real line defects are rare
and new kinds keep appearing. An anomaly detector needs only good boards:

    1. Run every good training image through a pretrained network and keep
       its patch features. That collection is the "memory" of good boards.
    2. For a new board, compare each patch with the memory. A patch that is
       far from everything in the memory is suspicious.

The method is PatchCore. Nothing is trained by gradient descent, and the
result is a map of WHERE the board looks wrong, not only a yes or no.
"""
import io
import os

import numpy as np
import torch
from clearml import OutputModel, Task
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from common import (BOARDS, CACHE, DATAVIEWS, PROJECT, anomaly_maps, coreset, feature_extractor,
                    heat_overlay, projection, rates, read_dataview, threshold_for_false_alarms)

task = Task.init(project_name=PROJECT, task_name="3 - Train anomaly detector",
                 task_type=Task.TaskTypes.training, output_uri=True)
params = {
    "image_size": 384,
    "feature_size": 256,
    "patches_per_image": 256,
    "memory_size": 12000,
    "max_false_alarm_rate": 0.02,
    "seed": 42,
}
task.connect(params)
logger = task.get_logger()

torch.manual_seed(int(params["seed"]))
device = "cuda" if torch.cuda.is_available() else "cpu"
size = int(params["image_size"])

train_x, train_y, train_boards, _ = read_dataview(DATAVIEWS["train"], size)
val_x, val_y, val_boards, _ = read_dataview(DATAVIEWS["val"], size)
train_y, val_y = np.array(train_y), np.array(val_y)
train_boards, val_boards = np.array(train_boards), np.array(val_boards)

patches_fn = feature_extractor(device)
proj = projection(1536, int(params["feature_size"]), seed=int(params["seed"]))

package = {"kind": "patchcore", "image_size": size, "projection": proj, "boards": {}}
val_scores = np.zeros(len(val_x), dtype="float32")
val_maps = [None] * len(val_x)

for step, board in enumerate(BOARDS, start=1):
    # 1. The memory: patch features of this board type's GOOD training images.
    good = np.where((train_boards == board) & (train_y == 0))[0]
    kept = []
    with torch.no_grad():
        for i in range(0, len(good), 16):
            f, _hw = patches_fn(train_x[good[i:i + 16]])
            f = (f @ proj.to(device)).reshape(-1, proj.shape[1])
            pick = torch.randperm(len(f), device=device)[:int(params["patches_per_image"]) * len(good[i:i + 16])]
            kept.append(f[pick].half().cpu())
    candidates = torch.cat(kept)
    bank = coreset(candidates, min(int(params["memory_size"]), len(candidates)), device)
    print("%s: %d good boards -> %d candidate patches -> memory of %d"
          % (board, len(good), len(candidates), len(bank)), flush=True)

    # 2. Score this board type's validation images against the memory.
    idx = np.where(val_boards == board)[0]
    scores, maps = anomaly_maps(patches_fn, proj, bank, val_x[idx], device)
    good_scores = scores[val_y[idx] == 0]
    centre = float(np.median(good_scores))
    spread = float(np.median(np.abs(good_scores - centre)) * 1.4826 + 1e-6)
    package["boards"][board] = {"bank": bank, "centre": centre, "spread": spread}
    for j, i in enumerate(idx):
        val_scores[i] = (scores[j] - centre) / spread
        val_maps[i] = (maps[j] - centre) / spread
    logger.report_scalar("validation ROC AUC by board type", board,
                         float(roc_auc_score(val_y[idx], scores)), step)
    logger.report_scalar("memory size", board, len(bank), step)

# One threshold for every board type, chosen on validation data.
threshold = threshold_for_false_alarms(val_y, val_scores, float(params["max_false_alarm_rate"]))
package["threshold"] = threshold
at_threshold = rates(val_y, val_scores, threshold)
called = val_scores >= threshold

auc = float(roc_auc_score(val_y, val_scores))
ap = float(average_precision_score(val_y, val_scores))
logger.report_single_value("validation ROC AUC", round(auc, 4))
logger.report_single_value("validation average precision", round(ap, 4))
logger.report_single_value("threshold", round(threshold, 4))
logger.report_single_value("validation catch rate", round(at_threshold["catch_rate"], 4))
logger.report_single_value("validation false alarm rate", round(at_threshold["false_alarm_rate"], 4))
print("validation  AUC %.3f  average precision %.3f  catch rate %.3f  false alarms %.3f"
      % (auc, ap, at_threshold["catch_rate"], at_threshold["false_alarm_rate"]), flush=True)

matrix = [[int(((val_y == t) & (called == p)).sum()) for p in (0, 1)] for t in (0, 1)]
logger.report_confusion_matrix("confusion matrix", "validation", iteration=0, matrix=matrix,
                               xaxis="model says", yaxis="actually",
                               xlabels=["good", "defective"], ylabels=["good", "defective"])
precision, recall, _ = precision_recall_curve(val_y, val_scores)
logger.report_scatter2d("precision and recall", "validation", iteration=0,
                        scatter=np.stack([recall, precision], axis=1),
                        xaxis="recall (defects caught)", yaxis="precision", mode="lines")

# Debug samples: the anomaly map drawn over the board, for the defects it
# caught, the defects it missed, and its false alarms.
order = np.argsort(-val_scores)
groups = {
    "defects caught": [i for i in order if val_y[i] == 1 and called[i]][:8],
    "missed defects": [i for i in order[::-1] if val_y[i] == 1 and not called[i]][:8],
    "false alarms": [i for i in order if val_y[i] == 0 and called[i]][:8],
}
for kind, picks in groups.items():
    for n, i in enumerate(picks):
        overlay = heat_overlay(val_x[i], val_maps[i], low=threshold * 0.5, high=threshold * 3)
        logger.report_image(kind, "%s %02d  score=%.1f" % (val_boards[i], n + 1, val_scores[i]),
                            iteration=0, image=overlay)

path = os.path.join(CACHE, "models", task.id, "anomaly-detector.pt")
os.makedirs(os.path.dirname(path), exist_ok=True)
buffer = io.BytesIO()
torch.save(package, buffer)
with open(path, "wb") as fh:
    fh.write(buffer.getvalue())

output = OutputModel(task=task, name="inspector-patchcore", framework="PyTorch",
                     tags=["pcb-inspection", "anomaly-detector"])
output.update_design(config_dict={
    "kind": "patchcore", "backbone": "wide_resnet50_2", "image_size": size,
    "threshold": threshold,
    "validation": {"roc_auc": auc, "average_precision": ap, **at_threshold}})
output.update_weights(weights_filename=path, auto_delete_file=False,
                      upload_uri=logger.get_default_upload_destination())
print("registered model inspector-patchcore (%s)" % output.id, flush=True)
