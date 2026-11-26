"""Step 3. Train a classifier: is this board good or defective?

The model starts from weights pretrained on everyday photographs and is
fine-tuned on our board images. It learns from the training set. After every
epoch it is checked against the validation set, which it never learns from.

Everything below that starts with `task.` or `logger.` is the Klique SDK
recording the run: its parameters, its metrics, its plots, its debug samples
and the model it produced.
"""
import io
import os

import numpy as np
import torch
from clearml import OutputModel, Task
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from common import (CACHE, DATAVIEWS, PROJECT, build_model, defect_probability, normalise,
                    rates, read_dataview, threshold_for_false_alarms)

task = Task.init(project_name=PROJECT, task_name="3 - Train inspector",
                 task_type=Task.TaskTypes.training, output_uri=True)

# Hyperparameters. `connect` records them, and lets them be changed from the
# UI when the task is cloned: the code then runs with the new values.
params = {
    "model": "microsoft/resnet-18",
    "epochs": 8,
    "learning_rate": 1e-4,
    "batch_size": 32,
    "image_size": 384,
    "max_false_alarm_rate": 0.02,
    "seed": 42,
}
task.connect(params)
logger = task.get_logger()

torch.manual_seed(int(params["seed"]))
rng = np.random.default_rng(int(params["seed"]))
device = "cuda" if torch.cuda.is_available() else "cpu"
size = int(params["image_size"])

# The data: two saved dataviews. The task records exactly which ones it read.
train_x, train_y, _boards, _uris = read_dataview(DATAVIEWS["train"], size)
val_x, val_y, val_boards, val_uris = read_dataview(DATAVIEWS["val"], size)
train_y = np.array(train_y)
val_y = np.array(val_y)

model = build_model(params["model"]).to(device)
steps_per_epoch = len(train_x) // int(params["batch_size"])
total_steps = steps_per_epoch * int(params["epochs"])
optimizer = torch.optim.AdamW(model.parameters(), lr=float(params["learning_rate"]), weight_decay=0.01)
schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=float(params["learning_rate"]),
                                               total_steps=total_steps, pct_start=0.1)
scaler = torch.amp.GradScaler(device, enabled=device == "cuda")

# About one board in ten is defective. Drawn at random, a batch would be
# nearly all good boards and the model would learn to say "good" every time.
# So each batch is half good, half defective.
good_idx, bad_idx = np.where(train_y == 0)[0], np.where(train_y == 1)[0]
half = int(params["batch_size"]) // 2


def validation_loss():
    model.eval()
    losses = []
    with torch.no_grad():
        for i in range(0, len(val_x), 64):
            y = torch.tensor(val_y[i:i + 64], device=device)
            losses.append(float(model(pixel_values=normalise(val_x[i:i + 64], device), labels=y).loss)
                          * len(y))
    return sum(losses) / len(val_x)


best = {"score": -1.0, "epoch": 0, "state": None}
step = 0
for epoch in range(1, int(params["epochs"]) + 1):
    model.train()
    running = []
    for _ in range(steps_per_epoch):
        batch = np.concatenate([rng.choice(good_idx, half), rng.choice(bad_idx, half)])
        x = normalise(train_x[batch], device)
        if rng.random() < 0.5:
            x = torch.flip(x, dims=[3])
        if rng.random() < 0.5:
            x = torch.flip(x, dims=[2])
        y = torch.tensor(train_y[batch], device=device)
        optimizer.zero_grad()
        with torch.autocast(device_type=device, enabled=device == "cuda"):
            loss = model(pixel_values=x, labels=y).loss
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        step += 1
        running.append(float(loss))
        if step % 10 == 0:
            logger.report_scalar("loss per step", "training", float(loss), step)
            logger.report_scalar("learning rate", "learning rate", schedule.get_last_lr()[0], step)

    # End of the epoch: how is the model doing on images it has not learned from?
    scores = defect_probability(model, val_x, device)
    val_loss = validation_loss()
    auc = roc_auc_score(val_y, scores)
    ap = average_precision_score(val_y, scores)
    logger.report_scalar("loss", "training", float(np.mean(running)), epoch)
    logger.report_scalar("loss", "validation", val_loss, epoch)
    logger.report_scalar("validation", "ROC AUC", auc, epoch)
    logger.report_scalar("validation", "average precision", ap, epoch)
    print("epoch %d  train loss %.4f  validation loss %.4f  AUC %.3f  average precision %.3f"
          % (epoch, np.mean(running), val_loss, auc, ap), flush=True)

    # Keep the weights from the epoch that did best on validation.
    if ap > best["score"]:
        best = {"score": ap, "epoch": epoch,
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}

model.load_state_dict(best["state"])
scores = defect_probability(model, val_x, device)

# The decision threshold. The model gives a probability; the line needs a yes
# or no. We choose the threshold on VALIDATION data, to respect the limit on
# false alarms, and we carry it with the model.
threshold = threshold_for_false_alarms(val_y, scores, float(params["max_false_alarm_rate"]))
at_threshold = rates(val_y, scores, threshold)
called = scores >= threshold

logger.report_single_value("best epoch", best["epoch"])
logger.report_single_value("validation ROC AUC", round(float(roc_auc_score(val_y, scores)), 4))
logger.report_single_value("validation average precision",
                           round(float(average_precision_score(val_y, scores)), 4))
logger.report_single_value("threshold", round(threshold, 4))
logger.report_single_value("validation catch rate", round(at_threshold["catch_rate"], 4))
logger.report_single_value("validation false alarm rate", round(at_threshold["false_alarm_rate"], 4))

# Plots: the confusion matrix and the precision-recall curve.
matrix = [[int(((val_y == t) & (called == p)).sum()) for p in (0, 1)] for t in (0, 1)]
logger.report_confusion_matrix("confusion matrix", "validation", iteration=0, matrix=matrix,
                               xaxis="model says", yaxis="actually",
                               xlabels=["good", "defective"], ylabels=["good", "defective"])
precision, recall, _ = precision_recall_curve(val_y, scores)
logger.report_scatter2d("precision and recall", "validation", iteration=0,
                        scatter=np.stack([recall, precision], axis=1),
                        xaxis="recall (defects caught)", yaxis="precision", mode="lines")

# Debug samples: the validation boards the model got most wrong.
from PIL import Image  # noqa: E402

missed = [i for i in np.argsort(scores) if val_y[i] == 1 and not called[i]][:8]
alarms = [i for i in np.argsort(-scores) if val_y[i] == 0 and called[i]][:8]
for kind, picks in (("missed defects", missed), ("false alarms", alarms)):
    for n, i in enumerate(picks):
        image = Image.fromarray(val_x[i].permute(1, 2, 0).numpy())
        logger.report_image(kind, "%s %02d  p=%.2f" % (val_boards[i], n + 1, scores[i]),
                            iteration=0, image=image)

# Save the model and register it. The registry entry links back to this task.
package = {"kind": "classifier", "base_model": params["model"], "image_size": size,
           "threshold": threshold, "state_dict": best["state"]}
path = os.path.join(CACHE, "models", task.id, "inspector.pt")
os.makedirs(os.path.dirname(path), exist_ok=True)
buffer = io.BytesIO()
torch.save(package, buffer)
with open(path, "wb") as fh:
    fh.write(buffer.getvalue())

name = "inspector-" + params["model"].split("/")[-1]
output = OutputModel(task=task, name=name, framework="PyTorch", tags=["pcb-inspection", "classifier"])
output.update_design(config_dict={
    "kind": "classifier", "base_model": params["model"], "image_size": size,
    "threshold": threshold, "best_epoch": best["epoch"],
    "validation": {"roc_auc": float(roc_auc_score(val_y, scores)),
                   "average_precision": float(average_precision_score(val_y, scores)),
                   **at_threshold}})
output.update_weights(weights_filename=path, auto_delete_file=False,
                      upload_uri=logger.get_default_upload_destination())
print("registered model %s (%s)" % (name, output.id), flush=True)
