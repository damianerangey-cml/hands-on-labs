"""Step 4. Score a trained model on the test set.

The test set was put aside in step 2 and has not been touched since: not for
training, not for choosing the threshold. That is what makes this score a
fair estimate of how the model will do on boards it has never seen.

Every model is scored the same way, on the same images, at the threshold it
chose on validation data. So the results can be compared.
"""
import numpy as np
import torch
from clearml import InputModel, Task
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from common import BOARDS, DATAVIEWS, PROJECT, heat_overlay, load_scorer, rates, read_dataview

task = Task.init(project_name=PROJECT, task_name="4 - Evaluate on the test set",
                 task_type=Task.TaskTypes.testing,
                 auto_connect_frameworks={"pytorch": False})
params = {"model_id": "", "target_catch_rate": 0.90, "max_false_alarm_rate": 0.02}
task.connect(params)
logger = task.get_logger()
device = "cuda" if torch.cuda.is_available() else "cpu"

# The model comes from the registry, by id. The task records it as its input.
model = InputModel(model_id=params["model_id"])
task.connect(model)
package, score = load_scorer(model.get_local_copy(), device)
print("evaluating %s (%s)" % (model.name, package["kind"]), flush=True)

test_x, test_y, test_boards, _ = read_dataview(DATAVIEWS["test"], int(package["image_size"]))
test_y, test_boards = np.array(test_y), np.array(test_boards)
scores, maps = score(test_x, list(test_boards))
threshold = float(package["threshold"])
called = scores >= threshold

overall = rates(test_y, scores, threshold)
auc = float(roc_auc_score(test_y, scores))
ap = float(average_precision_score(test_y, scores))
met = (overall["catch_rate"] >= float(params["target_catch_rate"])
       and overall["false_alarm_rate"] <= float(params["max_false_alarm_rate"]))

logger.report_single_value("test ROC AUC", round(auc, 4))
logger.report_single_value("test average precision", round(ap, 4))
logger.report_single_value("test catch rate", round(overall["catch_rate"], 4))
logger.report_single_value("test false alarm rate", round(overall["false_alarm_rate"], 4))
logger.report_single_value("success criteria met", int(met))
print("test  AUC %.3f  average precision %.3f  catch rate %.3f  false alarms %.3f  -> %s"
      % (auc, ap, overall["catch_rate"], overall["false_alarm_rate"],
         "success criteria met" if met else "success criteria NOT met"), flush=True)

# By board type: an average can hide one board type the model is bad at.
rows = [["board", "test images", "defective", "defects caught", "false alarms", "catch rate"]]
for step, board in enumerate(BOARDS, start=1):
    m = test_boards == board
    r = rates(test_y[m], scores[m], threshold)
    rows.append([board, int(m.sum()), int(test_y[m].sum()),
                 int((called[m] & (test_y[m] == 1)).sum()), int((called[m] & (test_y[m] == 0)).sum()),
                 "%.0f%%" % (100 * r["catch_rate"])])
    logger.report_scalar("catch rate by board type", board, r["catch_rate"], step)
logger.report_table("results by board type", "test", iteration=0, table_plot=rows)

matrix = [[int(((test_y == t) & (called == p)).sum()) for p in (0, 1)] for t in (0, 1)]
logger.report_confusion_matrix("confusion matrix", "test", iteration=0, matrix=matrix,
                               xaxis="model says", yaxis="actually",
                               xlabels=["good", "defective"], ylabels=["good", "defective"])
precision, recall, _ = precision_recall_curve(test_y, scores)
logger.report_scatter2d("precision and recall", "test", iteration=0,
                        scatter=np.stack([recall, precision], axis=1),
                        xaxis="recall (defects caught)", yaxis="precision", mode="lines")
false_alarm, caught, _ = roc_curve(test_y, scores)
logger.report_scatter2d("ROC curve", "test", iteration=0,
                        scatter=np.stack([false_alarm, caught], axis=1),
                        xaxis="false alarm rate", yaxis="catch rate", mode="lines")

# Debug samples: look at what the model got right and wrong.
from PIL import Image  # noqa: E402

order = np.argsort(-scores)
groups = {
    "defects caught": [i for i in order if test_y[i] == 1 and called[i]][:12],
    "missed defects": [i for i in order[::-1] if test_y[i] == 1 and not called[i]][:12],
    "false alarms": [i for i in order if test_y[i] == 0 and called[i]][:12],
}
for kind, picks in groups.items():
    for n, i in enumerate(picks):
        if maps is not None:
            image = heat_overlay(test_x[i], maps[i], low=threshold * 0.5, high=threshold * 3)
        else:
            image = Image.fromarray(test_x[i].permute(1, 2, 0).numpy())
        logger.report_image(kind, "%s %02d  score=%.2f" % (test_boards[i], n + 1, scores[i]),
                            iteration=0, image=image)

# Write the test result onto the registry entry, so it travels with the model.
model.set_metadata("test_catch_rate", "%.4f" % overall["catch_rate"])
model.set_metadata("test_false_alarm_rate", "%.4f" % overall["false_alarm_rate"])
model.set_metadata("test_roc_auc", "%.4f" % auc)
model.set_metadata("success_criteria_met", str(bool(met)))
