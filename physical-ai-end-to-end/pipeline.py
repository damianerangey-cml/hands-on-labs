"""Step 5. The same steps, joined into a pipeline.

Each step is one of the tasks we already ran by hand. The pipeline clones
it, changes its parameters, sends it to a queue, waits for it, and passes
its result to the next step. Every step is still an ordinary task.

    register -> split -> train (three models, side by side) -> evaluate each
"""
import re

from clearml import PipelineController, Task

from common import PROJECT


def latest(task_name):
    """The id of the most recent completed task with this name."""
    found = Task.query_tasks(task_name="^%s$" % re.escape(task_name),
                             task_filter={"status": ["completed"], "order_by": ["-last_update"]})
    if not found:
        raise SystemExit("run '%s' once by hand before starting the pipeline" % task_name)
    return found[0]


MODELS = {
    "resnet18": ("3 - Train inspector (ResNet-18)", {"General/model": "microsoft/resnet-18"}),
    "convnextv2": ("3 - Train inspector (ResNet-18)", {"General/model": "facebook/convnextv2-tiny-22k-224"}),
    "anomaly": ("3 - Train anomaly detector", {}),
}

# Every step runs the newest code on this branch, not the commit of the run it is cloned from.
CODE = {"script.branch": "physical-ai-end-to-end", "script.version_num": ""}

pipe = PipelineController(project=PROJECT, name="PCB inspection: data in, model out",
                          version="1.0", add_pipeline_tags=True)
pipe.add_parameter("max_false_alarm_rate", 0.02, "False alarms we can afford on good boards")
pipe.add_parameter("target_catch_rate", 0.90, "Share of defective boards we need to catch")
pipe.add_parameter("cpu_queue", "1XCPU")
pipe.add_parameter("gpu_queue", "0.5XGPU")

pipe.add_step(name="register", base_task_id=latest("1 - Register board images"),
              execution_queue="${pipeline.cpu_queue}", task_overrides=CODE)
pipe.add_step(name="split", parents=["register"],
              base_task_id=latest("2 - Split into train, validation and test"),
              execution_queue="${pipeline.cpu_queue}", task_overrides=CODE)

for key, (base, overrides) in MODELS.items():
    pipe.add_step(
        name="train_" + key, parents=["split"], base_task_id=latest(base),
        parameter_override=dict(overrides, **{
            "General/max_false_alarm_rate": "${pipeline.max_false_alarm_rate}"}),
        execution_queue="${pipeline.gpu_queue}", task_overrides=CODE)
    pipe.add_step(
        name="evaluate_" + key, parents=["train_" + key],
        base_task_id=latest("4 - Evaluate on the test set (ResNet-18)"),
        parameter_override={
            # The model the training step registered is handed to the evaluation step.
            "General/model_id": "${train_%s.models.output.-1.id}" % key,
            "General/target_catch_rate": "${pipeline.target_catch_rate}",
            "General/max_false_alarm_rate": "${pipeline.max_false_alarm_rate}"},
        execution_queue="${pipeline.gpu_queue}", task_overrides=CODE)

# The controller is a small task of its own. It only orchestrates.
pipe.start(queue="1XCPU")
