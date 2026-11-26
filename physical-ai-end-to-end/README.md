# Physical AI, end to end

Circuit-board inspection from raw images to a model in production, one step at a time.
The code behind the Klique video of the same name.

| Step | File | What it does |
|---|---|---|
| 1 | `register_dataset.py` | Registers the board images (VisA, CC BY 4.0) as a hyper-dataset |
| 2 | `split_dataset.py` | Splits them into train, validation and test with three saved dataviews |
| 3 | `train.py` | Fine-tunes a classifier (ResNet-18 by default; any Hugging Face image model) |
| 3b | `train_anomaly.py` | Builds an anomaly detector from good boards only (PatchCore) |
| 4 | `evaluate.py` | Scores a registered model once on the test set |
| 5 | `pipeline.py` | Joins the steps into a pipeline |
| | `apps/` | The inference endpoint and the inspection station, as platform applications |

Each script is an ordinary Python file. Run it as it is, or queue it as a task.
