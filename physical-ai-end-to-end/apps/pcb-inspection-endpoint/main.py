"""PCB Inspection Endpoint: serve a trained inspector from the model registry over HTTP.

POST /inspect  {"image": "<base64 image>", "board": "pcb1"}  ->  {"label", "score", "threshold", "heatmap"}

The model is taken from the registry by id, so the endpoint's task records which model it serves.
Request count and response time are reported to the task once a minute.
"""
import base64
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from clearml import InputModel, Task

from inspector import Inspector

PORT = 8080
task = Task.current_task() or Task.init(project_name="PCB Inspection", task_name="PCB Inspection Endpoint")
logger = task.get_logger()
model_id = (task.get_parameters() or {}).get("General/model_id")
if not model_id:
    raise SystemExit("No model was chosen")

model = InputModel(model_id=model_id)
task.connect(model)
device = "cuda" if torch.cuda.is_available() else "cpu"
inspector = Inspector(model.get_local_copy(), device)
task.set_parameter("dashboard/model_name", model.name)
task.set_parameter("dashboard/model_kind", "anomaly detector" if inspector.kind == "patchcore" else "classifier")
task.set_parameter("dashboard/state", "Serving on " + ("a GPU" if device == "cuda" else "CPU"))
print("serving %s (%s) on %s" % (model.name, inspector.kind, device), flush=True)

LOCK = threading.Lock()
WINDOW = []


def report():
    minute = 0
    while True:
        time.sleep(60)
        minute += 1
        with LOCK:
            taken, WINDOW[:] = list(WINDOW), []
        logger.report_scalar("requests", "per minute", len(taken), minute)
        if taken:
            logger.report_scalar("response time ms", "mean", sum(taken) / len(taken), minute)
            logger.report_scalar("response time ms", "slowest", max(taken), minute)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def reply(self, code, payload):
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply(200, {"ok": True, "model": model.name, "kind": inspector.kind,
                         "threshold": inspector.threshold})

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            image = str(body.get("image") or "")
            if "," in image[:64]:
                image = image.split(",", 1)[1]
            if not image:
                return self.reply(400, {"error": "send {\"image\": \"<base64 image>\"}"})
            started = time.time()
            with LOCK:
                answer = inspector.inspect(base64.b64decode(image), body.get("board"))
            ms = (time.time() - started) * 1000
            with LOCK:
                WINDOW.append(ms)
            answer["model"] = model.name
            answer["ms"] = round(ms, 1)
            print("inspect -> %s  score %.2f  %.0f ms" % (answer["label"], answer["score"], ms), flush=True)
            self.reply(200, answer)
        except Exception as ex:
            self.reply(500, {"error": str(ex)})


if __name__ == "__main__":
    threading.Thread(target=report, daemon=True).start()
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
