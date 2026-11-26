"""PCB inspection station: a page for an operator at the inspection line.

The page shows boards from the held-out test set. Pressing Inspect sends the board to the model
served by a running PCB Inspection Endpoint instance and shows its answer: good or defective, the
score, and for an anomaly detector a heat map of where the board looks wrong.
Requests go through this server, which adds the platform token, so the browser never holds one.
"""
import base64
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from clearml.backend_api import Session
from clearml.hyperdatasets import DataView

PORT = int(os.environ.get("INSPECTION_PORT", "8765"))
ENDPOINT_NAME = os.environ.get("INSPECTION_ENDPOINT", "pcb_inspector")
TEST_DATAVIEW = os.environ.get("INSPECTION_DATAVIEW", "pcb-test")
MAX_UPLOAD = 6 * 1024 * 1024
HERE = Path(__file__).resolve().parent
SESSION = Session()
LOCK = threading.Lock()
CACHE = {"at": 0.0, "deployment": None}


def pick_samples(count=8, seed=7):
    """Boards from the test dataview: half defective, half good, spread over the board types."""
    by_group = {}
    for entry in DataView.get(dataview_name=TEST_DATAVIEW).get_iterator():
        meta = getattr(entry, "metadata", None) or getattr(entry, "_metadata", {}) or {}
        by_group.setdefault((meta.get("label"), meta.get("board")), []).append(entry)
    rng = random.Random(seed)
    picked = []
    for label in ("defective", "good"):
        boards = sorted(b for (l, b) in by_group if l == label)
        for i in range(count // 2):
            board = boards[i % len(boards)]
            entry = rng.choice(by_group[(label, board)])
            picked.append((entry, label, board))
    rng.shuffle(picked)
    samples = []
    for n, (entry, label, board) in enumerate(picked, start=1):
        local = entry.sub_data_entries[0].get_local_source(raise_on_error=True)
        name = "board_%02d.jpg" % n
        (HERE / name).write_bytes(Path(local).read_bytes())
        samples.append({"file": name, "board": board, "truth": label})
    return samples


SAMPLES = pick_samples()
SAMPLE_FILES = {s["file"] for s in SAMPLES}


def api(service, action, body):
    res = SESSION.send_request(service, action, method="post", json=body)
    data = res.json()
    if res.status_code != 200:
        raise RuntimeError("{}.{}: {}".format(service, action, (data.get("meta") or {}).get("result_msg")))
    return data["data"]


def find_deployment(force=False):
    """The newest running endpoint instance that serves the inspector, or None."""
    with LOCK:
        if not force and CACHE["deployment"] and time.time() - CACHE["at"] < 30:
            return CACHE["deployment"]
    tasks = api(
        "tasks",
        "get_all_ex",
        {
            "type": ["application"],
            "status": ["in_progress"],
            "search_hidden": True,
            "page_size": 200,
            "order_by": ["-started"],
            "only_fields": ["name", "started", "hyperparams", "user.name", "project.name"],
        },
    )["tasks"]
    found = None
    for task in tasks:
        dash = {k: v.get("value") for k, v in ((task.get("hyperparams") or {}).get("dashboard") or {}).items()}
        if dash.get("endpoint") and dash.get("endpoint_name") == ENDPOINT_NAME:
            found = {
                "id": task["id"],
                "name": task.get("name"),
                "project": (task.get("project") or {}).get("name"),
                "model": dash.get("model_name"),
                "endpoint_name": dash.get("endpoint_name"),
                "kind": dash.get("model_kind"),
                "endpoint_url": dash["endpoint"].rstrip("/") + "/inspect",
                "started": task.get("started"),
            }
            break
    with LOCK:
        CACHE.update(at=time.time(), deployment=found)
    return found


def inspect(image_b64, board=None):
    """Send one board to the deployed inspector; report its answer and how long the call took."""
    deployment = find_deployment() or find_deployment(force=True)
    if not deployment:
        return {"ok": False, "error": "No running PCB Inspection Endpoint instance was found. "
                                      "Launch one and try again."}
    req = urllib.request.Request(
        deployment["endpoint_url"],
        data=json.dumps({"image": image_b64, "board": board}).encode(),
        method="POST",
        headers={"Content-Type": "application/json", "Authorization": "Bearer {}".format(SESSION.token)},
    )
    started = time.time()
    try:
        with urllib.request.urlopen(req, timeout=60) as res:
            status, text = res.status, res.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as err:
        status, text = err.code, err.read().decode("utf-8", "replace")
    except Exception as ex:  # no route, timeout, DNS
        status, text = 0, str(ex)
    ms = int((time.time() - started) * 1000)
    try:
        answer = json.loads(text)
    except ValueError:
        answer = None
    if status != 200 or not isinstance(answer, dict) or "label" not in answer:
        with LOCK:
            CACHE["at"] = 0.0  # look the deployment up again next time
        return {"ok": False, "ms": ms, "error": "The endpoint answered {}: {}".format(status or "nothing", text[:300])}
    return {"ok": True, "ms": ms, "label": answer["label"], "score": answer.get("score"),
            "threshold": answer.get("threshold", 0.5), "heatmap": answer.get("heatmap"),
            "deployment": deployment["name"], "model": deployment["model"]}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # keep the task log to the calls that matter
        pass

    def reply(self, code, payload, content_type="application/json", cache="no-store"):
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0].rstrip("/")
        try:
            name = path.rsplit("/", 1)[-1]
            if path.endswith("/health"):
                self.reply(200, {"ok": True})
            elif path.endswith("/api/state"):
                self.reply(200, {"deployment": find_deployment(force=True), "endpoint_name": ENDPOINT_NAME,
                                 "samples": [{"file": s["file"], "board": s["board"]} for s in SAMPLES]})
            elif "/sample/" in path and name in SAMPLE_FILES:
                self.reply(200, (HERE / name).read_bytes(), "image/jpeg", "max-age=3600")
            else:
                self.reply(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        except Exception as ex:
            self.reply(500, {"error": str(ex)})

    def do_POST(self):
        path = self.path.split("?")[0].rstrip("/")
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_UPLOAD * 2:
                return self.reply(413, {"ok": False, "error": "That image is too large (6 MB at most)"})
            body = json.loads(self.rfile.read(length) or b"{}")
            if not path.endswith("/api/inspect"):
                return self.reply(404, {"error": "not found"})
            sample = next((s for s in SAMPLES if s["file"] == body.get("sample")), None)
            if sample:
                image = base64.b64encode((HERE / sample["file"]).read_bytes()).decode()
            else:
                image = str(body.get("image") or "")
                if "," in image[:64]:
                    image = image.split(",", 1)[1]
                if not image:
                    return self.reply(400, {"ok": False, "error": "No board was sent"})
            result = inspect(image, sample["board"] if sample else None)
            if sample and result.get("ok"):
                # The truth is only told after the inspector has answered
                result["truth"] = sample["truth"]
                result["correct"] = sample["truth"] == result["label"]
            print("inspect {} -> {} score={} in {} ms".format(
                sample["file"] if sample else "upload", result.get("label") or result.get("error"),
                result.get("score"), result.get("ms")), flush=True)
            self.reply(200, result)
        except Exception as ex:
            self.reply(500, {"ok": False, "error": str(ex)})


if __name__ == "__main__":
    print("PCB inspection station listening on port {}; endpoint name '{}'; {} sample boards".format(
        PORT, ENDPOINT_NAME, len(SAMPLES)), flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
