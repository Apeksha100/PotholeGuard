import base64
import csv
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

app = Flask(__name__)
app.secret_key = "potholeguard-secure-key-change-in-production"

WEIGHT_CANDIDATES = [
    ROOT / "results" / "yolov8s_pothole" / "weights" / "best.pt",
    ROOT / "runs" / "detect" / "results" / "yolov8s_pothole" / "weights" / "best.pt",
    ROOT / "best.pt",
]

FEEDBACK_DIR = ROOT / "results" / "feedback"
FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR = ROOT / "results" / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

_model = None


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_model():
    global _model
    if _model is not None:
        return _model
    from ultralytics import YOLO

    for p in WEIGHT_CANDIDATES:
        if p.exists():
            print(f"[INFO] Loading weights: {p}")
            _model = YOLO(str(p))
            return _model
    print("[WARN] best.pt not found — using yolov8n.pt")
    _model = YOLO("yolov8n.pt")
    return _model


def severity_from_box(x1, y1, x2, y2, img_w, img_h):
    area = max(0, (x2 - x1) * (y2 - y1))
    ratio = area / max(1, img_w * img_h)
    if ratio < 0.01:
        return "Small"
    if ratio < 0.04:
        return "Medium"
    return "Large"


def run_detect_on_image(img_bgr, conf=0.25):
    model = get_model()
    results = model.predict(source=img_bgr, conf=conf, imgsz=640, verbose=False)
    result = results[0]
    annotated = result.plot(line_width=2)
    h, w = img_bgr.shape[:2]
    boxes_out, confs = [], []
    if result.boxes is not None and len(result.boxes):
        for xyxy, c in zip(
            result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()
        ):
            x1, y1, x2, y2 = map(int, xyxy)
            confs.append(float(c))
            boxes_out.append(
                {
                    "conf": float(c),
                    "x": x1,
                    "y": y1,
                    "w": x2 - x1,
                    "h": y2 - y1,
                    "severity": severity_from_box(x1, y1, x2, y2, w, h),
                }
            )
    ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    b64 = base64.b64encode(buf).decode("utf-8") if ok else ""
    return {
        "image": b64,
        "count": len(boxes_out),
        "avg_conf": float(np.mean(confs)) if confs else 0.0,
        "max_conf": float(np.max(confs)) if confs else 0.0,
        "boxes": boxes_out,
        "severity_counts": {
            "Small": sum(1 for b in boxes_out if b["severity"] == "Small"),
            "Medium": sum(1 for b in boxes_out if b["severity"] == "Medium"),
            "Large": sum(1 for b in boxes_out if b["severity"] == "Large"),
        },
    }


def load_rf_importance():
    path = ROOT / "results" / "random_forest" / "feature_importance.json"
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        data["available"] = True
        return data
    return {
        "available": False,
        "groups": [
            {"name": "Shape / edges (gradients)", "importance": 0.55},
            {"name": "Color distribution", "importance": 0.30},
            {"name": "Brightness / contrast stats", "importance": 0.15},
        ],
        "note": "Train Random Forest to refresh these values from your data.",
    }


def append_jsonl(folder: Path, prefix: str, record: dict):
    day = datetime.now(timezone.utc).strftime("%Y%m%d")
    path = folder / f"{prefix}_{day}.jsonl"
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path.name


# ── Pages ──

@app.route("/")
def home():
    return render_template("home.html", active="home")


@app.route("/detect")
def detect_page():
    return render_template("detect.html", active="detect")


@app.route("/map")
def map_page():
    return render_template("map.html", active="map")


@app.route("/solutions")
def solutions_page():
    return render_template("solutions.html", active="solutions")


@app.route("/about")
def about_page():
    return render_template("about.html", active="about", rf_importance=load_rf_importance())


@app.route("/contact")
def contact_page():
    return render_template("contact.html", active="contact")


# ── API ──

@app.route("/api/detect", methods=["POST"])
def api_detect():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    file = request.files["image"]
    conf = float(request.form.get("conf", 0.25))
    arr = np.frombuffer(file.read(), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({"error": "Invalid image"}), 400
    out = run_detect_on_image(img, conf)
    out["filename"] = file.filename or "image.jpg"
    return jsonify(out)


@app.route("/api/detect_batch", methods=["POST"])
def api_detect_batch():
    files = request.files.getlist("images")
    if not files:
        return jsonify({"error": "No images uploaded"}), 400
    conf = float(request.form.get("conf", 0.25))
    results = []
    for file in files[:30]:
        arr = np.frombuffer(file.read(), dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            results.append({"filename": file.filename, "error": "Invalid image"})
            continue
        out = run_detect_on_image(img, conf)
        out["filename"] = file.filename or "image.jpg"
        results.append(out)
    return jsonify({"results": results, "total_images": len(results)})


@app.route("/api/feedback", methods=["POST"])
def api_feedback():
    payload = request.get_json(force=True, silent=True) or {}
    record = {
        "type": "detection_feedback",
        "timestamp": utc_now(),
        "filename": payload.get("filename", "unknown"),
        "mark": payload.get("mark", "incorrect"),
        "note": payload.get("note", ""),
        "boxes": payload.get("boxes", []),
    }
    name = append_jsonl(FEEDBACK_DIR, "feedback", record)
    return jsonify({"ok": True, "saved_to": name})



@app.route("/api/contact", methods=["POST"])
def api_contact():
    """Save all contact form submissions to web/feedback.json."""

    payload = request.get_json(silent=True) or {}

    name = (payload.get("name") or "").strip()
    email = (payload.get("email") or "").strip()
    message = (payload.get("message") or "").strip()

    # Validate fields
    if not name or not email or not message:
        return jsonify({
            "ok": False,
            "error": "Name, email and message are required."
        }), 400

    # feedback.json is located inside the web folder
    feedback_file = Path(__file__).resolve().parent / "feedback.json"

    # Read existing responses
    try:
        if feedback_file.exists():
            with open(feedback_file, "r", encoding="utf-8") as f:
                feedback = json.load(f)
        else:
            feedback = []

        if not isinstance(feedback, list):
            raise ValueError("Invalid feedback format")

    except (json.JSONDecodeError, OSError, ValueError):
        return jsonify({
            "ok": False,
            "error": "Could not read existing feedback."
        }), 500

    # Append new response
    record = {
        "name": name,
        "email": email,
        "message": message,
        "timestamp": utc_now()
    }

    feedback.append(record)

    # Save all responses without deleting previous ones
    try:
        with open(feedback_file, "w", encoding="utf-8") as f:
            json.dump(feedback, f, indent=4, ensure_ascii=False)

    except OSError:
        return jsonify({
            "ok": False,
            "error": "Could not save feedback."
        }), 500

    return jsonify({
        "ok": True,
        "message": "Message saved successfully."
    })

@app.route("/api/report/csv", methods=["POST"])
def api_report_csv():
    payload = request.get_json(force=True, silent=True) or {}
    rows = payload.get("rows", [])
    if not rows:
        return jsonify({"error": "No data"}), 400
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=["filename", "potholes", "small", "medium", "large", "avg_confidence"],
        extrasaction="ignore",
    )
    writer.writeheader()
    for r in rows:
        sc = r.get("severity_counts") or {}
        writer.writerow(
            {
                "filename": r.get("filename", ""),
                "potholes": r.get("count", 0),
                "small": sc.get("Small", 0),
                "medium": sc.get("Medium", 0),
                "large": sc.get("Large", 0),
                "avg_confidence": round(r.get("avg_conf", 0), 3),
            }
        )
    mem = io.BytesIO(buf.getvalue().encode("utf-8"))
    mem.seek(0)
    return send_file(
        mem,
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"pothole_report_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
    )


@app.route("/api/report/pdf", methods=["POST"])
def api_report_pdf():
    payload = request.get_json(force=True, silent=True) or {}
    rows = payload.get("rows", [])
    title = payload.get("title", "PotholeGuard Analysis Report")
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.units import mm
        from reportlab.pdfgen import canvas
    except ImportError:
        return jsonify({"error": "Install reportlab: pip install reportlab"}), 500

    mem = io.BytesIO()
    c = canvas.Canvas(mem, pagesize=A4)
    width, height = A4
    y = height - 25 * mm
    c.setFont("Helvetica-Bold", 14)
    c.drawString(20 * mm, y, title)
    y -= 8 * mm
    c.setFont("Helvetica", 9)
    c.drawString(20 * mm, y, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    y -= 10 * mm
    c.setFont("Helvetica-Bold", 9)
    c.drawString(20 * mm, y, "File")
    c.drawString(80 * mm, y, "Potholes")
    c.drawString(105 * mm, y, "S / M / L")
    c.drawString(140 * mm, y, "Avg conf")
    y -= 6 * mm
    c.setFont("Helvetica", 9)
    for r in rows[:40]:
        if y < 20 * mm:
            c.showPage()
            y = height - 20 * mm
            c.setFont("Helvetica", 9)
        sc = r.get("severity_counts") or {}
        sml = f"{sc.get('Small', 0)}/{sc.get('Medium', 0)}/{sc.get('Large', 0)}"
        c.drawString(20 * mm, y, (r.get("filename") or "")[:35])
        c.drawString(80 * mm, y, str(r.get("count", 0)))
        c.drawString(105 * mm, y, sml)
        c.drawString(140 * mm, y, f"{r.get('avg_conf', 0):.2f}")
        y -= 5.5 * mm
    c.setFont("Helvetica", 8)
    c.drawString(20 * mm, 12 * mm, "PotholeGuard — automated road surface analysis report.")
    c.save()
    mem.seek(0)
    return send_file(
        mem,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=f"pothole_report_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
    )


if __name__ == "__main__":
    print("=" * 50)
    print("PotholeGuard")
    print("Open: http://127.0.0.1:5000")
    print("=" * 50)
    app.run(host="127.0.0.1", port=5000, debug=False)
