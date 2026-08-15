import cv2
import csv
import json
import time
import socket
import threading
import math
import urllib.parse
import urllib.request
from collections import deque
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from zoneinfo import ZoneInfo
from arduino.app_utils import App, Bridge

try:
    import joblib
    import numpy as np
    import pandas as pd
    from predict_rain_live import EXPECTED_FEATURES, calculate_latest_features
except Exception as exc:
    joblib = None
    np = None
    pd = None
    EXPECTED_FEATURES = []
    calculate_latest_features = None
    PREDICTION_IMPORT_ERROR = exc
else:
    PREDICTION_IMPORT_ERROR = None

CAMERA_DEVICE = "/dev/video0"
WEB_PORT = 7000

PYTHON_DIR = Path(__file__).resolve().parent
MODEL_PATH = PYTHON_DIR / "rain_model_combined_parameters_no_time.joblib"
LOG_INTERVAL_SEC = 60
BEE_ROLLING_WINDOW_SEC = 30 * 60
LOG_START_HOUR = 5
LOG_END_HOUR = 19
PREDICTION_START_MINUTE = 6 * 60 + 30
PREDICTION_END_MINUTE = 18 * 60 + 30
PREDICTION_MIN_HISTORY_MINUTES = 30
PREDICTION_HORIZON_MINUTES = 15
METRIC_DELTA_SEC = 30 * 60
WEATHER_REFRESH_SEC = 10 * 60
OPEN_METEO_LATITUDE = 13.0135
OPEN_METEO_LONGITUDE = 77.5735
CSV_LOG_DIRECTORY = PYTHON_DIR / "data_logs"
LOCAL_TIMEZONE = ZoneInfo("Asia/Kolkata")

CSV_COLUMNS = [
    "Timestamp",
    "Temperature",
    "Humidity",
    "Pressure",
    "Pressure delta 30 min",
    "Lux",
    "Lux delta 30 min",
    "BeeIn over the last 1 minute",
    "BeeOut over the last 1 minute",
    "Bee activity (in + out)",
    "Net bee flow (out-in)",
    "RainNow_API",
    "RainNow_Visual",
    "RainProbability_2h_API",
]

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

ROI_X1 = 0
ROI_Y1 = 0
ROI_X2 = 440
ROI_Y2 = FRAME_HEIGHT

COUNT_LINE_FRACTION = 0.35
MIN_CONTOUR_AREA = 15
MAX_TRACK_DISTANCE_PX = 120
MIN_CROSSING_TRAVEL_PX = 12
TRACK_TTL_SEC = 0.35
CROSSING_ZONE_PX = 70
MAX_SIMULTANEOUS_CANDIDATES = 4

OUTGOING_MAX_TRACK_DISTANCE_PX = 60
OUTGOING_MIN_DX_PX = 18
OUTGOING_MAX_DY_PX = 80
OUTGOING_COOLDOWN_SEC = 0.15
OUTGOING_STREAK_MIN_AREA = 20
OUTGOING_STREAK_MAX_AREA = 2500
OUTGOING_FLOW_MIN_POINTS = 3
OUTGOING_FLOW_MIN_LEFTWARD_DX = 0.75
OUTGOING_FLOW_MAX_ABS_DY = 8.0
OUTGOING_MIN_MOVEMENT_PX = 4.0
HIVE_ENTRANCE_X = 290
HIVE_ENTRANCE_Y = 138
OUTGOING_LAUNCH_RADIUS_PX = 55
OUTGOING_FAST_RADIUS_PX = 75
OUTGOING_MIN_RADIAL_TRAVEL_PX = 30
OUTGOING_MIN_RADIAL_FLOW_PX = 0.75
INCOMING_ARRIVAL_RADIUS_PX = 55
INCOMING_MIN_APPROACH_TRAVEL_PX = 40


DETECTION_COOLDOWN_SEC = 0.3

background_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=120,
    varThreshold=14,
    detectShadows=False
)

latest_sample = {
    "sample": None,
    "lux": None,
    "pressure_hpa": None,
    "temperature_c": None,
    "humidity_percent": None,
    "ts": None,
}

last_detection = {
    "detected": False,
    "ts": None,
    "sensor_snapshot": None,
    "blob_count": 0,
    "travel_px": 0.0,
    "label": "Waiting",
}

latest_frame_jpeg = None
state_lock = threading.Lock()
last_detection_ts = 0.0

tracks = []
next_track_id = 1

incoming_count = 0
outgoing_count = 0
bee_count_events = deque(maxlen=20000)
counter_date = datetime.now(LOCAL_TIMEZONE).date()

previous_gray_roi = None
last_outgoing_fast_ts = 0.0

metric_history = deque(maxlen=180)
weather_cache = {
    "updated_monotonic": None,
    "rain_now": "UNKNOWN",
    "rain_probability_2h": None,
    "rain_probability_15min": None,
}
manual_rain_check = {
    "value": "UNKNOWN",
    "ts": None,
}
rain_model = None
rain_threshold = 0.5
rain_prediction_enabled = False
last_prediction_timestamp = None
latest_rain_prediction = {
    "timestamp": None,
    "status": "not_started",
    "rain_probability": None,
    "rain_prediction": None,
}

def record_environment_sample(sample, lux, pressure_hpa, temperature_c, humidity_percent):
    with state_lock:
        latest_sample["sample"] = int(sample)
        latest_sample["lux"] = float(lux)
        latest_sample["pressure_hpa"] = float(pressure_hpa)
        latest_sample["temperature_c"] = float(temperature_c)
        latest_sample["humidity_percent"] = float(humidity_percent)
        latest_sample["ts"] = time.time()


def record_environment_status(message):
    print("sensor status=%s" % message, flush=True)


def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "localhost"


def update_detection(label, blob_count, travel_px):
    global last_detection_ts

    now = time.time()
    if now - last_detection_ts < DETECTION_COOLDOWN_SEC:
        return

    last_detection_ts = now

    with state_lock:
        snapshot = dict(latest_sample)
        last_detection["detected"] = True
        last_detection["ts"] = now
        last_detection["sensor_snapshot"] = snapshot
        last_detection["blob_count"] = int(blob_count)
        last_detection["travel_px"] = float(travel_px)
        last_detection["label"] = label


def center_of_box(box):
    x, y, w, h = box
    return (x + w / 2.0, y + h / 2.0)


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def distance_from_hive_entrance(center):
    return dist(center, (HIVE_ENTRANCE_X, HIVE_ENTRANCE_Y))


def reset_daily_counts_if_needed():
    global incoming_count, outgoing_count, counter_date, tracks

    today = datetime.now(LOCAL_TIMEZONE).date()
    if today == counter_date:
        return

    with state_lock:
        if today != counter_date:
            incoming_count = 0
            outgoing_count = 0
            bee_count_events.clear()
            tracks.clear()
            counter_date = today


def prune_bee_count_events_locked(now):
    while bee_count_events and now - bee_count_events[0][0] > BEE_ROLLING_WINDOW_SEC:
        bee_count_events.popleft()


def record_bee_count(direction, now=None):
    global incoming_count, outgoing_count

    if now is None:
        now = time.time()

    with state_lock:
        if direction == "incoming":
            incoming_count += 1
        elif direction == "outgoing":
            outgoing_count += 1
        else:
            return

        bee_count_events.append((now, direction))
        prune_bee_count_events_locked(now)


def side_of_line(center):
    line_x = FRAME_WIDTH * COUNT_LINE_FRACTION
    return "left" if center[0] < line_x else "right"

def near_count_line(center):
    line_x = FRAME_WIDTH * COUNT_LINE_FRACTION
    return abs(center[0] - line_x) <= CROSSING_ZONE_PX

def update_tracks(boxes):
    global tracks, next_track_id, incoming_count, outgoing_count, last_outgoing_fast_ts

    now = time.time()
    detections = [{"box": box, "center": center_of_box(box), "matched": False} for box in boxes]
    counted_events = []

    for track in tracks:
        best = None
        best_dist = None

        for det in detections:
            if det["matched"]:
                continue

            d = dist(track["last_center"], det["center"])

            if d <= MAX_TRACK_DISTANCE_PX and (best_dist is None or d < best_dist):
                best = det
                best_dist = d

        if best is not None:
            best["matched"] = True
            previous_side = track["side"]

            track["last_center"] = best["center"]
            track["last_box"] = best["box"]
            track["last_seen"] = now
            track["path"].append(best["center"])
            track["side"] = side_of_line(best["center"])

            horizontal_travel = track["last_center"][0] - track["first_center"][0]
            abs_horizontal_travel = abs(horizontal_travel)
            entrance_distance = distance_from_hive_entrance(track["last_center"])
            radial_travel = entrance_distance - track["first_entrance_distance"]
            approach_travel = track["first_entrance_distance"] - entrance_distance

            if (
                not track["counted"]
                and track["started_in_launch_zone"]
                and radial_travel >= OUTGOING_MIN_RADIAL_TRAVEL_PX
            ):
                track["counted"] = True
                if now - last_outgoing_fast_ts >= OUTGOING_COOLDOWN_SEC:
                    record_bee_count("outgoing", now)
                    last_outgoing_fast_ts = now
                    counted_events.append(("Outgoing launch counted", radial_travel))

            if (
                not track["counted"]
                and not track["started_in_launch_zone"]
                and entrance_distance <= INCOMING_ARRIVAL_RADIUS_PX
                and approach_travel >= INCOMING_MIN_APPROACH_TRAVEL_PX
            ):
                record_bee_count("incoming", now)
                track["counted"] = True
                counted_events.append(("Incoming arrival counted", approach_travel))

            if not track["counted"] and previous_side != track["side"]:
                if abs_horizontal_travel >= MIN_CROSSING_TRAVEL_PX:
                    if horizontal_travel > 0:
                        record_bee_count("incoming", now)
                        track["counted"] = True
                        counted_events.append(("Incoming counted", abs_horizontal_travel))

    for det in detections:
        if det["matched"]:
            continue

        first_entrance_distance = distance_from_hive_entrance(det["center"])
        tracks.append({
            "id": next_track_id,
            "first_center": det["center"],
            "last_center": det["center"],
            "last_box": det["box"],
            "first_seen": now,
            "last_seen": now,
            "path": [det["center"]],
            "side": side_of_line(det["center"]),
            "counted": False,
            "first_entrance_distance": first_entrance_distance,
            "started_in_launch_zone": first_entrance_distance <= OUTGOING_LAUNCH_RADIUS_PX,
        })
        next_track_id += 1

    tracks = [t for t in tracks if now - t["last_seen"] <= TRACK_TTL_SEC]

    return counted_events

def detect_fast_outgoing(frame, gray_roi):
    global previous_gray_roi, last_outgoing_fast_ts, outgoing_count

    now = time.time()

    if previous_gray_roi is None:
        previous_gray_roi = gray_roi.copy()
        return []

    prev_gray = previous_gray_roi
    diff = cv2.absdiff(prev_gray, gray_roi)
    previous_gray_roi = gray_roi.copy()

    _, diff_mask = cv2.threshold(diff, 28, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    diff_mask = cv2.dilate(diff_mask, kernel, iterations=1)

    contours, _ = cv2.findContours(
        diff_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    fast_boxes = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < OUTGOING_STREAK_MIN_AREA or area > OUTGOING_STREAK_MAX_AREA:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        # Direction is established by optical-flow speed below. Do not reject
        # vertical or diagonal takeoffs based on the contour's shape.
        if w < 2 or h < 2:
            continue

        full_x = x + ROI_X1
        full_y = y + ROI_Y1
        center = (full_x + w / 2.0, full_y + h / 2.0)

        if distance_from_hive_entrance(center) > OUTGOING_FAST_RADIUS_PX:
            continue

        margin = 4
        x1 = max(x - margin, 0)
        y1 = max(y - margin, 0)
        x2 = min(x + w + margin, gray_roi.shape[1])
        y2 = min(y + h + margin, gray_roi.shape[0])

        prev_patch = prev_gray[y1:y2, x1:x2]
        curr_patch = gray_roi[y1:y2, x1:x2]

        points = cv2.goodFeaturesToTrack(
            prev_patch,
            maxCorners=12,
            qualityLevel=0.01,
            minDistance=2
        )

        if points is None:
            continue

        next_points, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_patch,
            curr_patch,
            points,
            None,
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )

        if next_points is None or status is None:
            continue

        movement_values = []
        radial_flow_values = []
        
        for p0, p1, st in zip(points, next_points, status):
            if st[0] != 1:
                continue
        
            dx = float(p1[0][0] - p0[0][0])
            dy = float(p1[0][1] - p0[0][1])

            movement_values.append(math.hypot(dx, dy))

            p0_full = (
                ROI_X1 + x1 + float(p0[0][0]),
                ROI_Y1 + y1 + float(p0[0][1]),
            )
            p1_full = (
                ROI_X1 + x1 + float(p1[0][0]),
                ROI_Y1 + y1 + float(p1[0][1]),
            )
            radial_flow_values.append(
                distance_from_hive_entrance(p1_full)
                - distance_from_hive_entrance(p0_full)
            )
        
        if len(movement_values) < OUTGOING_FLOW_MIN_POINTS:
            continue
        
        # Median prevents one erroneous optical-flow point triggering a count.
        movement_values.sort()
        median_movement = movement_values[len(movement_values) // 2]

        if median_movement < OUTGOING_MIN_MOVEMENT_PX:
            continue

        radial_flow_values.sort()
        median_radial_flow = radial_flow_values[len(radial_flow_values) // 2]

        if median_radial_flow < OUTGOING_MIN_RADIAL_FLOW_PX:
            continue

        fast_boxes.append((full_x, full_y, w, h))

    if len(fast_boxes) > 0 and now - last_outgoing_fast_ts >= OUTGOING_COOLDOWN_SEC:
        record_bee_count("outgoing", now)
        last_outgoing_fast_ts = now
        update_detection("Outgoing fast counted", len(fast_boxes), 0.0)

    return fast_boxes

def camera_loop():
    global latest_frame_jpeg

    print("Opening camera...", flush=True)
    cap = cv2.VideoCapture(CAMERA_DEVICE, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 120)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        print("ERROR: Could not open camera", flush=True)
        return

    print("Camera opened. Starting ROI dark blob directional counting.", flush=True)
    print("Requested/Reported FPS:", cap.get(cv2.CAP_PROP_FPS))

    while True:
        ok, frame = cap.read()

        if not ok:
            print("WARNING: Could not read camera frame, reopening camera", flush=True)
            cap.release()
            time.sleep(0.5)
            cap = cv2.VideoCapture(CAMERA_DEVICE, cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FPS, 120)
            time.sleep(0.5)
            continue

        reset_daily_counts_if_needed()

        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
        roi = frame[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2]

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        fast_outgoing_boxes = detect_fast_outgoing(frame, gray)
        
        mask = background_subtractor.apply(gray)
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        mask = cv2.dilate(mask, kernel, iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        moving_boxes = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
        
            if area < MIN_CONTOUR_AREA:
                continue
        
            x, y, w, h = cv2.boundingRect(contour)
        
            if w < 1 or h < 1:
                continue
        
            full_x = x + ROI_X1
            full_y = y + ROI_Y1
            moving_boxes.append((full_x, full_y, w, h))
        
        if len(moving_boxes) > MAX_SIMULTANEOUS_CANDIDATES:
            accepted_boxes = []
            counted_events = []
            tracks.clear()
        else:
            accepted_boxes = moving_boxes
            counted_events = update_tracks(accepted_boxes)
            

        if len(accepted_boxes) > 0:
            update_detection("Candidate seen", len(accepted_boxes), 0.0)

        if len(counted_events) > 0:
            label, travel = counted_events[-1]
            update_detection(label, len(accepted_boxes), travel)

        for (x, y, w, h) in accepted_boxes:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 220, 255), 2)
            cv2.putText(
                frame,
                "candidate",
                (x, max(y - 6, 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 220, 255),
                1,
            )

        for (x, y, w, h) in fast_outgoing_boxes:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 80, 80), 2)
            cv2.putText(
                frame,
                "fast outgoing",
                (x, max(y - 6, 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 80, 80),
                1,
            )
    
        cv2.rectangle(frame, (ROI_X1, ROI_Y1), (ROI_X2, ROI_Y2), (0, 160, 255), 2)
        cv2.putText(frame, "active area", (ROI_X1 + 8, ROI_Y1 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 160, 255), 1)

        line_x = int(FRAME_WIDTH * COUNT_LINE_FRACTION)
        cv2.line(frame, (line_x, ROI_Y1), (line_x, ROI_Y2), (255, 255, 0), 1)
        cv2.putText(frame, "count line", (line_x + 6, ROI_Y1 + 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)

        cv2.circle(
            frame,
            (HIVE_ENTRANCE_X, HIVE_ENTRANCE_Y),
            OUTGOING_LAUNCH_RADIUS_PX,
            (255, 0, 255),
            1,
        )
        cv2.putText(
            frame,
            "hive entrance zone",
            (HIVE_ENTRANCE_X + 10, HIVE_ENTRANCE_Y - OUTGOING_LAUNCH_RADIUS_PX - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 0, 255),
            1,
        )

        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok:
            with state_lock:
                latest_frame_jpeg = encoded.tobytes()


HTML = b"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>UNO Q Insect Monitor</title>
  <style>
    body { margin: 0; font-family: Arial, sans-serif; background: #101418; color: #eef3f7; }
    header { padding: 16px 20px; background: #182028; border-bottom: 1px solid #2d3944; }
    h1 { margin: 0; font-size: 20px; font-weight: 600; }
    main { display: grid; grid-template-columns: 1fr 320px; gap: 16px; padding: 16px; }
    .video { width: 100%; background: #050607; border: 1px solid #2d3944; }
    .panel { display: grid; gap: 12px; }
    .count-grid, .metric-grid, .risk-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
    .card { background: #182028; border: 1px solid #2d3944; border-radius: 8px; padding: 14px; }
    .label { color: #aab7c4; font-size: 12px; text-transform: uppercase; margin-bottom: 6px; }
    .value { font-size: 22px; font-weight: 600; }
    .small { color: #aab7c4; font-size: 13px; line-height: 1.4; }
    .risk-value { color: #ffd166; }
    .risk-note { grid-column: 1 / -1; }
    .rain-controls { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }
    .rain-controls button { border: 1px solid #455563; background: #101418; color: #eef3f7; padding: 8px; cursor: pointer; }
    .rain-controls button.active { border-color: #ffd166; color: #ffd166; }
    @media (max-width: 900px) { main { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <header><h1>UNO Q Insect Monitor</h1></header>
  <main>
    <section><img class="video" src="/video.mjpg"></section>
    <aside class="panel">
      <div class="count-grid">
        <div class="card"><div class="label">In today</div><div id="incoming" class="value">0</div></div>
        <div class="card"><div class="label">Out today</div><div id="outgoing" class="value">0</div></div>
        <div class="card"><div class="label">In 30 min</div><div id="incomingWindow" class="value">0</div></div>
        <div class="card"><div class="label">Out 30 min</div><div id="outgoingWindow" class="value">0</div></div>
      </div>
      <div class="card"><div class="label">Net today</div><div id="net" class="value">0</div></div>
      <div class="metric-grid">
        <div class="card"><div class="label">Lux</div><div id="lux" class="value">--</div></div>
        <div class="card"><div class="label">Temperature</div><div id="temperature" class="value">--</div></div>
        <div class="card"><div class="label">Humidity</div><div id="humidity" class="value">--</div></div>
        <div class="card"><div class="label">Pressure</div><div id="pressure" class="value">--</div></div>
      </div>
      <div class="card">
        <div class="label">Rain risk - Bee model</div>
        <div id="rainRiskLabel" class="value risk-value">NA</div>
        <div class="risk-grid" style="margin-top:10px">
          <div><div class="label">Risk score</div><div id="rainRiskScore" class="small">NA</div></div>
          <div><div class="label">Threshold</div><div id="rainRiskThreshold" class="small">10%</div></div>
          <div class="risk-note"><div id="rainRiskNote" class="small">Waiting for model reading</div></div>
        </div>
      </div>
      <div class="card"><div class="label">Probability of rain in 15 min - API</div><div id="rainApi15" class="value">NA</div></div>
      <div class="card">
        <div class="label">Visual Rain Check</div>
        <div class="rain-controls">
          <button data-rain="YES" onclick="setRainVisual('YES')">Yes</button>
          <button data-rain="NO" onclick="setRainVisual('NO')">No</button>
          <button data-rain="UNKNOWN" onclick="setRainVisual('UNKNOWN')">Clear</button>
        </div>
        <div id="rainVisual" class="small" style="margin-top:8px">UNKNOWN</div>
      </div>
      <div class="card"><div class="label">Sensor Sample</div><div id="sample" class="small">Waiting for sensor data</div></div>
    </aside>
  </main>
  <script>
    function fmt(value, suffix) {
      if (value === null || value === undefined) return "--";
      return Number(value).toFixed(2) + suffix;
    }
    function fmtAge(value) {
      if (value === null || value === undefined) return "--";
      return Number(value).toFixed(1) + "s";
    }
    function fmtProbabilityUnit(value) {
      if (value === null || value === undefined) return "NA";
      return (Number(value) * 100).toFixed(1) + "%";
    }
    function fmtProbabilityPercent(value) {
      if (value === null || value === undefined) return "NA";
      return Number(value).toFixed(0) + "%";
    }
    function rainRisk(probability) {
      if (probability === null || probability === undefined) {
        return {label: "NA", score: "NA", threshold: "10%", note: "Waiting for model reading"};
      }
      const percent = Number(probability) * 100;
      if (percent < 5) {
        return {label: "Low", score: percent.toFixed(1) + "%", threshold: "10%", note: "No strong pre-rain pattern detected"};
      }
      if (percent < 10) {
        return {label: "Medium", score: percent.toFixed(1) + "%", threshold: "10%", note: "Conditions are becoming more rain-like"};
      }
      if (percent < 15) {
        return {label: "High", score: percent.toFixed(1) + "%", threshold: "10%", note: "Rain-warning pattern detected"};
      }
      return {label: "Very high", score: percent.toFixed(1) + "%", threshold: "10%", note: "Strong rain-warning pattern detected"};
    }
    async function setRainVisual(value) {
      await fetch("/rain-visual", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({value: value})
      });
      refresh();
    }
    async function refresh() {
      const res = await fetch("/status.json");
      const data = await res.json();
      const s = data.latest_sample;

      document.getElementById("incoming").textContent = data.counts.incoming;
      document.getElementById("outgoing").textContent = data.counts.outgoing;
      document.getElementById("incomingWindow").textContent = data.counts.incoming_last_30min;
      document.getElementById("outgoingWindow").textContent = data.counts.outgoing_last_30min;
      document.getElementById("net").textContent = data.counts.net;

      document.getElementById("lux").textContent = fmt(s.lux, " lx");
      document.getElementById("temperature").textContent = fmt(s.temperature_c, " C");
      document.getElementById("humidity").textContent = fmt(s.humidity_percent, " %RH");
      document.getElementById("pressure").textContent = fmt(s.pressure_hpa, " hPa");
      const beeRisk = rainRisk(data.latest_rain_prediction.rain_probability);
      document.getElementById("rainRiskLabel").textContent = beeRisk.label;
      document.getElementById("rainRiskScore").textContent = beeRisk.score;
      document.getElementById("rainRiskThreshold").textContent = beeRisk.threshold;
      document.getElementById("rainRiskNote").textContent = beeRisk.note;
      document.getElementById("rainApi15").textContent = fmtProbabilityPercent(data.weather_api.rain_probability_15min);

      const rainValue = data.manual_rain_check.value;
      document.getElementById("rainVisual").textContent = rainValue;
      document.querySelectorAll("[data-rain]").forEach((button) => {
        button.classList.toggle("active", button.dataset.rain === rainValue);
      });

      if (s.sample === null) {
        document.getElementById("sample").textContent = "Waiting for sensor data";
      } else {
        document.getElementById("sample").textContent = "Sample " + s.sample + ", age " + fmtAge(data.sensor_age_sec);
      }

    }
    setInterval(refresh, 1000);
    refresh();
  </script>
</body>
</html>
"""

def build_status_payload():
    reset_daily_counts_if_needed()

    now = time.time()

    with state_lock:
        prune_bee_count_events_locked(now)
        sample = dict(latest_sample)
        detection = dict(last_detection)
        rain_check = dict(manual_rain_check)
        rain_prediction = dict(latest_rain_prediction)
        incoming = incoming_count
        outgoing = outgoing_count
        incoming_last_30min = sum(1 for _, direction in bee_count_events if direction == "incoming")
        outgoing_last_30min = sum(1 for _, direction in bee_count_events if direction == "outgoing")

    weather = get_weather_snapshot()

    return {
        "latest_sample": sample,
        "sensor_age_sec": None if sample["ts"] is None else now - sample["ts"],
        "last_detection": detection,
        "manual_rain_check": rain_check,
        "latest_rain_prediction": rain_prediction,
        "weather_api": weather,
        "detection_age_sec": None if detection["ts"] is None else now - detection["ts"],
        "counts": {
            "incoming": incoming,
            "outgoing": outgoing,
            "incoming_last_30min": incoming_last_30min,
            "outgoing_last_30min": outgoing_last_30min,
            "net": incoming - outgoing,
        },
    }


def csv_number(value, decimals=2):
    if value is None:
        return ""
    return ("%%.%df" % decimals) % float(value)


def json_safe_value(value):
    if np is not None and isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    return value


def update_latest_rain_prediction(prediction):
    global latest_rain_prediction

    safe_prediction = {
        key: json_safe_value(value)
        for key, value in prediction.items()
    }

    with state_lock:
        latest_rain_prediction = safe_prediction

    print(json.dumps(safe_prediction, sort_keys=True), flush=True)


def prediction_window_status(timestamp):
    local_timestamp = timestamp
    if local_timestamp.tzinfo is None:
        local_timestamp = local_timestamp.replace(tzinfo=LOCAL_TIMEZONE)
    else:
        local_timestamp = local_timestamp.astimezone(LOCAL_TIMEZONE)

    minute_of_day = local_timestamp.hour * 60 + local_timestamp.minute
    return PREDICTION_START_MINUTE <= minute_of_day <= PREDICTION_END_MINUTE


def is_missing_feature_value(value):
    if value is None:
        return True
    if pd is not None:
        try:
            if bool(pd.isna(value)):
                return True
        except (TypeError, ValueError):
            pass
    try:
        return bool(math.isnan(float(value)))
    except (TypeError, ValueError):
        return False


def load_rain_prediction_model():
    global rain_model, rain_threshold, rain_prediction_enabled

    if PREDICTION_IMPORT_ERROR is not None:
        print("ERROR: Rain prediction disabled; import failed: %s" % PREDICTION_IMPORT_ERROR, flush=True)
        return

    try:
        model_artifact = joblib.load(MODEL_PATH)
        feature_columns = list(model_artifact["feature_columns"])
        expected_features = list(EXPECTED_FEATURES)

        if feature_columns != expected_features:
            print(
                "ERROR: Rain prediction disabled; model feature columns do not match EXPECTED_FEATURES.",
                flush=True,
            )
            print("Model features: %s" % feature_columns, flush=True)
            print("Expected features: %s" % expected_features, flush=True)
            return

        rain_model = model_artifact["model"]
        rain_threshold = float(model_artifact.get("classification_threshold", 0.5))
        rain_prediction_enabled = True
        print("Rain prediction model loaded: %s" % MODEL_PATH, flush=True)
    except Exception as exc:
        print("ERROR: Rain prediction disabled; model load failed: %s" % exc, flush=True)


def run_rain_prediction_after_log_write(log_path, row_timestamp, row):
    global last_prediction_timestamp

    timestamp_text = row["Timestamp"]

    if last_prediction_timestamp == timestamp_text:
        return

    if not prediction_window_status(row_timestamp):
        last_prediction_timestamp = timestamp_text
        update_latest_rain_prediction({
            "timestamp": timestamp_text,
            "status": "outside_prediction_window",
            "rain_probability": None,
            "rain_prediction": None,
        })
        return

    rain_now_visual_yes = str(row.get("RainNow_Visual", "UNKNOWN")).upper() == "YES"

    if not rain_prediction_enabled:
        last_prediction_timestamp = timestamp_text
        update_latest_rain_prediction({
            "timestamp": timestamp_text,
            "status": "prediction_disabled",
            "rain_probability": None,
            "rain_prediction": None,
        })
        return

    try:
        log_frame = pd.read_csv(log_path)
        latest_timestamp, features, history_minutes = calculate_latest_features(log_frame)
        latest_timestamp_text = str(latest_timestamp)

        if last_prediction_timestamp == latest_timestamp_text:
            return

        missing_features = [
            feature
            for feature in EXPECTED_FEATURES
            if feature not in features or is_missing_feature_value(features[feature])
        ]

        history_minutes = int(history_minutes)
        if history_minutes < PREDICTION_MIN_HISTORY_MINUTES:
            last_prediction_timestamp = latest_timestamp_text
            update_latest_rain_prediction({
                "timestamp": latest_timestamp_text,
                "status": "insufficient_history",
                "history_minutes_available": history_minutes,
                "missing_features": missing_features,
                "rain_probability": None,
                "rain_prediction": None,
            })
            return

        if missing_features:
            last_prediction_timestamp = latest_timestamp_text
            update_latest_rain_prediction({
                "timestamp": latest_timestamp_text,
                "status": "invalid_features",
                "history_minutes_available": history_minutes,
                "missing_features": missing_features,
                "rain_probability": None,
                "rain_prediction": None,
            })
            return

        feature_frame = pd.DataFrame(
            [features],
            columns=EXPECTED_FEATURES,
        )

        rain_probability = float(rain_model.predict_proba(feature_frame)[0, 1])
        rain_prediction = bool(rain_probability >= rain_threshold)
        last_prediction_timestamp = latest_timestamp_text

        update_latest_rain_prediction({
            "timestamp": latest_timestamp_text,
            "status": "already_raining" if rain_now_visual_yes else "prediction_available",
            "model": "combined_parameters",
            "prediction_horizon_minutes": PREDICTION_HORIZON_MINUTES,
            "history_minutes_available": history_minutes,
            "warmup_complete": True,
            "rain_probability": rain_probability,
            "rain_prediction": rain_prediction,
            "threshold": float(rain_threshold),
        })
    except FileNotFoundError as exc:
        print("WARNING: Rain prediction skipped; log file not found: %s" % exc, flush=True)
    except KeyError as exc:
        print("WARNING: Rain prediction skipped; missing required data: %s" % exc, flush=True)
    except pd.errors.EmptyDataError as exc:
        print("WARNING: Rain prediction skipped; CSV is empty or incomplete: %s" % exc, flush=True)
    except pd.errors.ParserError as exc:
        print("WARNING: Rain prediction skipped; CSV parse failed: %s" % exc, flush=True)
    except ValueError as exc:
        print("WARNING: Rain prediction skipped; invalid feature data: %s" % exc, flush=True)
    except Exception as exc:
        print("WARNING: Rain prediction skipped: %s" % exc, flush=True)


def csv_log_path(timestamp):
    filename = "bee_data_%s.csv" % timestamp.strftime("%Y-%m-%d")
    return CSV_LOG_DIRECTORY / filename


def append_csv_row(timestamp, row):
    CSV_LOG_DIRECTORY.mkdir(parents=True, exist_ok=True)
    path = csv_log_path(timestamp)
    write_header = not path.exists() or path.stat().st_size == 0

    if not write_header:
        with path.open("r", newline="", encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file)
            existing_columns = reader.fieldnames
            existing_rows = list(reader)

        if existing_columns != CSV_COLUMNS:
            temporary_path = path.with_suffix(".tmp")
            with temporary_path.open("w", newline="", encoding="utf-8") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
                writer.writeheader()
                for existing_row in existing_rows:
                    writer.writerow({column: existing_row.get(column, "") for column in CSV_COLUMNS})
            temporary_path.replace(path)

    with path.open("a", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        csv_file.flush()

    return path


def parse_optional_float(value):
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def load_recent_metric_history():
    metric_history.clear()
    now = datetime.now(LOCAL_TIMEZONE)
    cutoff = now.timestamp() - METRIC_DELTA_SEC - 180
    loaded = []

    for day_offset in (1, 0):
        day = now - timedelta(days=day_offset)
        path = csv_log_path(day)
        if not path.exists():
            continue

        try:
            with path.open("r", newline="", encoding="utf-8") as csv_file:
                for row in csv.DictReader(csv_file):
                    try:
                        row_ts = datetime.fromisoformat(row["Timestamp"]).timestamp()
                    except (KeyError, TypeError, ValueError):
                        continue

                    if row_ts >= cutoff:
                        loaded.append((
                            row_ts,
                            parse_optional_float(row.get("Pressure")),
                            parse_optional_float(row.get("Lux")),
                        ))
        except OSError as exc:
            print("WARNING: Could not read CSV history: %s" % exc, flush=True)

    for item in sorted(loaded, key=lambda entry: entry[0]):
        metric_history.append(item)


def metric_delta_30_min(current_value, value_index, now_ts):
    if current_value is None:
        return None

    target_ts = now_ts - METRIC_DELTA_SEC
    candidates = [
        item for item in metric_history
        if item[value_index] is not None and abs(item[0] - target_ts) <= 90
    ]
    if not candidates:
        return None

    previous = min(candidates, key=lambda item: abs(item[0] - target_ts))
    return float(current_value) - previous[value_index]


def fetch_open_meteo():
    params = urllib.parse.urlencode({
        "latitude": OPEN_METEO_LATITUDE,
        "longitude": OPEN_METEO_LONGITUDE,
        "current": "rain,showers",
        "hourly": "precipitation_probability",
        "forecast_hours": 4,
        "timeformat": "unixtime",
    })
    url = "https://api.open-meteo.com/v1/forecast?" + params

    with urllib.request.urlopen(url, timeout=10) as response:
        data = json.loads(response.read().decode("utf-8"))

    current = data.get("current", {})
    rain = parse_optional_float(current.get("rain"))
    showers = parse_optional_float(current.get("showers"))
    rain_now = "UNKNOWN"
    if rain is not None or showers is not None:
        rain_now = "YES" if (rain or 0.0) + (showers or 0.0) > 0.0 else "NO"

    hourly = data.get("hourly", {})
    hourly_times = hourly.get("time", [])
    probabilities = hourly.get("precipitation_probability", [])
    rain_probability_2h = None
    rain_probability_15min = None

    if hourly_times and len(hourly_times) == len(probabilities):
        target_15min_ts = time.time() + 15 * 60
        index_15min = min(
            range(len(hourly_times)),
            key=lambda i: abs(float(hourly_times[i]) - target_15min_ts),
        )
        rain_probability_15min = parse_optional_float(probabilities[index_15min])

        target_2h_ts = time.time() + 2 * 60 * 60
        index_2h = min(
            range(len(hourly_times)),
            key=lambda i: abs(float(hourly_times[i]) - target_2h_ts),
        )
        rain_probability_2h = parse_optional_float(probabilities[index_2h])

    return rain_now, rain_probability_2h, rain_probability_15min


def get_weather_snapshot():
    now = time.monotonic()
    updated = weather_cache["updated_monotonic"]

    if updated is None or now - updated >= WEATHER_REFRESH_SEC:
        try:
            rain_now, probability_2h, probability_15min = fetch_open_meteo()
            weather_cache["rain_now"] = rain_now
            weather_cache["rain_probability_2h"] = probability_2h
            weather_cache["rain_probability_15min"] = probability_15min
        except Exception as exc:
            weather_cache["rain_now"] = "UNKNOWN"
            weather_cache["rain_probability_2h"] = None
            weather_cache["rain_probability_15min"] = None
            print("WARNING: Open-Meteo request failed: %s" % exc, flush=True)
        weather_cache["updated_monotonic"] = now

    return {
        "rain_now": weather_cache["rain_now"],
        "rain_probability_2h": weather_cache["rain_probability_2h"],
        "rain_probability_15min": weather_cache["rain_probability_15min"],
    }


def csv_logging_loop():
    load_recent_metric_history()

    initial = build_status_payload()["counts"]
    previous_incoming = initial["incoming"]
    previous_outgoing = initial["outgoing"]
    next_log = time.monotonic() + LOG_INTERVAL_SEC

    print("CSV logging directory: %s" % CSV_LOG_DIRECTORY, flush=True)

    while True:
        wait_sec = next_log - time.monotonic()
        if wait_sec > 0:
            time.sleep(wait_sec)

        timestamp = datetime.now(LOCAL_TIMEZONE)
        now_ts = timestamp.timestamp()
        payload = build_status_payload()
        sample = payload["latest_sample"]
        counts = payload["counts"]

        if not LOG_START_HOUR <= timestamp.hour < LOG_END_HOUR:
            previous_incoming = counts["incoming"]
            previous_outgoing = counts["outgoing"]
            next_log += LOG_INTERVAL_SEC
            if next_log <= time.monotonic():
                next_log = time.monotonic() + LOG_INTERVAL_SEC
            continue

        minute_incoming = max(0, counts["incoming"] - previous_incoming)
        minute_outgoing = max(0, counts["outgoing"] - previous_outgoing)
        activity = minute_incoming + minute_outgoing
        net_flow = minute_outgoing - minute_incoming

        pressure = sample["pressure_hpa"]
        lux = sample["lux"]
        pressure_delta = metric_delta_30_min(pressure, 1, now_ts)
        lux_delta = metric_delta_30_min(lux, 2, now_ts)
        weather = get_weather_snapshot()

        row = {
            "Timestamp": timestamp.isoformat(timespec="seconds"),
            "Temperature": csv_number(sample["temperature_c"]),
            "Humidity": csv_number(sample["humidity_percent"]),
            "Pressure": csv_number(pressure),
            "Pressure delta 30 min": csv_number(pressure_delta),
            "Lux": csv_number(lux),
            "Lux delta 30 min": csv_number(lux_delta),
            "BeeIn over the last 1 minute": minute_incoming,
            "BeeOut over the last 1 minute": minute_outgoing,
            "Bee activity (in + out)": activity,
            "Net bee flow (out-in)": net_flow,
            "RainNow_API": weather["rain_now"],
            "RainNow_Visual": payload["manual_rain_check"]["value"],
            "RainProbability_2h_API": csv_number(weather["rain_probability_2h"], 0),
        }

        try:
            log_path = append_csv_row(timestamp, row)
            run_rain_prediction_after_log_write(log_path, timestamp, row)
            previous_incoming = counts["incoming"]
            previous_outgoing = counts["outgoing"]
            metric_history.append((now_ts, pressure, lux))
        except OSError as exc:
            print("ERROR: Could not write CSV row: %s" % exc, flush=True)

        next_log += LOG_INTERVAL_SEC
        if next_log <= time.monotonic():
            next_log = time.monotonic() + LOG_INTERVAL_SEC
    
class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def do_GET(self):
        if self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(HTML)))
            self.end_headers()
            self.wfile.write(HTML)
            return

        if self.path == "/status.json":
            payload = build_status_payload()

            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/video.mjpg":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()

            while True:
                try:
                    with state_lock:
                        frame = latest_frame_jpeg

                    if frame is not None:
                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(b"Cache-Control: no-cache\r\n\r\n")
                        self.wfile.write(frame)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()

                    time.sleep(0.05)
                except (BrokenPipeError, ConnectionResetError):
                    break

            return

        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        if self.path != "/rain-visual":
            self.send_response(404)
            self.end_headers()
            return

        try:
            content_length = min(int(self.headers.get("Content-Length", "0")), 1024)
            request_data = json.loads(self.rfile.read(content_length).decode("utf-8"))
            value = str(request_data.get("value", "")).upper()
        except (TypeError, ValueError, json.JSONDecodeError):
            value = ""

        if value not in {"YES", "NO", "UNKNOWN"}:
            self.send_response(400)
            self.end_headers()
            return

        with state_lock:
            manual_rain_check["value"] = value
            manual_rain_check["ts"] = time.time()

        body = json.dumps({"value": value}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

def start_web_server():
    server = ThreadingHTTPServer(("0.0.0.0", WEB_PORT), Handler)
    ip = get_local_ip()
    print("Web UI available at http://%s:%d" % (ip, WEB_PORT), flush=True)
    server.serve_forever()


print("Registering bridge callbacks.", flush=True)
Bridge.provide("record_environment_sample", record_environment_sample)
Bridge.provide("record_environment_status", record_environment_status)

load_rain_prediction_model()

threading.Thread(target=camera_loop, daemon=True).start()
threading.Thread(target=start_web_server, daemon=True).start()
threading.Thread(target=csv_logging_loop, daemon=True).start()

print("Starting app.", flush=True)
App.run()

