import statistics
import sys

from ultralytics import YOLO

image = sys.argv[1] if len(sys.argv) > 1 else "assets/bus.jpg"
model = YOLO("yolov8n.pt")

for device in ["0", "cpu"]:
    runs = [model(image, rect=False, device=device, verbose=False)[0].speed for _ in range(20)][5:]
    median = {k: round(statistics.median(r[k] for r in runs), 1) for k in runs[0]}
    print("GPU" if device == "0" else "CPU", median)

result = model(image, rect=False, verbose=False)[0]
for c, s, b in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist()):
    print(f"{result.names[int(c)]:<14} {s:.2f}  {[round(v) for v in b]}")
