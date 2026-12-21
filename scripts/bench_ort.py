import statistics
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort
from ultralytics.data.augment import LetterBox

model, image = sys.argv[1], sys.argv[2]
device = sys.argv[3] if len(sys.argv) > 3 else "cpu"
if device == "cuda":
    ort.preload_dlls()
providers = ["CUDAExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
session = ort.InferenceSession(model, providers=providers)
print("providers:", session.get_providers())

img = LetterBox((640, 640), auto=False)(image=cv2.imread(image))
x = np.ascontiguousarray(img[..., ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
name = session.get_inputs()[0].name

for _ in range(10):
    session.run(None, {name: x})
times = []
for _ in range(100):
    start = time.perf_counter()
    session.run(None, {name: x})
    times.append((time.perf_counter() - start) * 1000)
print(f"inference median {statistics.median(times):.1f} ms (min {min(times):.1f}, 100 runs)")
