import sys
from pathlib import Path

from safetensors.torch import save_file
from ultralytics import YOLO

name = sys.argv[1] if len(sys.argv) > 1 else "yolov8n.pt"
out = Path("weights") / Path(name).with_suffix(".safetensors").name
out.parent.mkdir(exist_ok=True)

model = YOLO(name).model.float().eval()
tensors = {k: v.contiguous() for k, v in model.state_dict().items() if v.is_floating_point()}

save_file(tensors, out)
out.with_suffix(".txt").write_text("\n".join(f"{k} {tuple(v.shape)}" for k, v in tensors.items()) + "\n")
print(f"saved {len(tensors)} tensors to {out}")
