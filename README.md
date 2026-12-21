# yolo-candle

YOLOv8n object detection in pure Rust with [Candle](https://github.com/huggingface/candle), optimized for GPU with custom CUDA kernels.

Reference: [ultralytics/inference](https://github.com/ultralytics/inference), which runs YOLO through ONNX Runtime (C/C++). This project uses Candle instead, so the whole model runs in Rust.

## Task

1. Implement YOLO inference in Rust with Candle
2. Optimize it for GPU with custom CUDA kernels

## Run

```bash
pip install ultralytics safetensors
python scripts/convert_weights.py yolov8n.pt          # download + convert weights

cargo run --release -- assets/bus.jpg --cpu            # CPU
cargo run --release --features cuda -- assets/bus.jpg  # GPU (needs CUDA)
```

Detections are printed and drawn to `output.jpg`. On the same 640x640 input the boxes match Ultralytics.

## What was done

- YOLOv8n forward pass, preprocessing and NMS written with Candle
- BatchNorm folded into conv weights at load time
- Custom CUDA kernels:
  - preprocessing (resize + pad + normalize) in one kernel
  - Conv2d + bias + SiLU in one kernel
  - score filtering on GPU, so only kept boxes are copied back to the CPU

## Results

`assets/bus.jpg`, RTX 5070 Laptop GPU, total time per image (preprocess + inference + postprocess):

| Backend                         | Time    |
| ------------------------------- | ------- |
| ONNX Runtime CUDA (reference)   | 8.5 ms  |
| Candle CUDA                     | 25.4 ms |
| Candle CUDA + custom kernels    | 6.3 ms  |

## Next

- Use Tensor Cores (FP16/TF32) in the conv kernel
