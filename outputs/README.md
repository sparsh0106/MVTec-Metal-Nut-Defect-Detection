# Pipeline Outputs (`outputs/`)

Structured deliverables produced across all 5 stages of [`../tasks.ipynb`](../tasks.ipynb) on the MVTec AD `metal_nut` dataset.

## Directory Index

| Subdirectory | Pipeline Stage | Contents |
| :--- | :--- | :--- |
| `task1_labels/` | **Task 1 — Mask-to-BBox Conversion** | 93 normalized YOLO `.txt` annotation files across `bent`, `color`, `flip`, and `scratch` defect masks (132 total bounding boxes). |
| `task2_dataset/` | **Task 2 — Dataset Preparation** | YOLO `data.yaml` plus `images/{train,val,test}` and `labels/{train,val,test}` splits. |
| `task3_evaluation/failure_cases/` | **Task 3 — Failure Analysis** | Annotated visual inspection images of missed detections and false positives on the held-out test set. |
| `task4_onnx/` | **Task 4 — FP32 ONNX Export** | `best_fp32.onnx` (9.27 MB, `256×256`) and `cpu_benchmark.csv` latency measurements on Intel Core i7-12650H. |
| `task5_int8/` | **Task 5 — Static INT8 Quantization** | `best_int8.onnx` (2.66 MB, `256×256`), `fp32_vs_int8_accuracy.csv`, and `fp32_vs_int8_benchmark.csv`. |

See [`../RESULTS.md`](../RESULTS.md) for the full quantitative tables and analysis.
