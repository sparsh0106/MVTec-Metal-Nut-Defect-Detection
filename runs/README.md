# Ultralytics Training & Evaluation Runs (`runs/`)

Saved Ultralytics YOLO26n training logs, curves, confusion matrices, validation visual batches, and evaluation artifacts referenced by [`../README.md`](../README.md) and [`../RESULTS.md`](../RESULTS.md).

## Key Run Directories

| Path | Description |
| :--- | :--- |
| `detect/outputs/task2_training/yolo26n_baseline/` | Initial YOLO26n training run configuration and logs. |
| `detect/outputs/task2_training/yolo26n_baseline-2/` | Primary 100-epoch YOLO26n training run (`imgsz=704`), PR/F1 curves, `results.csv`, confusion matrices, and exported weights (`best.pt`, `last.pt`). |
| `detect/outputs/task3_evaluation/corrected_test/` | Held-out test evaluation metrics, PR/F1 curves, and prediction visualizations on the 36-image corrected test split. |
| `detect/outputs/task5_int8/fp32_evaluation/` & `fp32_evaluation-3/` | FP32 ONNX (`256×256`) validation curves and confusion matrices. |
| `detect/outputs/task5_int8/int8_evaluation/` & `int8_evaluation-3/` | Static INT8 ONNX (`256×256`) validation curves and confusion matrices. |
| `detect/val/` & `detect/val-2/` | Additional validation curve and confusion matrix snapshots. |
