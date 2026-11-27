from ultralytics import YOLO

models = [
    "yolov8n.pt",
    "yolov8n-pose.pt"
]

for path in models:
    model = YOLO(path)

    print("\nModel:", path)
    print("Task:", model.task)
    print("Classes:", model.names)

    model.info()