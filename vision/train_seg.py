# Training script for the segmentation model.
# The dataset itself is NOT in this repo (~180 MB); export it from Roboflow
# (see vision/data.yaml for workspace/project/version) and put it alongside.

from ultralytics import YOLO

model = YOLO("yolo11n-seg.pt")

model.train(
    data="Glass Sealant Inspection.v3-version3.yolov8/data.yaml",
    epochs=100,
    patience=20,
    imgsz=640,
    batch=8,
    cache="ram",
    name="sealant_v3_seg"
)
