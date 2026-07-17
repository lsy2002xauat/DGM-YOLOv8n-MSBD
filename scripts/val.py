from ultralytics import YOLO

def main():
    model = YOLO("runs/detect/train/weights/best.pt")

    model.val(
        data="data/data.yaml",
        imgsz=640,
        batch=1,
        split="test"
    )

if __name__ == "__main__":
    main()