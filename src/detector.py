from ultralytics import YOLO
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

def main():
    # Load a model
    model = YOLO("yolo26n.pt")  # load an official model YOLO26n

    # Perform inference on an image
    results = model(
        source=BASE_DIR / "bus.jpg",
        device="cpu",
        imgsz=416,
        conf=0.25,
        save=True,
    )

    for result in results:
        boxes = result.boxes

        #print(f"\nDetected boxes: {len(boxes)}")

        for box in boxes:
            #class_id = int(box.cls.item())
            #class_name = model.names[class_id]
            #confidence = box.conf.item()
            #coordinates = box.xyxy.tolist()[0]  # [x1, y1, x2, y2]

            #print(
            #    f"Class: {class_name:12}", 
            #    f"Confidence: {confidence:.3f}", 
            #    f"BBox: {coordinates}"
            #)

            x1, y1, x2, y2 = box.xyxy.tolist()[0]

            width = x2 - x1
            height = y2 - y1
            area = width * height

            class_id = int(box.cls.item())
            class_name = model.names[class_id]

            print(
                f"Class: {class_name:12}", 
                f"Width: {width:.2f} px", 
                f"Height: {height:.2f} px", 
                f"Area: {area:.2f} px2"
            )

if __name__ == "__main__":
    main()