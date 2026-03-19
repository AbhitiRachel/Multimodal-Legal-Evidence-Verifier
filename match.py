import os
import csv
from pathlib import Path
from ultralytics import YOLO

# 1. Setup Paths (Using Pathlib for better reliability)
# This finds the folder where THIS script is saved
BASE_DIR = Path(__file__).resolve().parent
image_folder = BASE_DIR / "images_dataset"
output_csv = BASE_DIR / "vision_extracted.csv"

# 2. Load Model
model = YOLO('yolov8n.pt') 

# 3. Process Images
def run_extraction():
    if not image_folder.exists():
        print(f"Error: The folder '{image_folder}' was not found!")
        return

    print(f"Scanning folder: {image_folder}")
    
    with open(output_csv, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image_name', 'object_label', 'confidence', 'xmin', 'ymin', 'xmax', 'ymax'])

        # Run prediction - YOLO automatically ignores .csv files in the folder
        results = model.predict(source=str(image_folder), save=False, conf=0.25, stream=True)

        count = 0
        for result in results:
            img_name = Path(result.path).name
            
            if not result.boxes:
                print(f"No objects found in {img_name}")
                continue

            for box in result.boxes:
                label = model.names[int(box.cls[0])]
                conf = float(box.conf[0])
                coords = box.xyxy[0].tolist()
                
                writer.writerow([img_name, label, f"{conf:.2f}", 
                                 int(coords[0]), int(coords[1]), 
                                 int(coords[2]), int(coords[3])])
                count += 1
            
            print(f"Processed {img_name} - Found {len(result.boxes)} objects.")

    print(f"\nSuccess! Found {count} total objects. Results saved to {output_csv}")

if __name__ == "__main__":
    run_extraction()
