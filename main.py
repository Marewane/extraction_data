import os
import time
from src.vision_engine import extract_invoice_data
from src.processor import prepare_for_brain
from src.extractor import run_inference

def process_single_image(image_path):
    """Handles the pipeline for one image."""
    try:
        ocr_results = extract_invoice_data(image_path)
        if not ocr_results:
            return "OCR Failed"
            
        encoding = prepare_for_brain(ocr_results)
        result = run_inference(encoding)
        return result
    except Exception as e:
        return f"Error"

def main():
    raw_folder = os.path.join("data", "raw")
    
    if not os.path.exists(raw_folder):
        print(f"Error: Folder {raw_folder} not found.")
        return

    # Get all JPG files in the folder
    images = [f for f in os.listdir(raw_folder) if f.endswith('.jpg')]
    
    if not images:
        print("No images found in data/raw/")
        return

    print(f"\n🚀 Starting Mass Extraction for {len(images)} receipts...\n")
    print("-" * 50)
    print(f"{'FILENAME':<20} | {'PREDICTED TOTAL':<20}")
    print("-" * 50)

    start_time = time.time()

    # Process up to 10 images as a quick test (remove [:10] to do all 600+)
    for image_name in images[:10]:
        image_path = os.path.join(raw_folder, image_name)
        result = process_single_image(image_path)
        print(f"{image_name:<20} | {result:<20} RM")

    end_time = time.time()
    
    print("-" * 50)
    print(f" Processing complete in {end_time - start_time:.2f} seconds.")
    print(f" Average speed: {(end_time - start_time) / min(len(images), 10):.2f} seconds per image.")

if __name__ == "__main__":
    main()