import os
from src.vision_engine import extract_invoice_data
from src.processor import prepare_for_brain
from src.extractor import run_inference

def main():
    # You can change this to any image in your data/raw/ folder
    image_name = "X51009453804.jpg" 
    image_path = os.path.join("data", "raw", image_name)

    if not os.path.exists(image_path):
        print(f"Error: Image {image_path} not found.")
        return

    print(f"--- Starting Extraction for {image_name} ---")
    
    try:
        # 1. OCR Stage
        ocr_results = extract_invoice_data(image_path)
        
        # 2. Preprocessing Stage
        encoding = prepare_for_brain(ocr_results)
        
        # 3. AI Inference Stage
        result = run_inference(encoding)
        
        print("\n" + "="*30)
        print(f"FINAL TOTAL: {result} RM")
        print("="*30)

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()