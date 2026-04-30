import cv2
import easyocr

# Initialize reader once globally to save memory
reader = easyocr.Reader(['en'], gpu=False) # Change to gpu=True if you have an NVIDIA GPU

def extract_invoice_data(image_path):
    """
    Applies CLAHE enhancement and extracts text using EasyOCR.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image at {image_path}")

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # CLAHE contrast enhancement (The best method from your Colab test)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)

    # Otsu Thresholding for binary image
    _, thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Detect text
    results = reader.readtext(thresh)

    # Format results for the next stage
    high_conf_results = [
        {"text": text, "bbox": bbox}
        for (bbox, text, prob) in results if prob > 0.5
    ]

    return high_conf_results