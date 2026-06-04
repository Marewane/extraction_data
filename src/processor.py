from transformers import LayoutLMTokenizer
import torch

# Load the tokenizer from the original model source
tokenizer = LayoutLMTokenizer.from_pretrained("microsoft/layoutlm-base-uncased")

def prepare_for_brain(ocr_results):
    """
    Normalizes bounding boxes and tokenizes text for LayoutLM.
    """

    # [{"text": "TOTAL", "bbox": [[120, 400], [180, 400], [180, 420], [120, 420]]}, ...]
    words = [item['text'] for item in ocr_results]
    boxes = []

    for item in ocr_results:
        # EasyOCR format: [[x1,y1], [x2,y1], [x2,y2], [x1,y2]]
        # We need to flatten and normalize to 0-1000 range
        xs = [p[0] for p in item['bbox']]
        ys = [p[1] for p in item['bbox']]
        
        # Clipping to 0-1000 range (Critical for LayoutLM)
        norm_box = [
            int(max(0, min(1000, min(xs)))),
            int(max(0, min(1000, min(ys)))),
            int(max(0, min(1000, max(xs)))),
            int(max(0, min(1000, max(ys))))
        ]
        boxes.append(norm_box)

    # Create the encoding
    encoding = tokenizer(
        words,
        boxes=boxes,
        word_labels=None,
        is_split_into_words=True,
        truncation=True,
        padding="max_length",
        max_length=512,
        return_tensors="pt"
    )

    return encoding