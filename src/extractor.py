import torch
import re
from transformers import LayoutLMForTokenClassification
from src.processor import tokenizer

# --- EFFICIENCY UPGRADE: Global Memory Loading ---
# We load the heavy AI model ONCE when the app starts, not every time we read a receipt.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "model/total_extractor"

print("Loading AI Brain into memory...")
try:
    MODEL = LayoutLMForTokenClassification.from_pretrained(MODEL_PATH).to(DEVICE)
    MODEL.eval()
except Exception as e:
    print(f"Warning: Could not load model. Did you download the weights? Error: {e}")
    MODEL = None

def run_inference(encoding):
    """
    Runs the pre-loaded AI model and applies smart heuristics to find the Total.
    """
    if MODEL is None:
        return "Error: Model not loaded"

    # Move data to the correct hardware (CPU/GPU)
    encoding = {k: v.to(DEVICE) for k, v in encoding.items()}

    # Run the AI without tracking gradients (saves massive amounts of memory)
    with torch.no_grad():
        outputs = MODEL(**encoding)
        predictions = outputs.logits.argmax(-1).squeeze().tolist()
        input_ids = encoding["input_ids"].squeeze().tolist()

    # Reconstruct text from tokens
    tokens = tokenizer.convert_ids_to_tokens(input_ids)

    # 1. Isolate the "Financial Block" (Tokens labeled as '1' or Total)
    full_raw_text = "".join([
        t.replace('##', '') for t, p in zip(tokens, predictions) 
        if p == 1 and t not in ['[CLS]', '[SEP]', '[PAD]', '[UNK]']
    ])

    # 2. Extract valid numbers
    flexible_price_pattern = re.findall(r'\d+[.,]\d{2}', full_raw_text)

    if flexible_price_pattern:
        numeric_prices = [float(p.replace(',', '.')) for p in flexible_price_pattern]
        
        # 3. Smart Post-Processing: Pick the FIRST number in the total block
        # This safely ignores "Cash Given" and "Change" which appear below the total.
        final_total = numeric_prices[0] 
        return f"{final_total:.2f}"
    
    return "No valid price format detected"