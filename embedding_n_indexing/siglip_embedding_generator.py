from transformers import AutoProcessor, AutoModel
import torch
from PIL import Image
import gc

# Memory optimization: Force CPU usage and reduced precision
device = "cpu"  # Force CPU to avoid GPU memory issues
torch_dtype = torch.float16  # Use half precision to reduce memory

# Load model + processor with optimizations
model_id = "google/siglip2-so400m-patch14-384"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModel.from_pretrained(
    model_id, 
    torch_dtype=torch_dtype,
    device_map=device
)

def encode_image(image_path):
    """Encode single image with memory cleanup"""
    try:
        img = Image.open(image_path).convert("RGB")
        inputs = processor(images=img, return_tensors="pt")
        
        with torch.no_grad():
            img_emb = model.get_image_features(**inputs)
            # Normalize embeddings
            img_emb = img_emb / img_emb.norm(p=2, dim=-1, keepdim=True)
        
        # Clean up
        del inputs, img
        cleanup_memory()
        
        return img_emb
    except Exception as e:
        print(f"Error encoding image {image_path}: {e}")
        cleanup_memory()
        return None

def encode_text(text):
    """Encode text with memory cleanup"""
    try:
        text_inputs = processor(text=text, return_tensors="pt", padding=True)
        
        with torch.no_grad():
            text_emb = model.get_text_features(**text_inputs)
            # Normalize embeddings
            text_emb = text_emb / text_emb.norm(p=2, dim=-1, keepdim=True)
        
        # Clean up
        del text_inputs
        cleanup_memory()
        
        return text_emb
    except Exception as e:
        print(f"Error encoding text '{text}': {e}")
        cleanup_memory()
        return None

def cleanup_memory():
    """Force memory cleanup"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# Example usage with cleanup
if __name__ == "__main__":
    # Example: encode an image
    img_emb = encode_image("event_76.png")
    
    # Example: encode text
    text = "a human"
    text_emb = encode_text(text)
    
    if img_emb is not None and text_emb is not None:
        # Compute similarity
        similarity = torch.matmul(text_emb, img_emb.T)
        print("Similarity:", similarity.item())
    
    # Final cleanup
    del img_emb, text_emb
    cleanup_memory()
    
