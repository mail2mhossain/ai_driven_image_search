import gc
import numpy as np
import torch.nn.functional as F
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModel
from sentence_transformers import SentenceTransformer


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "facebook/dinov2-giant"   
model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)
processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

text_embedding_model = SentenceTransformer(
    'BAAI/bge-large-en-v1.5',
    device='cuda' if torch.cuda.is_available() else 'cpu'
)

def get_image_embedding(image_bytes: bytes):
    inputs = processor(
        images=image_bytes, 
        return_tensors="pt",
        do_resize=True,
        size={"height": 518, "width": 518},  # DINOv2 optimal resolution
        do_center_crop=True,
        crop_size={"height": 518, "width": 518},
        do_normalize=True
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model(**inputs)

    if hasattr(outputs, 'last_hidden_state') and outputs.last_hidden_state.size(0) > 0:
        # Use CLS token (first token)
        cls_token = outputs.last_hidden_state[:, 0]
        embedding = F.normalize(cls_token, p=2, dim=-1)
    else:
        # Alternative: try to use the pooler output if available
        if hasattr(outputs, 'pooler_output') and outputs.pooler_output.size(0) > 0:
            print("Using pooler_output instead of last_hidden_state")
            embedding = F.normalize(outputs.pooler_output, p=2, dim=-1)
        else:
            raise ValueError("Model returned no usable embeddings")
    
    embedding = embedding.cpu().numpy().tolist()
    cleanup_memory()
    return embedding


def get_text_embedding(text: str) :
    embedding = text_embedding_model.encode(
        text,
        convert_to_tensor=False,
        normalize_embeddings=True
    )

    if isinstance(embedding, np.ndarray):
        embedding = embedding.tolist()
    elif hasattr(embedding, 'numpy'):  # Handle PyTorch tensors if any
        embedding = embedding.numpy().tolist()
    
    cleanup_memory()
    return embedding

def cleanup_memory():
    """Force memory cleanup"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# if __name__ == "__main__":
#     image = Image.open("event_76.png")
