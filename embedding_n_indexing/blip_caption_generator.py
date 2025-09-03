from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import torch


# load model and processor
model_id = "Salesforce/blip-image-captioning-large" # Salesforce/blip-image-captioning-base
processor = BlipProcessor.from_pretrained(model_id)
model = BlipForConditionalGeneration.from_pretrained(model_id)
model.eval()

# load your image
image = Image.open("event_76.png").convert("RGB")
# generate caption (no text prompt)
inputs = processor(images=image, return_tensors="pt")
output = model.generate(**inputs)
caption = processor.decode(output[0], skip_special_tokens=True)
print("\nUnconditional Caption:", caption)

prompt = "Describe the image in detail."
inputs = processor(images=image, text=prompt, return_tensors="pt")
output = model.generate(**inputs)
caption = processor.decode(output[0], skip_special_tokens=True)
print("\nConditional Caption:", caption)