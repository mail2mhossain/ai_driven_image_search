from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import time

start_time = time.time()
# 1. Model identifier on Hugging Face
MODEL_NAME = "google/gemma-3-4b-it"

# 2. Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True
)

# 3. Load full-precision model on CPU with lower peak memory
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
    device_map={"": "cpu"},
    low_cpu_mem_usage=True
)

# 4. Build a text-generation pipeline
generator = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    trust_remote_code=True
)
end_time = time.time()
print(f"Model loading time: {end_time - start_time:.2f} seconds")

def generate_search_query(description):
    
    prompt = (
        "Given the following description, output **only** a single search query in plain text—"
        "just keywords separated by spaces, no quotes or punctuation at the start or end:\n\n"
        f"{description}\n\n"
        "Search query:"
    )

    outputs = generator(
        prompt,
        max_new_tokens=16,
        do_sample=True,
        temperature=0.7,
        top_k=50,
        top_p=0.95
    )
    
    full_text = outputs[0]["generated_text"]
    raw_query = full_text.split("Search query:")[-1].strip()
    query = raw_query.strip().strip('"').strip("'")

    return query



if __name__ == "__main__":
    start_time = time.time()
    description = """
    The image shows a close-up view of an Apple Watch face, which is the central focus.
    The watch face is black and displays a grid of colorful app icons arranged in a circular pattern.
    The icons include a weather app, a calendar app, an email app, a phone app, a stopwatch,
    a compass, a fitness app, a music app, a chat app, a camera app, and a gear icon.
    The watch face also features a second hand and is set against a blurred background,
    suggesting it’s being worn on a wrist.
    """
    query = generate_search_query(description)
    print(f"Generated query: {query}")
    end_time = time.time()
    print(f"Query generation time: {end_time - start_time:.2f} seconds")