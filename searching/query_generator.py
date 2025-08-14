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


# 0) Keep your MULTI_QUERY_SYS_MSG as-is
MULTI_QUERY_SYS_MSG = """
You are a helpful assistant that generates multiple search queries based on a single input query.
Your task is to generate different versions of the given user question to retrieve relevant documents from a vector database. 
By generating multiple perspectives on the user question, your goal is to help
the user overcome some of the limitations of the distance-based similarity search.
Suggest up to three additional related questions to help them find the information they need, for the provided question.
Suggest only short questions without compound sentences. Suggest a variety of questions that cover different aspects of the topic.
Make sure they are complete questions, and that they are related to the original question.
Output one question per line. Do not number the questions.
""".strip()

def _postprocess_lines(text, max_questions=3):
    import re
    lines = text.splitlines()
    cleaned, seen = [], set()

    for line in lines:
        line = line.strip().strip('"').strip("'")
        line = re.sub(r'^[\-\*\u2022]+\s*', '', line)         # bullets
        line = re.sub(r'^\d+[\.\)]\s*', '', line)             # numbering

        # Drop obvious instruction echoes
        if re.search(r'\brewrite up to\b|\boutput one question per line\b', line, re.I):
            continue

        if not line:
            continue

        # Keep only the first sentence, normalize punctuation
        line = re.split(r'[.!](?!\d)', line)[0].strip()
        if not line.endswith('?'):
            line += '?'

        if len(line) > 120:
            continue

        key = line.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(line)

        if len(cleaned) >= max_questions:
            break

    return cleaned

def generate_multi_query(user_question: str, max_questions: int = 3):
    """
    Generate up to `max_questions` short, diverse rephrasings of `user_question`.
    Returns a list of strings.
    """
    # 1) Build a proper chat-formatted prompt for Gemma
    messages = [
        {"role": "system", "content": MULTI_QUERY_SYS_MSG},
        {"role": "user",   "content": user_question}
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True  # adds the assistant turn for generation
    )

    # 2) Generate only the completion (not the full prompt)
    outputs = generator(
        prompt,
        max_new_tokens=80,
        do_sample=False,            # deterministic; switch to True + temp ~0.3 for more variety
        temperature=0.3,
        top_k=50,
        top_p=0.95,
        return_full_text=False,     # <— only the assistant’s reply
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id
    )

    completion = outputs[0]["generated_text"]
    return _postprocess_lines(completion, max_questions=max_questions)





if __name__ == "__main__":
    start_time = time.time()
    # description = """
    # The image shows a close-up view of an Apple Watch face, which is the central focus.
    # The watch face is black and displays a grid of colorful app icons arranged in a circular pattern.
    # The icons include a weather app, a calendar app, an email app, a phone app, a stopwatch,
    # a compass, a fitness app, a music app, a chat app, a camera app, and a gear icon.
    # The watch face also features a second hand and is set against a blurred background,
    # suggesting it’s being worn on a wrist.
    # """
    # query = generate_search_query(description)
    # print(f"Generated query: {query}")
    question = "Is there any Double Helix image?"
    print(generate_multi_query(question))

    end_time = time.time()
    print(f"Query generation time: {end_time - start_time:.2f} seconds")