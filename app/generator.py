from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM

import torch

from config import *
from utils import logger

logger.info("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

logger.info("Loading model...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME
)

model.to(DEVICE)

logger.info(f"Running on {DEVICE}")

while True:

    prompt = input(
        "\nPrompt (quit to exit): "
    )

    if prompt.lower() == "quit":
        break

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(DEVICE)

    outputs = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
        top_k=TOP_K,
        top_p=TOP_P,
        repetition_penalty=REPETITION_PENALTY,
        do_sample=True
    )

    text = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    print("\nGenerated:\n")
    print(text)
