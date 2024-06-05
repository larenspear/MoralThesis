from transformers import AutoTokenizer

# Model repository on Hugging Face
model_repo = "allenai/digital-socrates-7b"

# Download the tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_repo)

# Save the tokenizer to your local directory
tokenizer.save_pretrained("/data1/laren/quantized_models/allenai/socratestok")

