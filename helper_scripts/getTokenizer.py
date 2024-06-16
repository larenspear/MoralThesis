from transformers import AutoTokenizer

model_repo = "allenai/digital-socrates-7b"

tokenizer = AutoTokenizer.from_pretrained(model_repo)

tokenizer.save_pretrained("/data1/laren/quantized_models/allenai/socratestok")

