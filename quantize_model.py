from transformers import AutoModelForCausalLM, AutoTokenizer, GPTQConfig 
import sys
#https://huggingface.co/docs/transformers/en/main_classes/quantization

class ModelQuantizer:

    def __init__(self, model_name, q_method, q_bits):
        self.model_name = model_name
        self.q_method = q_method
        self.q_bits = q_bits
        self.model = None
        self.tokenizer = None

    def load(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        print("Model Loaded!")

    def quantize(self):

        if self.q_method == "GPTQ":
            gptq_config = GPTQConfig(
                bits=self.q_bits, #2, 3, 4, or 8
                group_size=128, #default 128
                desc_act=False, #default False
                dataset="wikitext2",
                use_cuda_fp16=False, #default False
                tokenizer=self.tokenizer,
                damp_percent=0.1, #default 0.1
            )

        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, quantization_config=gptq_config, attn_implementation="flash_attention_2", device_map='auto', trust_remote_code=True)
        self.model.config.quantization_config.dataset = None
        self.model.save_pretrained(f"{model_name}-{q_method}-{q_bits}")


if __name__ == "__main__":

    model_name = sys.argv[1]
    q_method = sys.argv[2]
    q_bits = int(sys.argv[3])

    quantizer = ModelQuantizer(model_name, q_method, q_bits)
    quantizer.load()
    quantizer.quantize()
