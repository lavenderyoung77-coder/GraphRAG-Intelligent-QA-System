# Models/local_llm.py
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

class LocalLLM:
    def __init__(self, model_name="Qwen/Qwen2.5-7B-Instruct", device_map="auto"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map=device_map,
            trust_remote_code=True
        )
        self.model.eval()

    def generate(self, prompt: str, max_new_tokens=1024, temperature=0.0) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True if temperature > 0 else False,
                temperature=temperature if temperature > 0 else 1.0,
                pad_token_id=self.tokenizer.eos_token_id
            )
        # 只返回新生成的 token（去掉输入部分）
        generated_ids = outputs[0][inputs.input_ids.shape[1]:]
        response = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        return response

    def stream_invoke(self, prompt: str, **kwargs):
        """为了兼容原项目中的 stream_invoke，直接一次性返回，后续可优化为真流式"""
        return self.generate(prompt, **kwargs)