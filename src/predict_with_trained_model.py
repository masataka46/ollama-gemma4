import torch
from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
from peft import PeftModel

base_model_id = "google/gemma-4-E2B-it"
adapter_dir = "../outputs/gemma4-e2b-lora"

if torch.cuda.get_device_capability(0)[0] >= 8:
    torch_dtype = torch.bfloat16
else:
    torch_dtype = torch.float16

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch_dtype,
)

processor = AutoProcessor.from_pretrained(base_model_id)

base_model = AutoModelForImageTextToText.from_pretrained(
    base_model_id,
    device_map="auto",
    dtype=torch_dtype,
    quantization_config=bnb_config,
)

model = PeftModel.from_pretrained(base_model, adapter_dir)
model.eval()

messages = [
    {"role": "user", "content": "日本語で、あなたの役割を一文で説明してください。"}
]

prompt = processor.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)

inputs = processor(text=prompt, return_tensors="pt").to(model.device)
input_len = inputs["input_ids"].shape[-1]

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=128,
        do_sample=False,
    )

text = processor.decode(outputs[0][input_len:], skip_special_tokens=True)
print(text)