import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("deepseek-ai/deepseek-r1-distill-qwen-1.5b")
tok = AutoTokenizer.from_pretrained("deepseek-ai/deepseek-r1-distill-qwen-1.5b")

def entropy_of_next_token(prefix):
    ids = tok(prefix, return_tensors="pt")
    logits = model(**ids).logits[:, -1, :]
    topk = torch.topk(logits, 16, dim=-1)
    probs = torch.softmax(topk.values, dim=-1)
    entropy = -(probs * torch.log(probs)).sum()
    return entropy.item()
