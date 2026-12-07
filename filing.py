import torch
from transformers import PreTrainedTokenizerFast, BartForConditionalGeneration

model_path = "./kobart-dialect-final"
tokenizer = PreTrainedTokenizerFast.from_pretrained(model_path, local_files_only=True)
model = BartForConditionalGeneration.from_pretrained(model_path, local_files_only=True)
model.eval()

def fill_blank(masked_sentence, num_beams=4):
    inputs = tokenizer(
        masked_sentence, return_tensors="pt", return_token_type_ids=False
    )
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=64,
            num_beams=num_beams,
            early_stopping=True,
        )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)

# 사용 예시
print(fill_blank("어데 <mask> 가노?"))
