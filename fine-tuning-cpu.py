import random
import torch
from torch.utils.data import Dataset
from transformers import (
    PreTrainedTokenizerFast,
    BartForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
)

# 1. CPU 스레드 최적화 
torch.set_num_threads(16) # 24까지 가능

MODEL_PATH = "./"  # 반입한 모델 폴더 경로
tokenizer = PreTrainedTokenizerFast.from_pretrained(MODEL_PATH, local_files_only=True)
model = BartForConditionalGeneration.from_pretrained(MODEL_PATH, local_files_only=True)


# 2. Text Infilling 데이터셋 (매 Epoch마다 다른 위치를 랜덤 마스킹)
class DialectInfillingDataset(Dataset):
    def __init__(self, file_path, tokenizer, max_len=128):
        with open(file_path, "r", encoding="utf-8") as f:
            self.lines = [line.strip() for line in f if line.strip()]
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.mask_token = tokenizer.mask_token  # "<mask>"

    def __len__(self):
        return len(self.lines)

    def mask_sentence(self, text):
        words = text.split()
        if len(words) <= 1:
            return text
        # 1~3어절 연속 구간을 하나의 <mask>로 치환 (빈칸 채우기 학습)
        span_len = random.randint(1, min(3, max(1, len(words) // 2)))
        start = random.randint(0, len(words) - span_len)
        masked_words = words[:start] + [self.mask_token] + words[start + span_len :]
        return " ".join(masked_words)

    def __getitem__(self, idx):
        target_text = self.lines[idx]
        source_text = self.mask_sentence(target_text)

        model_inputs = self.tokenizer(
            source_text,
            max_length=self.max_len,
            truncation=True,
            return_token_type_ids=False,
        )
        labels = self.tokenizer(
            text_target=target_text,
            max_length=self.max_len,
            truncation=True,
            return_token_type_ids=False,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs


train_dataset = DialectInfillingDataset("train.txt", tokenizer)
val_dataset = DialectInfillingDataset("val.txt", tokenizer)

# 3. 학습 설정
training_args = Seq2SeqTrainingArguments(
    output_dir="./kobart-dialect-ckpt",
    use_cpu=True,                     # CPU 전용 학습 명시
    num_train_epochs=8,               # 1만 문장 기준 보통 5~10 Epoch 적당
    per_device_train_batch_size=8,    # 메모리 여유에 따라 8~16 조절
    gradient_accumulation_steps=4,    # 실질 배치 사이즈 = 8 * 4 = 32
    per_device_eval_batch_size=16,
    learning_rate=3e-5,               # Full Fine-tuning 표준 LR (2e-5 ~ 5e-5)
    warmup_ratio=0.1,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    logging_steps=50,
    dataloader_num_workers=0,         # Windows 환경에서는 0 권장
)

data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=data_collator,
)

# 4. 학습 시작 및 최종 모델 저장
trainer.train()
trainer.save_model("./kobart-dialect-final")
tokenizer.save_pretrained("./kobart-dialect-final")
