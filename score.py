import math

def score_sentence(sentence):
    """
    점수가 높을수록(0에 가까울수록) 자연스러운 사투리 문장입니다.
    (음수 로그 우도 평균값 반환)
    """
    words = sentence.split()
    if not words:
        return -999.0

    total_loss = 0.0
    for i in range(len(words)):
        # i번째 어절만 <mask>로 가림
        masked = " ".join(words[:i] + [tokenizer.mask_token] + words[i + 1 :])
        inputs = tokenizer(masked, return_tensors="pt", return_token_type_ids=False)
        labels = tokenizer(
            text_target=sentence, return_tensors="pt", return_token_type_ids=False
        )["input_ids"]

        with torch.no_grad():
            loss = model(**inputs, labels=labels).loss.item()
        total_loss += loss

    avg_loss = total_loss / len(words)
    return -avg_loss  # 높을수록 자연스러움 (PPL을 원하면 math.exp(avg_loss) 사용)

# 사용 예시
s1 = "밥 뭇나?"
s2 = "밥 먹었노?"  # 문맥/사투리상 어색한 경우
print(f"문장1 점수: {score_sentence(s1):.4f}")
print(f"문장2 점수: {score_sentence(s2):.4f}")
