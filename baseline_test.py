from transformers import pipeline

MODEL = "IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment"

classifier = pipeline(
    "text-classification",
    model=MODEL,
    device=-1,
)

samples = [
    ("这家店的服务非常好，下次还会再来。", "正面"),
    ("菜品很新鲜，味道也很不错。", "正面"),
    ("物流很快，包装也很仔细。", "正面"),
    ("价格便宜，性价比很高。", "正面"),
    ("质量太差，真的很失望。", "负面"),
    ("等了一个小时还没上菜。", "负面"),
    ("收到货就坏了，客服也不处理。", "负面"),
    ("味道太咸了，完全不好吃。", "负面"),
]

label_map = {
    "positive": "正面",
    "negative": "负面",
    "neutral": "中性",
}

correct = 0
scores = []

print("MODEL:", MODEL)
print("-" * 100)
print("No. | 文本 | 输入前期望 | 模型输出 | 置信度")
print("-" * 100)

for i, (text, expected) in enumerate(samples, 1):
    result = classifier(text)[0]
    raw_label = result["label"]
    label = label_map.get(raw_label.lower(), raw_label)
    score = float(result["score"])

    correct += int(label == expected)
    scores.append(score)

    print(f"{i:02d} | {text} | {expected} | {label} ({raw_label}) | {score:.4f}")

print("-" * 100)
print(f"准确率：{correct}/{len(samples)} = {correct / len(samples):.1%}")
print(f"平均置信度：{sum(scores) / len(scores):.4f}")