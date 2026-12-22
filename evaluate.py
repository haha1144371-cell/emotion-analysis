import csv
from collections import Counter

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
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
    ("客服态度很好，问题很快就解决了。", "正面"),
    ("质量比想象中好，用起来很顺手。", "正面"),
    ("这次购物体验非常满意。", "正面"),
    ("产品做工精细，外观也很漂亮。", "正面"),
    ("发货速度快，第二天就收到了。", "正面"),
    ("味道正宗，份量也很足。", "正面"),
    ("酒店房间干净整洁，住得很舒服。", "正面"),
    ("老师讲得很清楚，收获很大。", "正面"),
    ("这本书内容很实用，推荐阅读。", "正面"),
    ("电影剧情很精彩，演员表现也不错。", "正面"),
    ("空调制冷效果很好，而且很安静。", "正面"),
    ("质量太差，真的很失望。", "负面"),
    ("等了一个小时还没上菜。", "负面"),
    ("收到货就坏了，客服也不处理。", "负面"),
    ("味道太咸了，完全不好吃。", "负面"),
    ("物流太慢，包装也破损了。", "负面"),
    ("价格太贵，完全不值这个钱。", "负面"),
    ("做工粗糙，用了两天就出问题。", "负面"),
    ("服务态度很差，以后再也不会来了。", "负面"),
    ("酒店房间有异味，隔音也很差。", "负面"),
    ("内容很无聊，看了几分钟就看不下去了。", "负面"),
    ("衣服尺寸不对，而且布料很薄。", "负面"),
    ("系统经常卡顿，体验非常糟糕。", "负面"),
    ("客服一直推脱，问题始终没有解决。", "负面"),
    ("这本书错别字很多，排版也很乱。", "负面"),
    ("空调噪音很大，制冷效果也不好。", "负面"),
]


def to_chinese(raw_label: str) -> str:
    label = raw_label.lower()
    if "pos" in label:
        return "正面"
    if "neg" in label:
        return "负面"
    if "neutral" in label:
        return "中性"
    return raw_label


print("MODEL:", MODEL)
print("测试集数量:", len(samples))

y_true = []
y_pred = []
scores = []
rows = []

for i, (text, expected) in enumerate(samples, 1):
    result = classifier(text)[0]
    raw_label = result["label"]
    pred = to_chinese(raw_label)
    score = float(result["score"])

    y_true.append(expected)
    y_pred.append(pred)
    scores.append(score)
    rows.append(
        [i, text, expected, f"{pred} ({raw_label})", f"{score:.4f}", pred == expected]
    )

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, pos_label="正面", zero_division=0)
recall = recall_score(y_true, y_pred, pos_label="正面", zero_division=0)
f1 = f1_score(y_true, y_pred, pos_label="正面", zero_division=0)
cm = confusion_matrix(y_true, y_pred, labels=["正面", "负面"])
average_confidence = sum(scores) / len(scores)

print("\n===== 混淆矩阵 =====")
print("真实\\预测\t正面\t负面")
print(f"正面\t\t{cm[0][0]}\t{cm[0][1]}")
print(f"负面\t\t{cm[1][0]}\t{cm[1][1]}")

print("\n===== 指标 =====")
print(f"准确率 Accuracy : {accuracy:.4f}")
print(f"精确率 Precision: {precision:.4f}")
print(f"召回率 Recall   : {recall:.4f}")
print(f"F1             : {f1:.4f}")
print(f"平均置信度       : {average_confidence:.4f}")

print("\n===== 分类报告 =====")
print(
    classification_report(
        y_true,
        y_pred,
        labels=["正面", "负面"],
        digits=4,
        zero_division=0,
    )
)

print("\n===== 标签分布 =====")
print("真实标签:", dict(Counter(y_true)))
print("预测标签:", dict(Counter(y_pred)))

with open("evaluation_results.csv", "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["序号", "文本", "真实标签", "模型输出", "置信度", "是否正确"])
    writer.writerows(rows)

print("\n详细结果已保存到 evaluation_results.csv")