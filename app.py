import gradio as gr
from transformers import pipeline

MODEL_NAME = "IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment"

#使用 CPU
classifier = pipeline(
    "text-classification",
    model=MODEL_NAME,
    device=-1,
)


def to_chinese(label: str) -> str:
    label = label.lower()
    if "pos" in label:
        return "正面"
    if "neg" in label:
        return "负面"
    if "neutral" in label:
        return "中性"
    return label


def predict(text: str):
    text = text.strip()[:500]
    result = classifier(text)[0]
    sentiment = to_chinese(result["label"])
    score = float(result["score"])
    return text, sentiment, score


def analyze_one(text, history):
    if not text.strip():
        raise gr.Error("请输入一句话。")

    text, sentiment, score = predict(text)
    row = [text[:80], sentiment, f"{score:.2%}"]
    history = (history + [row])[-50:]

    return {sentiment: score}, score, history, history


def analyze_batch(batch_text, history):
    lines = [line.strip() for line in batch_text.splitlines() if line.strip()]
    if not lines:
        raise gr.Error("请至少输入一句话。")

    lines = lines[:20]  # 一次最多分析 20 句
    rows = []

    for line in lines:
        text, sentiment, score = predict(line)
        rows.append([text[:80], sentiment, f"{score:.2%}"])

    history = (history + rows)[-50:]
    return rows, history, history


with gr.Blocks(title="中文情感分析") as demo:
    gr.Markdown(
        "# 中文情感分析演示\n"
        "模型：IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment\n\n"
        "输入一句话或批量输入文本，查看正面/负面判断及置信度。"
    )

    with gr.Row():
        with gr.Column():
            text = gr.Textbox(
                label="输入一句话",
                lines=3,
                placeholder="例如：这家店的服务非常好，下次还会再来。",
            )
            single_btn = gr.Button("分析", variant="primary")

            batch = gr.Textbox(
                label="批量输入（每行一句，最多 20 句）",
                lines=5,
                placeholder="第一句\n第二句\n第三句",
            )
            batch_btn = gr.Button("批量分析")

        with gr.Column():
            label = gr.Label(label="情感")
            score = gr.Number(label="置信度（0～1）", precision=3)
            batch_out = gr.Dataframe(
                headers=["输入文本", "情感", "置信度"],
                label="批量分析结果",
            )
            history_out = gr.Dataframe(
                headers=["输入文本", "情感", "置信度"],
                label="历史记录",
            )

    history = gr.State([])

    single_btn.click(
        fn=analyze_one,
        inputs=[text, history],
        outputs=[label, score, history_out, history],
    )

    batch_btn.click(
        fn=analyze_batch,
        inputs=[batch, history],
        outputs=[batch_out, history_out, history],
    )

    gr.Examples(
        examples=[
            ["这家店的服务非常好，下次还会再来。"],
            ["质量太差，真的很失望。"],
            ["今天中午去店里吃了顿饭。"],
        ],
        inputs=[text],
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)