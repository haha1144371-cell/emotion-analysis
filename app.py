import gradio as gr
import plotly.graph_objects as go
from transformers import pipeline

MODEL_NAME = "IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment"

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


def history_to_chart(history):
    rows = history[-10:]
    fig = go.Figure()

    if not rows:
        fig.update_layout(
            title="置信度图表（暂无数据）",
            xaxis_visible=False,
            yaxis_visible=False,
            height=360,
        )
        return fig

    labels = [
        (row[0][:14] + "…") if len(row[0]) > 14 else row[0]
        for row in rows
    ]
    scores = [float(str(row[2]).replace("%", "")) / 100 for row in rows]
    colors = [
        "#2e7d32" if row[1] == "正面"
        else "#c62828" if row[1] == "负面"
        else "#757575"
        for row in rows
    ]

    fig.add_trace(
        go.Bar(
            x=labels,
            y=scores,
            marker_color=colors,
            text=[f"{score:.1%}" for score in scores],
            textposition="auto",
            hovertemplate="%{x}<br>置信度：%{y:.1%}<extra></extra>",
        )
    )
    fig.update_layout(
        title="最近 10 条分析的置信度",
        yaxis_title="置信度",
        yaxis=dict(range=[0, 1]),
        xaxis_title="输入文本（截断）",
        xaxis_tickangle=-30,
        height=360,
        margin=dict(l=50, r=20, t=60, b=100),
    )
    return fig


def analyze_one(text, history):
    if not text.strip():
        raise gr.Error("请输入一句话。")

    text, sentiment, score = predict(text)
    row = [text[:80], sentiment, f"{score:.2%}"]
    history = (history + [row])[-50:]
    return {sentiment: score}, score, history, history, history_to_chart(history)


def analyze_batch(batch_text, history):
    lines = [line.strip() for line in batch_text.splitlines() if line.strip()]
    if not lines:
        raise gr.Error("请至少输入一句话。")

    lines = lines[:20]
    rows = []
    for line in lines:
        text, sentiment, score = predict(line)
        rows.append([text[:80], sentiment, f"{score:.2%}"])

    history = (history + rows)[-50:]
    return rows, history, history, history_to_chart(history)


with gr.Blocks(title="中文情感分析") as demo:
    gr.Markdown(
        "# 中文情感分析演示\n"
        "模型：IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment\n\n"
        "输入一句话或批量输入文本，查看正面/负面判断、置信度和历史记录。"
        "图表显示最近 10 条结果：绿色为正面，红色为负面。"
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
            chart = gr.Plot(label="置信度图表", value=history_to_chart([]))

    history = gr.State([])

    single_btn.click(
        fn=analyze_one,
        inputs=[text, history],
        outputs=[label, score, history_out, history, chart],
    )

    batch_btn.click(
        fn=analyze_batch,
        inputs=[batch, history],
        outputs=[batch_out, history_out, history, chart],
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