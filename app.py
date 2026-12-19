from dataclasses import asdict
from html import escape

import streamlit as st

from ner.config import load_config
from ner.io import read_json
from ner.predict import load_predictor

NAMES = {"dictionary": "词典与规则", "bert": "BERT", "llm": "大语言模型"}
COLORS = {"PER": "#FDE3EA", "LOC": "#D6F4E6", "ORG": "#DBEAFF"}


def highlighted(text, entities):
    boundaries = sorted({0, len(text)} | {point for e in entities for point in (e.start, e.end)})
    chunks = []
    for start, end in zip(boundaries, boundaries[1:]):
        fragment = escape(text[start:end])
        labels = list(dict.fromkeys(e.label for e in entities if e.start <= start < e.end))
        if labels:
            title = escape(", ".join(labels), quote=True)
            fragment = f'<mark title="{title}" style="background:{COLORS[labels[0]]};color:#17202a">{fragment}</mark>'
        chunks.append(fragment)
    return '<div style="white-space:pre-wrap;line-height:1.9">' + "".join(chunks) + "</div>"


@st.cache_resource
def local_predictor(method, config, revision):
    return load_predictor(method, config)


def recognize(config):
    with st.form("recognize"):
        text = st.text_area("中文文本", placeholder="例如：李华在北京大学参加研讨会。")
        methods = st.multiselect("识别方法", list(NAMES), ["dictionary"], format_func=NAMES.get)
        submit = st.form_submit_button("开始识别")
    if not submit:
        return
    if not text.strip() or not methods:
        st.warning("请输入中文文本并选择识别方法。")
        return
    columns = st.columns(len(methods))
    for method, column in zip(methods, columns, strict=True):
        with column:
            st.subheader(NAMES[method])
            try:
                if method == "llm":
                    predictor = load_predictor(method, config)
                else:
                    paths = config["paths"]
                    artifact = (paths["dictionary"] if method == "dictionary"
                                else paths["bert_model"] / "ner_settings.json")
                    if not artifact.is_file():
                        if method == "dictionary":
                            st.info("请先运行 python -m ner build-dictionary 生成词典。")
                        else:
                            st.info("请将服务器上的最佳模型目录复制到本机配置的 bert_model 路径。")
                        continue
                    predictor = local_predictor(method, config, artifact.stat().st_mtime_ns)
                with st.spinner("正在识别"):
                    entities = predictor.predict(text)
            except (OSError, ValueError, RuntimeError, ImportError) as error:
                st.error(str(error))
                continue
            st.markdown(highlighted(text, entities), unsafe_allow_html=True)
            if entities:
                st.dataframe([asdict(entity) for entity in entities],
                             column_order=("text", "label", "start", "end"), hide_index=True,
                             column_config={"text": "实体", "label": "类别", "start": "起点", "end": "终点"})
            else:
                st.info("未识别到实体。")
            st.caption("字符位置从 0 开始，左闭右开。")
    st.markdown(" · ".join(
        f'<mark style="background:{color};color:#17202a">{label}</mark>'
        for label, color in COLORS.items()
    ), unsafe_allow_html=True)


def show_experiments(config):
    paths = config["paths"]
    splits = {"subset": "固定测试子集", "full": "完整测试集", "validation": "验证集"}
    split = st.radio("评价范围", list(splits), format_func=splits.get, horizontal=True)
    directory = paths["results"] / split
    index = directory / "comparison.json"
    if index.exists():
        comparison = read_json(index)
        results = [
            read_json(directory / method / "summary.json") for method in comparison["methods"]
        ]
        results = [row for row in results if row["comparison_id"] == comparison["comparison_id"]]
        st.dataframe([{
            "方法": NAMES[row["method"]], "句数": row["examples"],
            "Precision": row["metrics"]["overall"]["precision"],
            "Recall": row["metrics"]["overall"]["recall"],
            "F1": row["metrics"]["overall"]["f1"],
            "平均未缓存耗时（ms）": row["mean_uncached_ms"],
        } for row in results], hide_index=True)
        if (directory / "comparison.png").exists():
            st.image(str(directory / "comparison.png"))
    else:
        st.info("此范围暂无已保存的实验结果。")
    st.subheader("BERT 训练曲线")
    training_plot = paths["bert_history"].with_name("training.png")
    if training_plot.exists():
        st.image(str(training_plot))
    else:
        st.info("完成 BERT 训练后，这里会显示损失与验证指标。")


def main():
    st.set_page_config(page_title="中文命名实体识别", layout="wide")
    st.title("中文命名实体识别")
    config = load_config()
    inference, experiment = st.tabs(["实体识别", "实验结果"])
    with inference:
        recognize(config)
    with experiment:
        show_experiments(config)


if __name__ == "__main__":
    main()
