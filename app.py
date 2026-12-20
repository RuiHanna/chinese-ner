"""Local Streamlit interface for the Chinese NER course project."""
from collections import Counter
from dataclasses import asdict
from html import escape
import json

import streamlit as st

from ner.config import ROOT, load_config
from ner.entities import Entity
from ner.io import read_json, read_jsonl
from ner.llm import OUTPUT_MODES, api_key
from ner.predict import load_predictor

LABELS = {"PER": "人名", "LOC": "地名", "ORG": "机构名"}
METHODS = {"dictionary": "词典与规则", "bert": "BERT", "llm": "大语言模型"}
SAMPLES = {
    "综合示例": "姚明从上海来到北京大学，与师生交流。随后，他前往清华大学参加座谈会。",
    "实体边界": "北京大学位于北京，上海交通大学位于上海。",
    "陌生人名": "张小禾从上海来到北京大学。",
    "重复实体": "姚明从上海来到北京大学，与师生交流。随后，他前往清华大学参加座谈会，第二天又回到上海。",
    "新闻片段": "新华社北京电，姚明在上海交通大学参加活动，随后前往北京大学与师生交流。",
}
SPLITS = {"full": "完整测试集", "subset": "固定测试子集", "validation": "验证集"}
ERRORS = {"boundary": "边界错误", "label": "类别错误", "missed": "漏检", "spurious": "误检"}
NAV = {
    "recognize": ":material/document_scanner: 实体识别",
    "metrics": ":material/bar_chart: 实验分析",
    "errors": ":material/troubleshoot: 错误案例",
}


def heading(label, detail=""):
    st.html(f'<div class="section-title">{escape(label)}<small>{escape(detail)}</small></div>')


def highlighted(text, entities):
    """Render original text safely, retaining the exact offsets of every span."""
    chunks = []
    previous = 0
    for entity in sorted(entities):
        chunks.append(escape(text[previous:entity.start]))
        chunks.append(
            f'<mark class="tag {entity.label}" title="[{entity.start}, {entity.end})">'
            f'{escape(entity.text)}<b>{entity.label}</b></mark>'
        )
        previous = entity.end
    chunks.append(escape(text[previous:]))
    return '<div class="passage">' + "".join(chunks) + '</div>'


def table(headers, rows):
    columns = "".join(f"<th>{escape(name)}</th>" for name in headers)
    body = "".join("<tr>" + "".join(f"<td>{value}</td>" for value in row) + "</tr>" for row in rows)
    st.html(f'<div class="table-scroll"><table class="ner-table"><thead><tr>{columns}</tr></thead>'
            f'<tbody>{body}</tbody></table></div>')


def availability(config):
    paths = config["paths"]
    llm = config["llm"]
    return {
        "dictionary": "本地可用" if paths["dictionary"].is_file() else "待构建",
        "bert": "本地可用" if (paths["bert_model"] / "ner_settings.json").is_file() else "待加载权重",
        "llm": "已配置" if llm["base_url"] and llm["model"] and api_key(llm) else "待配置",
    }


def header(config, status):
    with st.container(key="topbar"):
        brand, nav, settings = st.columns([3.6, 5, 1.65], vertical_alignment="center")
        with brand:
            st.html('<div class="brand"><span class="logo">字</span>中文命名实体识别</div>')
        with nav:
            page = st.pills("导航", list(NAV), format_func=NAV.get, default="recognize",
                            label_visibility="collapsed", key="nav")
        with settings:
            with st.popover("模型配置", icon=":material/tune:", use_container_width=True):
                heading("模型配置")
                for key, name in METHODS.items():
                    st.write(f"**{name}** · {status[key]}")
                st.caption("BERT 权重目录")
                st.code(str(config["paths"]["bert_model"].relative_to(ROOT))
                        if config["paths"]["bert_model"].is_relative_to(ROOT)
                        else str(config["paths"]["bert_model"]), language=None)
                st.caption("大语言模型")
                st.text(config["llm"]["model"])
                st.caption("在项目根目录的 .env 文件填写密钥，保存后点击下方按钮。")
                st.code(config["llm"]["api_key_env"] + "=你的密钥", language=None)
                st.button("重新检查配置", icon=":material/refresh:", use_container_width=True)
    return page or "recognize"


@st.cache_resource(show_spinner=False)
def local_predictor(method, config, revision):
    return load_predictor(method, config)


def run_models(config, methods, text):
    results = {}
    for method in methods:
        try:
            if method == "llm":
                model = load_predictor(method, config)
            else:
                paths = config["paths"]
                artifact = paths["dictionary"] if method == "dictionary" else paths["bert_model"] / "ner_settings.json"
                model = local_predictor(method, config, artifact.stat().st_mtime_ns)
            entities = model.predict(text)
            results[method] = {"entities": entities, "audit": getattr(model, "audit", None),
                               "cache_hit": getattr(model, "last_cache_hit", False)}
        except (OSError, ValueError, RuntimeError, ImportError) as error:
            results[method] = {"error": str(error)}
        if method == "llm":
            results[method]["output_mode"] = config["llm"].get("output_mode", "offsets")
    st.session_state.output = (text, results)


def update_example():
    state = st.session_state
    state.sample_name = state.example
    if state.sample_name is not None:
        state.draft = SAMPLES[state.sample_name]
        state.editor = state.draft


def clear_text():
    st.session_state.draft = ""
    st.session_state.editor = ""
    st.session_state.output = ("", {})
    st.session_state.sample_name = None
    st.session_state.example = None


def input_panel(config, status):
    state = st.session_state
    with st.container(key="input_panel", border=True):
        title, sample, clear = st.columns([2.3, 1.65, .55], vertical_alignment="center")
        with title:
            heading("输入文本")
        with sample:
            if "example" not in state:
                state.example = state.sample_name
            st.selectbox("切换示例", SAMPLES.keys(), label_visibility="collapsed", key="example",
                         on_change=update_example, index=None, placeholder="选择示例")
        with clear:
            st.button("清空", icon=":material/delete_outline:", help="清空文本", key="clear",
                      on_click=clear_text, use_container_width=True)
        if "editor" not in state:
            state.editor = state.draft
        text = st.text_area("中文文本", height=164, placeholder="输入或粘贴要识别的中文文本…",
                            key="editor", label_visibility="collapsed")
        state.draft = text
        st.html(f'<div class="char-count">{len(text):,} 个字符</div>')
        heading("识别方法", "可多选对比")
        selected = []
        for method, name in METHODS.items():
            ready = status[method] in ("本地可用", "已配置")
            with st.container(key=f"option_{method}"):
                checkbox, note = st.columns([2, 1], vertical_alignment="center")
                with checkbox:
                    if st.checkbox(name, value=method in state.methods, disabled=not ready, key=f"use_{method}"):
                        if ready:
                            selected.append(method)
                with note:
                    indicator = "ready" if ready else "pending"
                    st.html(f'<div class="status {indicator}">{status[method]}</div>')
        state.methods = selected
        if "llm" in selected:
            default_mode = config["llm"].get("output_mode", "offsets")
            mode = st.radio("LLM 定位方式", list(OUTPUT_MODES), index=list(OUTPUT_MODES).index(default_mode),
                            format_func=OUTPUT_MODES.get, horizontal=True, key="llm_mode")
            config = config | {"llm": config["llm"] | {"output_mode": mode}}
            st.caption(f"将文本提交给 {config['llm']['model']}，未缓存的请求会消耗 API 额度。")
        if st.button("开始识别", type="primary", icon=":material/center_focus_strong:",
                     disabled=not text.strip() or not selected, use_container_width=True):
            with st.spinner("正在识别…"):
                run_models(config, selected, text)


def result_panel(method, text, result):
    with st.container(border=True, key=f"result_{method}"):
        heading("识别结果", METHODS[method])
        if "error" in result:
            st.error(result["error"])
            return
        entities = result["entities"]
        counts = Counter(entity.label for entity in entities)
        st.html('<div class="counts">' + "".join(
            f'<div class="count {key}"><span class="dot"></span>{name}<small>{key}</small>'
            f'<strong>{counts[key]}</strong></div>' for key, name in LABELS.items()) + '</div>')
        st.html(highlighted(text, entities))
        if result["audit"] is not None:
            audit = result["audit"]
            source = "本地缓存" if result["cache_hit"] else "API 响应"
            if result["output_mode"] == "text":
                positions = f"程序定位 · 已过滤 {audit['ambiguous']} 项位置不明确的提及"
            else:
                positions = f"已纠正 {audit['repaired']} 项位置"
            st.caption(f"{source} · {positions} · 已过滤 {audit['invalid']} 项格式或位置错误、"
                       f"{audit['duplicate']} 项重复、{audit['overlap']} 项重叠")
        details, export = st.columns([3, 1.8], vertical_alignment="center")
        payload = json.dumps({"entities": [asdict(e) for e in entities]}, indent=2, ensure_ascii=False)
        with details:
            heading("实体明细", f"共 {len(entities)} 个")
        with export:
            st.download_button("导出 JSON", payload, file_name=f"{method}.json", mime="application/json",
                               icon=":material/download:", key=f"save_{method}", on_click="ignore")
        if entities:
            table(["实体文本", "类别", "起点", "终点"], [
                [escape(e.text), f'<span class="badge {e.label}">{LABELS[e.label]} · {e.label}</span>',
                 e.start, e.end] for e in entities
            ])
            st.caption("位置从 0 开始计数，起点包含在内，终点不包含在内。")
        else:
            st.info("未识别到实体。可以换一个示例或尝试其他方法。")


def recognize(config, status):
    state = st.session_state
    if "draft" not in state:
        state.sample_name = next(iter(SAMPLES))
        state.draft = SAMPLES[state.sample_name]
        state.methods = ["dictionary"]
        state.output = ("", {})
        if status["dictionary"] == "本地可用":
            run_models(config, ["dictionary"], state.draft)
    left, right = st.columns([.43, .57], gap="medium")
    with left:
        input_panel(config, status)
    original, output = state.output
    current = bool(output) and original == state.draft and list(output) == state.methods
    if current and "llm" in output:
        current = output["llm"].get("output_mode", "offsets") == state.llm_mode
    with right:
        if not current:
            with st.container(border=True, key="empty_panel"):
                heading("识别结果")
                st.html('<div class="empty-result">输入文本并选择方法，点击「开始识别」查看结果。</div>')
        elif len(output) == 1:
            method, result = next(iter(output.items()))
            result_panel(method, original, result)
        else:
            heading("方法对比", "各方法识别的实体数量")
            st.html('<div class="counts">' + "".join(
                f'<div class="count"><span>{METHODS[method]}</span>'
                f'<strong>{len(result["entities"]) if "entities" in result else "—"}</strong></div>'
                for method, result in output.items()
            ) + '</div>')
    if current and len(output) > 1:
        for column, (method, result) in zip(st.columns(len(output)), output.items(), strict=True):
            with column:
                result_panel(method, original, result)


def comparison(config, page):
    title, scope = st.columns([1, 1.2], vertical_alignment="center")
    with title:
        heading("实验分析" if page == "metrics" else "错误案例", "MSRA")
    with scope:
        split = st.segmented_control("评价范围", list(SPLITS), format_func=SPLITS.get,
                                     default="full", label_visibility="collapsed", key="scope") or "full"
    directory = config["paths"]["results"] / split
    index = directory / "comparison.json"
    if not index.exists():
        st.info("当前范围暂无评价记录。")
        return
    comparison = read_json(index)
    results = {}
    for method in comparison["methods"]:
        summary = read_json(directory / method / "summary.json")
        if summary["comparison_id"] == comparison["comparison_id"]:
            results[method] = summary
    if not results:
        st.info("数据划分已更新，请重新运行评价。")
        return
    if page == "metrics":
        metrics_page(config, directory, results)
    else:
        errors_page(directory, results)


def metrics_page(config, directory, results):
    first = next(iter(results.values()))
    with st.container(border=True, key="report_overview"):
        heading("整体表现", f"{first['examples']:,} 条文本 · {first['metrics']['overall']['support']:,} 个标注实体")
        rows = []
        for key, summary in results.items():
            overall = summary["metrics"]["overall"]
            ms = summary["mean_uncached_ms"]
            rows.append([METHODS[key], *[f"{overall[k]:.2%}" for k in ("precision", "recall", "f1")],
                         f"{ms:.3f} ms" if ms is not None else "全部命中缓存"])
        table(["识别方法", "精确率 P", "召回率 R", "F1", "每条平均耗时"], rows)
        st.caption("按实体微平均，要求起点、终点和类别完全匹配。耗时排除缓存命中，API 耗时包含网络往返。")
        if "llm" in results and results["llm"].get("llm_validation"):
            summary = results["llm"]
            audit = summary["llm_validation"]
            mode = summary.get("llm_output_mode", "offsets")
            st.caption(f"LLM 校验 · {OUTPUT_MODES[mode]} · 已纠正位置 {audit.get('repaired', 0)} 项"
                       f" · 位置不明确 {audit.get('ambiguous', 0)} 项 · 无效 {audit['invalid']} 项"
                       f" · 重复 {audit['duplicate']} 项 · 重叠 {audit['overlap']} 项")
    left, right = st.columns(2, gap="medium")
    for column, title, groups in [
        (left, "各类别 F1", LABELS),
        (right, "词表覆盖与 F1", {"seen": "已登录", "unseen": "未登录"}),
    ]:
        with column, st.container(border=True, key="report_" + next(iter(groups))):
            heading(title)
            for key, summary in results.items():
                if len(results) > 1:
                    st.caption(METHODS[key])
                for group, label in groups.items():
                    values = summary["metrics"][group]
                    f1 = values["f1"]
                    st.html(f'<div class="bar-row {group}"><div>{label} <small>{values["support"]:,} 个</small>'
                            f'<strong>{f1:.2%}</strong></div><div class="track"><div style="width:{f1:.4%}"></div></div></div>')
            if "seen" in groups:
                st.caption("训练集中出现过相同文本与类别的组合，记为已登录实体。")
    with st.expander("完整指标与对比图"):
        st.image(str(directory / "comparison.png"))
        st.download_button("下载 CSV", (directory / "comparison.csv").read_bytes(),
                           file_name=f"{directory.name}.csv", mime="text/csv")
    training_plot = config["paths"]["bert_history"].with_name("training.png")
    if training_plot.is_file():
        with st.container(border=True):
            heading("BERT 训练曲线")
            st.image(str(training_plot))


@st.cache_data(show_spinner=False)
def load_cases(path, revision):
    return read_jsonl(path)


def errors_page(directory, results):
    with st.container(border=True, key="report_filters"):
        method_col, kind_col, search_col = st.columns([1, 1, 1.6])
        method = method_col.selectbox("识别方法", list(results), format_func=METHODS.get)
        summary = results[method]
        kinds = {key: f"{label} · {summary['errors'].get(key, 0):,}" for key, label in ERRORS.items()}
        kind = kind_col.selectbox("错误类型", list(kinds), format_func=kinds.get)
        query = search_col.text_input("查找案例", placeholder="输入关键词或样本 ID").strip()
        path = directory / method / "errors.jsonl"
        rows = [row for row in load_cases(path, path.stat().st_mtime_ns) if row["type"] == kind
                and (query in row["id"] or query in row["text"])]
        if not rows:
            st.info("没有符合当前条件的案例。")
            return
        index = st.selectbox("选择案例", range(len(rows)), format_func=lambda i:
                             f"{i+1} / {len(rows)}　{rows[i]['id']}　{rows[i]['text'][:38]}")
        row = rows[index]
    gold, pred = st.columns(2, gap="medium")
    for column, key, title in [(gold, "gold", "人工标注"), (pred, "prediction", "模型预测")]:
        with column, st.container(border=True, key="report_" + key):
            entity = Entity(**row[key]) if row[key] else None
            detail = f"{entity.label}  [{entity.start}, {entity.end})" if entity else "无对应实体"
            heading(title, detail)
            st.html(highlighted(row["text"], [entity] if entity else []))
    st.caption("仅高亮本次错误涉及的实体。相同边界优先匹配类别错误，再按同类实体的重叠程度配对边界错误。")


def main():
    st.set_page_config(page_title="中文命名实体识别", layout="wide")
    st.html(ROOT / "ui.css")
    config = load_config()
    status = availability(config)
    page = header(config, status)
    if page == "recognize":
        recognize(config, status)
    else:
        comparison(config, page)


if __name__ == "__main__":
    main()
