"""Local Streamlit interface for the Chinese NER course project."""
from collections import Counter
from dataclasses import asdict
from html import escape
import json

import streamlit as st

from ner.config import ROOT, load_config
from ner.entities import Entity
from ner.io import read_json, read_jsonl
from ner.llm import api_key
from ner.predict import load_predictor

LABELS = {"PER": "人名", "LOC": "地名", "ORG": "机构名"}
METHODS = {
    "dictionary": "词典与规则", "crf": "线性链 CRF", "bilstm_crf": "BiLSTM-CRF",
    "bert": "BERT", "bert_crf": "BERT-CRF", "llm": "大语言模型",
}
COMPARE_NAMES = {**METHODS, "dictionary": "词典", "crf": "CRF", "llm": "DeepSeek"}
NEURAL_METHODS = ("bilstm_crf", "bert", "bert_crf")
SAMPLES = {
    "综合示例": "姚明从上海来到北京大学，与师生交流。随后，他前往清华大学参加座谈会。",
    "实体边界": "北京大学位于北京，上海交通大学位于上海。",
    "陌生人名": "张小禾从上海来到北京大学。",
    "重复实体": "姚明从上海来到北京大学，与师生交流。随后，他前往清华大学参加座谈会，第二天又回到上海。",
    "新闻片段": "新华社北京电，姚明在上海交通大学参加活动，随后前往北京大学与师生交流。",
}
SPLITS = {"full": "完整测试集", "subset": "固定测试子集"}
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
    crf = paths["crf_model"]
    return {
        "dictionary": "本地可用" if paths["dictionary"].is_file() else "待构建",
        "crf": "本地可用" if crf.is_file() and crf.with_suffix(".json").is_file() else "待训练",
        **{
            method: "本地可用" if (paths[f"{method}_model"] / "ner_settings.json").is_file()
            else "待加载权重"
            for method in NEURAL_METHODS
        },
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
                for method in NEURAL_METHODS:
                    path = config["paths"][f"{method}_model"]
                    st.caption(f"{METHODS[method]} 权重目录")
                    st.code(str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path), language=None)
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
                artifacts = {
                    "dictionary": paths["dictionary"],
                    "crf": paths["crf_model"],
                    **{key: paths[f"{key}_model"] / "ner_settings.json" for key in NEURAL_METHODS},
                }
                artifact = artifacts[method]
                model = local_predictor(method, config, artifact.stat().st_mtime_ns)
            entities = model.predict(text)
            results[method] = {"entities": entities}
            if method == "llm":
                results[method].update(raw_chunks=model.raw_chunks, audit=model.audit)
        except (OSError, ValueError, RuntimeError, ImportError) as error:
            results[method] = {"error": str(error)}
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
            st.caption(f"将文本提交给 {config['llm']['model']}，未缓存的请求会消耗 API 额度。")
        if st.button("开始识别", type="primary", icon=":material/center_focus_strong:",
                     disabled=not text.strip() or not selected, use_container_width=True):
            with st.spinner("正在识别…"):
                run_models(config, selected, text)


def download_entities(method, entities):
    payload = json.dumps({"entities": [asdict(entity) for entity in entities]}, indent=2, ensure_ascii=False)
    st.download_button("导出 JSON", payload, file_name=f"{method}.json", mime="application/json",
                       icon=":material/download:", key=f"save_{method}", on_click="ignore")


def result_panel(method, text, result, *, preview=False):
    with st.container(border=True, key=f"result_{method}"):
        if preview:
            count = f"{len(result['entities'])} 个实体" if "entities" in result else ""
            heading(METHODS[method], count)
        else:
            heading("识别结果", METHODS[method])
        if "error" in result:
            st.error(result["error"])
            return
        entities = result["entities"]
        counts = Counter(entity.label for entity in entities)
        st.html('<div class="counts">' + "".join(
            f'<div class="count {key}"><span class="count-label">{name}</span>'
            f'<strong>{counts[key]}</strong></div>' for key, name in LABELS.items()) + '</div>')
        st.html(highlighted(text, entities))
        if preview:
            download_entities(method, entities)
            return
        details, export = st.columns([2.2, 1.6], vertical_alignment="center")
        with details:
            heading("实体明细", f"共 {len(entities)} 个")
        with export:
            download_entities(method, entities)
        if entities:
            table(["实体文本", "类别", "起点", "终点"], [
                [escape(e.text), f'<span class="badge {e.label}">{LABELS[e.label]} · {e.label}</span>',
                 e.start, e.end] for e in entities
            ])
            st.caption("位置从 0 开始计数，起点包含在内，终点不包含在内。")
        else:
            st.info("未识别到实体。可以换一个示例或尝试其他方法。")


def compare_entities(results):
    mentions = {}
    for method, result in results.items():
        for entity in result.get("entities", []):
            span = (entity.start, entity.end, entity.text)
            mentions.setdefault(span, {})[method] = entity.label
    with st.container(border=True, key="report_entity_comparison"):
        heading("实体对照", f"共 {len(mentions)} 处")
        if not mentions:
            st.info("当前没有可对照的实体。")
            return
        rows = []
        for (start, end, surface), labels in sorted(mentions.items()):
            cells = [escape(surface), f"[{start}, {end})"]
            for method in results:
                label = labels.get(method)
                if label:
                    cells.append(f'<span class="badge {label}" title="{LABELS[label]}">{label}</span>')
                else:
                    cells.append('<span class="missing-entity">—</span>')
            rows.append(cells)
        table(["实体文本", "位置", *(COMPARE_NAMES[method] for method in results)], rows)
        st.caption("位置从 0 开始，左闭右开。同一行对照原文中同一处实体，横线表示该方法没有返回这一位置。")


def raw_entity_rows(text, chunks):
    """Keep the model's offsets intact, even for malformed rows or out-of-bounds spans."""
    rows = []
    for chunk in chunks:
        offset = chunk["offset"]
        window = text[offset:offset + chunk["length"]]
        for item in chunk["entities"]:
            row = item if isinstance(item, dict) else {"text": json.dumps(item, ensure_ascii=False)}
            start, end = row.get("start"), row.get("end")
            valid = type(start) is int and type(end) is int and 0 <= start < end <= len(window)
            cells = [escape(str(row.get(key, "—"))) for key in ("text", "label", "start", "end")]
            cells.append(escape(window[start:end]) if valid else "无效位置")
            if len(chunks) > 1:
                cells.insert(0, offset)
            rows.append(cells)
    return rows


def show_llm_diagnostics(text, result):
    chunks = result.get("raw_chunks")
    if not chunks:
        return
    entities, audit = result["entities"], result["audit"]
    with st.expander("DeepSeek · 系统校验前后明细"):
        st.caption("位置从 0 开始，采用左闭右开区间。位置有误时，仅当实体文本在当前窗口内唯一匹配才纠正。"
                   "系统还会过滤无效、重复和重叠的实体。")
        headers = ["实体文本", "类别", "起点", "终点"]
        raw_headers = [*headers, "对应原文"]
        if len(chunks) > 1:
            raw_headers.insert(0, "窗口起点")
            st.caption("校验前保留各窗口的局部位置，加上窗口起点即可换算成全文位置。"
                       "相邻窗口可能包含相同上下文，校验后按全文位置合并。")
        before, after = st.columns([1.25, 1], gap="medium")
        with before:
            rows = raw_entity_rows(text, chunks)
            heading("校验前", f"模型返回 {len(rows)} 项")
            if rows:
                table(raw_headers, rows)
        with after:
            heading("校验后", f"保留 {len(entities)} 个实体")
            if entities:
                table(headers, [[escape(e.text), e.label, e.start, e.end] for e in entities])
        names = {"corrected": "纠正位置", "ambiguous": "位置不明确", "invalid": "无效",
                 "duplicate": "重复", "overlap": "重叠"}
        notes = [f"{name} {audit[key]} 项" for key, name in names.items() if audit.get(key)]
        if notes:
            st.caption(" · ".join(notes))
        payload = {"text": text, "raw_chunks": chunks, "entities": [asdict(e) for e in entities],
                   "audit": audit}
        st.download_button("导出校验前后 JSON", json.dumps(payload, ensure_ascii=False, indent=2),
                           file_name="llm_validation.json", mime="application/json",
                           icon=":material/download:", key="save_llm_validation", on_click="ignore")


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
    with right:
        if not current:
            with st.container(border=True, key="empty_panel"):
                heading("识别结果")
                st.html('<div class="empty-result">输入文本并选择方法，点击「开始识别」查看结果。</div>')
        elif len(output) == 1:
            method, result = next(iter(output.items()))
            result_panel(method, original, result)
        else:
            compare_entities(output)
    if current and len(output) > 1:
        with st.container(key="model_previews"):
            for column, (method, result) in zip(st.columns(len(output)), output.items(), strict=True):
                with column:
                    result_panel(method, original, result, preview=True)
    if current and "llm" in output:
        show_llm_diagnostics(original, output["llm"])


def comparison(config, page):
    title, scope = st.columns([1, 1.2], vertical_alignment="center")
    with title:
        heading("实验分析" if page == "metrics" else "错误案例", "MSRA")
    with scope:
        if st.session_state.get("scope") not in SPLITS:
            st.session_state.pop("scope", None)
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


def f1_comparison(results, groups):
    reference = next(iter(results.values()))["metrics"]
    headers = "".join(
        f'<th scope="col">{label}<small>{reference[group]["support"]:,} 个</small></th>'
        for group, label in groups.items()
    )
    rows = []
    for method, summary in results.items():
        cells = []
        for group in groups:
            score = f'{summary["metrics"][group]["f1"]:.2%}'
            cells.append(
                f'<td><span class="f1-value">{score}</span>'
                f'<span class="f1-strip" aria-hidden="true"><i style="width:{score}"></i></span></td>'
            )
        rows.append(
            f'<tr class="method-{method}"><th scope="row">{COMPARE_NAMES[method]}</th>'
            + "".join(cells) + "</tr>"
        )
    st.html(
        '<div class="f1-scroll"><table class="f1-table"><thead><tr><th scope="col">方法</th>'
        + headers + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def llm_validation_table(summary):
    before = summary["before_validation"]
    after = summary["metrics"]["overall"]
    keys = ("tp", "fp", "fn", "precision", "recall", "f1")
    rows = []
    for label, scores in (("校验前", before), ("校验后", after)):
        cells = [label]
        for key in keys:
            value = scores[key]
            display = f"{value:,}" if key in ("tp", "fp", "fn") else f"{value:.2%}"
            best = min if key in ("fp", "fn") else max
            cells.append(f'<strong class="best-value">{display}</strong>'
                         if value == best(before[key], after[key]) else display)
        rows.append(cells)
    with st.container(border=True, key="report_llm_validation"):
        heading("DeepSeek 系统校验前后对比", "同一批模型响应")
        table(["阶段", "正确 TP", "误检 FP", "漏检 FN", "精确率 P", "召回率 R", "F1"], rows)
        corrected = (summary.get("llm_validation") or {}).get("corrected", 0)
        note = f"共纠正 {corrected:,} 项位置。" if corrected else ""
        st.caption("校验前按原始起点划分窗口归属，每个标注实体只计一次正确。错位、重复和无效项"
                   "（含非法起点）均计为误检。校验后仅在窗口内唯一匹配时纠正位置，并过滤无效、重复和"
                   "重叠的实体。" + note + "方法对比采用校验后结果。")


def metrics_page(config, directory, results):
    results = {method: results[method] for method in METHODS if method in results}
    llm = results.get("llm", {})
    paired = llm.get("llm_output_mode") == "offsets" and bool(llm.get("before_validation"))
    first = next(iter(results.values()))
    score_keys = ("precision", "recall", "f1")
    best_scores = {key: max(summary["metrics"]["overall"][key] for summary in results.values())
                   for key in score_keys}
    best_time = min((summary["mean_uncached_ms"] for summary in results.values()
                     if summary["mean_uncached_ms"] is not None), default=None)
    with st.container(border=True, key="report_overview"):
        heading("整体表现", f"{first['examples']:,} 条文本 · {first['metrics']['overall']['support']:,} 个标注实体")
        rows = []
        for key, summary in results.items():
            overall = summary["metrics"]["overall"]
            cells = []
            for metric in score_keys:
                value = f"{overall[metric]:.2%}"
                cells.append(f'<strong class="best-value">{value}</strong>'
                             if overall[metric] == best_scores[metric] else value)
            ms = summary["mean_uncached_ms"]
            time = f"{ms:.3f} ms" if ms is not None else "全部命中缓存"
            if ms is not None and ms == best_time:
                time = f'<strong class="best-value">{time}</strong>'
            name = METHODS[key]
            if key == "llm":
                name = "DeepSeek（校验后）" if paired else "DeepSeek（历史结果）"
            rows.append([name, *cells, time])
        table(["识别方法", "精确率 P", "召回率 R", "F1", "每条平均耗时"], rows)
        st.caption("按实体微平均，要求起点、终点和类别完全匹配。耗时排除缓存命中，API 耗时包含网络往返。")
        if llm and not paired:
            st.caption("此范围的 DeepSeek 指标来自历史实验，未记录成对的校验前后指标。")
    if paired:
        llm_validation_table(llm)
    left, right = st.columns(2, gap="medium")
    for column, title, groups in [
        (left, "各类别 F1", LABELS),
        (right, "词表覆盖与 F1", {"seen": "已登录", "unseen": "未登录"}),
    ]:
        with column, st.container(border=True, key="report_" + next(iter(groups))):
            heading(title)
            f1_comparison(results, groups)
            if "seen" in groups:
                st.caption("训练集中出现过相同文本与类别的组合，记为已登录实体。")
    with st.expander("完整指标与对比图"):
        st.image(str(directory / "comparison.png"))
        st.download_button("下载 CSV", (directory / "comparison.csv").read_bytes(),
                           file_name=f"{directory.name}.csv", mime="text/csv")
    for method in NEURAL_METHODS:
        training_plot = config["paths"][f"{method}_history"].with_name("training.png")
        if training_plot.is_file():
            with st.container(border=True):
                heading(f"{METHODS[method]} 训练曲线")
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
