"""Assemble the course report and record the CSV origin of every table value."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement

from report_equations import add_equation
from report_tables import add_three_line_table, word_element


SOURCE = Path(__file__).resolve().parent
RESULTS = SOURCE.parents[1] / "results/v2"
URL = "https://github.com/ABooo0/DCCF-ReChorus"
DATASETS = {"Grocery": "Grocery_and_Gourmet_Food", "MovieLens": "ML_1MTOPK"}
MODELS = ("POP", "BPRMF", "LightGCN", "BUIR", "DirectAU", "DCCF", "TIDCCF")
FIGURES = {
    "@architecture": ("tidccf_architecture", "图 1　DCCF 传播结构与 TIDCCF-v2 候选改动。"),
    "@convergence": ("dccf_convergence", "图 2　同协议旧配置复跑与 DCCF-v2 的采样验证曲线。"),
    "@sensitivity": ("sensitivity", "图 3　原型数、意图温度和时间窗口的双协议验证敏感性。"),
    "@groups": ("group_gains", "图 4　用户活跃度与物品流行度分组的配对平均增益。"),
    "@noise": ("noise_robustness", "图 5　三档伪交互下采样测试 NDCG@10 的相对下降。"),
    "@intents": ("intent_diagnostics", "图 6　MovieLens 种子 0 的原型几何与训练电影题材富集。"),
}
REFERENCES = (
    ("Ren X, Xia L, Zhao J, Yin D, Huang C. Disentangled Contrastive Collaborative Filtering. SIGIR 2023, 1137–1146.",
     "https://doi.org/10.1145/3539618.3591665"),
    ("ReChorus. Top-K 推荐框架，实验采用提交 c164ec4。",
     "https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5"),
    ("GroupLens. MovieLens 1M Dataset.", "https://grouplens.org/datasets/movielens/1m/"),
    ("Krichene W, Rendle S. On Sampled Metrics for Item Recommendation. KDD 2020.",
     "https://research.google/pubs/on-sampled-metrics-for-item-recommendation/"),
)


def cell(file, where, *columns, fmt="{:.5f}"):
    return {"csv": file, "where": where, "columns": columns, "format": fmt}


def main_table():
    file = "protocol_comparison.csv"
    rows = []
    for model in MODELS:
        formatted = []
        for dataset in DATASETS.values():
            where = {"dataset": dataset, "model": model}
            for protocol in ("sampled", "full_catalog"):
                mean = f"{protocol}_NDCG@10_mean"
                spread = f"{protocol}_sample_sd"
                columns = (mean,) if model == "POP" else (mean, spread)
                fmt = "{:.5f}" if model == "POP" else "{:.5f} ± {:.5f}"
                formatted.append(cell(file, where, *columns, fmt=fmt))
        rows.append((model, *formatted))
    return ("表 1　两套数据的测试 NDCG@10",
            ("模型", "Grocery 采样", "Grocery 全量", "MovieLens 采样", "MovieLens 全量"),
            rows, (18, 26, 26, 26, 26),
            "注　训练模型为种子 0–4 的均值 ± 样本标准差，POP 每套数据评一次。")


def selection_table():
    file = "checkpoint_selection.csv"
    rows = []
    for label, dataset in DATASETS.items():
        for model in ("DCCF", "TIDCCF"):
            where = {"dataset": dataset, "model": model, "seed": "0"}
            values = []
            for kind in ("sampled_dev", "full_dev"):
                values.extend((cell(file, where, f"{kind}_best_epoch", fmt="{:.0f}"),
                               cell(file, where, f"{kind}_sampled_test_NDCG@10"),
                               cell(file, where, f"{kind}_full_test_NDCG@10")))
            rows.append((f"{label} {model}", *values))
    return ("表 2　两种验证选轮规则下的种子 0 测试 NDCG@10",
            ("数据与模型", "采样\n轮次", "采样选轮\n采样测试", "采样选轮\n全量测试",
             "全量\n轮次", "全量选轮\n采样测试", "全量选轮\n全量测试"),
            rows, (33, 13, 22, 22, 13, 22, 22), "注　选轮之外的训练配置相同。")


def ablation_metrics(dataset, model, variant):
    where = {"dataset": dataset, "model": model, "variant": variant}
    return [cell("ablation_summary.csv", where, f"{p}NDCG@10_mean", f"{p}NDCG@10_sample_sd",
                 fmt="{:.5f} ± {:.5f}") for p in ("", "full_")]


def channel_table():
    variants = (("完整 DCCF", "main-e3-seeds"), ("去意图视图", "E3v2-no-int-frozen-v2"),
                ("去图自适应", "E3v2-no-gaa-frozen-v2"), ("去意图自适应", "E3v2-no-iaa-frozen-v2"),
                ("去对比损失", "E3v2-no-cl-frozen-v2"))
    rows = [(label, *(value for dataset in DATASETS.values()
                      for value in ablation_metrics(dataset, "DCCF", key))) for label, key in variants]
    return ("表 3　DCCF 通道消融的测试 NDCG@10",
            ("变体", "Grocery 采样", "Grocery 全量", "MovieLens 采样", "MovieLens 全量"),
            rows, (20, 25, 25, 25, 25), "注　各配置均用种子 0–2，报告均值 ± 样本标准差。")


def module_table():
    configuration = (("DCCF-v2", "DCCF", "main"),
                     ("仅 M1", "TIDCCF", "E4v2-intent-only-frozen-v2"),
                     ("仅 M2（最终）", "TIDCCF", "E4v2-time-only-frozen-v2"))
    rows = []
    for label, dataset in DATASETS.items():
        variants = list(configuration)
        if label == "MovieLens":
            variants.insert(1, ("DCCF 同容量", "DCCF", "E4v2-matched-capacity-frozen-v2"))
        for variant, model, key in variants:
            rows.append((f"{label}　{variant}", *ablation_metrics(dataset, model, key)))
    return ("表 4　TIDCCF 模块消融的测试 NDCG@10",
            ("数据与配置", "采样", "全量"), rows, (31, 28, 28),
            "注　五种子均值 ± 样本标准差。MovieLens 的同容量 DCCF 与仅 M1 都使用 64 个原型。")


def efficiency_table():
    rows = []
    for label, dataset in DATASETS.items():
        for model in ("LightGCN", "DCCF", "TIDCCF"):
            where = {"dataset": dataset, "model": model}
            columns = ("first_epoch_seconds", "median_epoch_seconds", "peak_cuda_allocated_mib")
            values = [cell("efficiency_rtx4060.csv", where, col, fmt="{:.1f}") for col in columns]
            rows.append((f"{label}　{model}", *values))
    return ("表 5　同卡训练耗时和显存",
            ("数据与模型", "首轮（秒）", "后续中位（秒）", "峰值（MiB）"),
            rows, (34, 18, 23, 21), "注　显存为 PyTorch 在训练与验证期间的分配峰值。")


TABLES = {"@main": main_table, "@selection": selection_table, "@channels": channel_table,
          "@modules": module_table, "@efficiency": efficiency_table}


def add_link(paragraph, label, target):
    link = word_element("hyperlink")
    link.set("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id",
             paragraph.part.relate_to(target, RELATIONSHIP_TYPE.HYPERLINK, is_external=True))
    run = word_element("r")
    properties = word_element("rPr")
    properties.append(word_element("color", val="00577B"))
    properties.append(word_element("u", val="single"))
    run.append(properties)
    label_node = OxmlElement("w:t")
    label_node.text = label
    run.append(label_node)
    link.append(run)
    paragraph._p.append(link)


def add_figure(doc, tag, draft):
    stem, caption = FIGURES[tag]
    source = RESULTS / "figures" / f"{stem}.png"
    if draft and tag in {"@sensitivity", "@noise"} and not source.is_file():
        doc.add_paragraph(f"{caption.split('　', 1)[0]}待正式实验完成后纳入。", "Course Note")
        return
    section = doc.sections[-1]
    width = section.page_width - section.left_margin - section.right_margin
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(source), width=width)._inline.docPr.set("descr", caption)
    p = doc.add_paragraph(caption, "Course Note")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER


def noise_analysis(source):
    variants = (("LightGCN", ""), ("DCCF", ""), ("TIDCCF", "aug"), ("TIDCCF", "both"))
    with source.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["noise_percent"] == "30"]
    seeds = {int(row["seed"]) for row in rows}
    indexed = {(row["model"], row["time_mode"], int(row["seed"])): row for row in rows}
    expected = {(model, mode, seed) for model, mode in variants for seed in seeds}
    if len(seeds) not in (1, 3) or len(indexed) != len(rows) or indexed.keys() != expected:
        raise ValueError("Expected complete matched E7 comparisons for 30% noise")

    def drops(column):
        averages = [mean(float(indexed[model, mode, seed][column]) for seed in sorted(seeds))
                    for model, mode in variants]
        return "、".join(f"{value:.1f}%" for value in averages)

    return (f"在 30% 噪声下，LightGCN、DCCF-v2、TIDCCF-v2 的 aug 和 both 四组采样 NDCG@10"
            f" 的平均相对降幅依次为 {drops('relative_drop_percent')}。"
            f"全量排序的对应降幅为 {drops('relative_full_drop_percent')}。负降幅表示测试排序改善。")


def content_lines(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if line == "@methods":
            yield from content_lines(SOURCE / "v2_methods.zh.txt")
        elif line:
            yield line


def assemble(template, output, binding_path, draft):
    doc = Document(template)
    metadata = doc.paragraphs[:3]
    if [p.style.name for p in metadata] != ["Title", "Course Meta", "Course Meta"]:
        raise ValueError("Expected the course report title and the two metadata lines")
    for element in list(doc._element.body):
        if element.tag.endswith("}sectPr") or any(element is p._p for p in metadata):
            continue
        doc._element.body.remove(element)
    title = "DCCF 复现与时间先验改进"
    metadata[0].runs[0].text = title
    for run in metadata[0].runs[1:]:
        run.text = ""
    doc.core_properties.title = title
    if draft:
        pending = [study for study, figure in (("E5", "@sensitivity"), ("E7", "@noise"))
                   if not (RESULTS / "figures" / f"{FIGURES[figure][0]}.png").is_file()]
        note = f"审阅稿，待补 {' 与 '.join(pending)} 的最终分析。" if pending else "审阅稿。"
        doc.add_paragraph(note, "Course Note")

    bindings = []
    for line in content_lines(SOURCE / "v2_report.zh.txt"):
        if line.startswith("# "):
            doc.add_paragraph(line[2:], "Heading 1")
        elif line.startswith("## "):
            doc.add_paragraph(line[3:], "Heading 2")
        elif line.startswith("@equation "):
            add_equation(doc, line.split(maxsplit=1)[1])
        elif line in FIGURES:
            add_figure(doc, line, draft)
            if line == "@noise":
                source = RESULTS / "noise_robustness.csv"
                if not draft or source.is_file():
                    doc.add_paragraph(noise_analysis(source))
        elif line in TABLES:
            caption, headers, rows, widths, note = TABLES[line]()
            add_three_line_table(doc, caption, headers, rows, widths, RESULTS, bindings,
                                 note=note, keep_together=True)
        elif line == "@code":
            paragraph = doc.add_paragraph("项目代码与复现实验说明见 ")
            add_link(paragraph, URL, URL)
            paragraph.add_run("。项目首页提供阶段入口和复核步骤，提交包附参数和实验结果。")
        elif line == "@references":
            for number, (label, url) in enumerate(REFERENCES, 1):
                paragraph = doc.add_paragraph(f"[{number}] ", "Course Reference")
                add_link(paragraph, label, url)
        elif line.startswith("@"):
            raise ValueError(f"Unsupported report directive {line}")
        else:
            doc.add_paragraph(line)

    used = set(doc._element.xpath("//@r:id | //@r:embed | //@r:link"))
    for identifier, relationship in list(doc.part.rels.items()):
        if identifier not in used and relationship.reltype in (RELATIONSHIP_TYPE.HYPERLINK, RELATIONSHIP_TYPE.IMAGE):
            del doc.part.rels[identifier]
    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output)
    binding_path.write_text(json.dumps(bindings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Created {output} with {len(bindings)} bound values, {len(doc.tables)} tables, {len(doc.inline_shapes)} figures.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--bindings", required=True, type=Path)
    parser.add_argument("--draft", action="store_true")
    args = parser.parse_args()
    if args.template.resolve() == args.output.resolve():
        parser.error("Use a separate output path for the revised report")
    assemble(args.template, args.output, args.bindings, args.draft)


if __name__ == "__main__":
    main()
