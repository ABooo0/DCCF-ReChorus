"""Cross-check the course report's Word tables and formatting requirements."""

import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path
import re
from string import Formatter
import xml.etree.ElementTree as ET
from zipfile import ZipFile


NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}
REPOSITORY = "https://github.com/ABooo0/DCCF-ReChorus"
WORD = re.compile(r"[\u3400-\u9fff]|[A-Za-z0-9]+(?:[._/-][A-Za-z0-9]+)*")
DECIMAL = r"[<>≤≥]?[+−-]?\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?%?"
NUMERIC_CELL = re.compile(rf"{DECIMAL}(?:\s*±\s*{DECIMAL})?")


def text(node):
    return "".join(part.text or "" for part in node.findall(".//w:t", NS))


def tables(document):
    return [
        [[" ".join(text(paragraph) for paragraph in cell.findall("./w:p", NS)).strip()
          for cell in row.findall("./w:tc", NS)]
         for row in table.findall("./w:tr", NS)]
        for table in document.findall("./w:body/w:tbl", NS)
    ]


def format_binding(binding, results_dir, cached_tables):
    source = (results_dir / binding["csv"]).resolve()
    if not source.is_relative_to(results_dir) or source.suffix.lower() != ".csv":
        raise ValueError(f"Expected a CSV inside the results directory: {source}")
    if source not in cached_tables:
        with source.open(encoding="utf-8-sig", newline="") as handle:
            cached_tables[source] = list(csv.DictReader(handle))
    match = [record for record in cached_tables[source]
             if all(record[key] == str(value) for key, value in binding["where"].items())]
    address = tuple(binding[key] for key in ("table", "row", "column"))
    if len(match) != 1:
        raise ValueError(f"Expected one source row for cell {address}, found {len(match)} in {source.name}")
    values = [Decimal(match[0][key]) for key in binding["columns"]]
    placeholders = [field for _, field, _, _ in Formatter().parse(binding["format"]) if field is not None]
    if not values or len(placeholders) != len(values) or any(field != "" for field in placeholders):
        raise ValueError(f"Use one positional format placeholder for each CSV value in cell {address}")
    return binding["format"].format(*values)


def audit_numbers(word_tables, bindings, results_dir):
    if not bindings:
        raise ValueError("The report table audit requires the CSV source for each numeric cell")
    results_dir = results_dir.resolve()
    cached_tables = {}
    audited = set()
    for binding in bindings:
        address = tuple(binding[key] for key in ("table", "row", "column"))
        if address in audited or min(address) < 1:
            raise ValueError(f"Duplicate or invalid table cell: {address}")
        table, row, column = (index - 1 for index in address)
        actual = word_tables[table][row][column]
        expected = format_binding(binding, results_dir, cached_tables)
        if " ".join(actual.split()) != " ".join(expected.split()):
            raise ValueError(f"Cell {address} has {actual!r}. {binding['csv']} gives {expected!r}")
        audited.add(address)
    missing = [
        (table, row, column) for table, rows in enumerate(word_tables, 1)
        for row, cells in enumerate(rows[1:], 2) for column, value in enumerate(cells, 1)
        if NUMERIC_CELL.fullmatch(value) and (table, row, column) not in audited
    ]
    if missing:
        raise ValueError(f"Report has numeric cells without CSV bindings: {missing}")
    return len(audited)


def inspect_structure(document, links, *, final=False):
    paragraphs = document.findall("./w:body/w:p", NS)
    body = "\n".join(text(paragraph) for paragraph in paragraphs)
    count = len(WORD.findall(body))
    images = len(document.findall(".//a:blip", NS))
    equations = len(document.findall(".//m:oMath", NS))
    if not 3000 <= count <= 5000 or images > 10 or not 5 <= equations <= 6:
        raise ValueError(f"Report requirements failed: {count} text units, {images} images, {equations} Word equations")
    if final and (images != 6 or "审阅稿" in body or "待正式实验完成后纳入" in body):
        raise ValueError("The archived report must include all six figures and the finished analysis")
    linked_ids = {rel.get("Id") for rel in links if rel.get("Target") == REPOSITORY
                  and rel.get("Type", "").endswith("/hyperlink")}
    bound = any(link.get(f"{{{NS['r']}}}id") in linked_ids and REPOSITORY in text(link)
                for link in document.findall(".//w:hyperlink", NS))
    if REPOSITORY not in body or not bound:
        raise ValueError("The final report must show and hyperlink the main repository URL")
    if not all(name in body for name in ("吴腾岳", "武正阳")):
        raise ValueError("The final report must identify both group members")
    return count, images, equations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("bindings", type=Path, help="JSON array of one-based Word cells with CSV sources")
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--final", action="store_true", help="Require the six-figure final report")
    args = parser.parse_args()
    bindings = json.loads(args.bindings.read_text(encoding="utf-8"))
    with ZipFile(args.report) as report:
        document = ET.fromstring(report.read("word/document.xml"))
        links = ET.fromstring(report.read("word/_rels/document.xml.rels"))
    verified = audit_numbers(tables(document), bindings, args.results_dir)
    count, images, equations = inspect_structure(document, links, final=args.final)
    print(f"Verified {verified} numeric cells, {count} text units, {images} images and {equations} equations")


if __name__ == "__main__":
    main()
