# -*- coding: utf-8 -*-
"""读取外部表：CSV / XLSX / JSON 统一成 (表头, 行列表)。"""
import csv
import json
import os

ENCODINGS = ("utf-8-sig", "utf-8", "gbk", "gb18030")


def read_csv(path):
    last = None
    for enc in ENCODINGS:
        try:
            with open(path, encoding=enc, newline="") as f:
                reader = csv.DictReader(f)
                rows = [dict(r) for r in reader]
                return list(reader.fieldnames or []), rows
        except UnicodeDecodeError as exc:
            last = exc
    raise ValueError("CSV 编码无法识别（试过 %s）：%s" % ("/".join(ENCODINGS), last))


def read_xlsx(path):
    try:
        from openpyxl import load_workbook
    except ImportError:
        raise RuntimeError("读 xlsx 需要 openpyxl：pip install openpyxl")
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb[wb.sheetnames[0]]
    it = ws.iter_rows(values_only=True)
    try:
        headers = [str(h).strip() if h is not None else "" for h in next(it)]
    except StopIteration:
        return [], []
    rows = []
    for values in it:
        if values is None or all(v is None or str(v).strip() == "" for v in values):
            continue
        rows.append({headers[i]: values[i] for i in range(min(len(headers), len(values)))})
    return headers, rows


def read_json(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        if isinstance(data.get("students"), dict):        # 项目内置格式
            rows = list(data["students"].values())
        elif isinstance(data.get("rows"), list):
            rows = data["rows"]
        else:
            rows = []
    else:
        rows = data
    headers = []
    for r in rows:
        for k in r:
            if k not in headers:
                headers.append(k)
    return headers, rows


def read_table(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".csv", ".tsv", ".txt"):
        return read_csv(path)
    if ext in (".xlsx", ".xlsm"):
        return read_xlsx(path)
    if ext == ".json":
        return read_json(path)
    raise ValueError("不支持的文件类型：%s（支持 csv / xlsx / json）" % ext)
