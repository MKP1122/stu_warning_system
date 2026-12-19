# -*- coding: utf-8 -*-
"""答辩演示脚本：小样 CSV → 导入数据集 → 按数据集重建语料/题库 → 页面 ?ds= 跟随。

用法
----
    python -m tools.demo_p3 [--dataset demo_p3] [--keep]

步骤（每步一行带序号的日志）
----------------------------
    [1/5] 在系统临时目录生成 6 行小样 CSV（不往仓库里写小样文件）
    [2/5] python -m ingest --file ... --dataset <id> --name ... --auto
    [3/5] python -m data.corpus --dataset <id>     → data/datasets/<id>/corpus.json
    [4/5] python -m data.qa_rag --dataset <id>     → data/datasets/<id>/qa.json
    [5/5] app.test_client() 校验 /corpus?ds= /desk?ds= 与 /api/desk、/api/stats
          跟随了新数据集；/ask 只校验 200（该页暂不消费 ?ds=，问答题库钉在全局基线）

清理策略
--------
  * 默认（不带 --keep）：结束前（无论成功还是失败）删除 data/datasets/<id>/，
    并把 data/datasets/index.json 按运行前字节原样写回（原文件不存在则删除新件），
    保证跑完 git status 与跑之前一致、results/ 不被碰。
  * --keep：成功时保留数据集目录与索引条目，供现场开页面看 ?ds= 跟随；
    失败时仍清理半成品（避免留下建了一半的数据集）。
    保留后演示结束可按脚本末尾提示手动清理（删除目录 + 还原 index.json）。

退出码
------
    0 成功
    1 某一步失败（已清理，输出失败步骤与子进程输出尾部）
    2 参数错误 / 数据集 id 不合法 / 与已有数据集目录或索引条目冲突
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from urllib.parse import quote

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

DATASETS_DIR = os.path.join(ROOT, "data", "datasets")
INDEX_PATH = os.path.join(DATASETS_DIR, "index.json")

DEFAULT_DATASET = "demo_p3"
SAMPLE_NAME = "答辩演示小样"
SAMPLE_SOURCE = "tools.demo_p3 内置小样"
STEP_TIMEOUT = 300

#: 数据集 id 直接用作目录名：只允许字母数字开头 + 字母数字/下划线/连字符
DATASET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")

#: 列名全部能被 ingest 按别名表猜到；缺勤率按 0~1 写，趋势用中文别名（入库归一）
SAMPLE_HEADERS = ("学号", "绩点", "挂科门数", "挂科学分", "缺勤率", "均分趋势", "专业")
#: 6 行覆盖红 / 橙 / 黄 / 蓝 / 正常，校验不阻断（全部在范围内、无非法规举值）
SAMPLE_ROWS = (
    ("2026001", "2.00", "2", "8", "0.25", "下滑", "计算机"),   # RED：挂科 ≥ 2 门
    ("2026002", "2.70", "1", "8", "0.05", "平稳", "护理学"),   # ORANGE：挂 1 门且学分 ≥ 6
    ("2026003", "2.20", "0", "0", "0.15", "平稳", "法学"),     # YELLOW：绩点 < 2.5 且缺勤 > 10%
    ("2026004", "2.80", "0", "0", "0.15", "平稳", "英语"),     # BLUE：绩点 < 3.0 且缺勤 > 10%
    ("2026005", "3.60", "0", "0", "0.05", "平稳", "计算机"),   # NORMAL
    ("2026006", "2.90", "0", "0", "0.05", "下滑", "数学"),     # BLUE：绩点 < 3.0 且均分下滑
)


class StepError(Exception):
    """某一步失败；output 为子进程输出或具体断言说明，失败时打印尾部。"""

    def __init__(self, message, output=""):
        super().__init__(message)
        self.output = output


# --------------------------------------------------------------------------
# 小工具
# --------------------------------------------------------------------------
def _env():
    """子进程统一 UTF-8：Windows 管道默认 GBK，中文输出会乱码/炸编码。"""
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def _run(argv, timeout=STEP_TIMEOUT):
    """跑一个子进程，返回 (退出码, 合并输出, 耗时秒)；超时记 124。"""
    t0 = time.time()
    try:
        proc = subprocess.run(argv, cwd=ROOT, env=_env(), capture_output=True,
                              text=True, encoding="utf-8", errors="replace",
                              timeout=timeout)
        out = (proc.stdout or "") + (proc.stderr or "")
        return proc.returncode, out, time.time() - t0
    except subprocess.TimeoutExpired:
        return 124, "超时（超过 %d 秒）" % timeout, time.time() - t0


def _tail(text, n=20):
    lines = [ln.rstrip() for ln in (text or "").splitlines() if ln.strip()]
    return "\n".join(lines[-n:])


def _read_bytes(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return None


def _read_json(path, what="", output=""):
    """读 JSON；坏了包成 StepError，让调用方按 [i/5] FAIL 打印而不是裸 traceback。"""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as exc:
        raise StepError("%s 读取或解析失败：%s" % (what or path, exc), output)


def _dataset_exists(dataset_id):
    """冲突检查：返回冲突原因，空串表示可用（绝不覆盖已有数据集）。"""
    ds_dir = os.path.join(DATASETS_DIR, dataset_id)
    if os.path.exists(ds_dir):
        return "目录 data/datasets/%s 已存在" % dataset_id
    raw = _read_bytes(INDEX_PATH)
    if raw:
        try:
            ids = [d.get("id") for d in (json.loads(raw.decode("utf-8"))
                                         .get("datasets") or [])]
        except ValueError:
            ids = []
        if dataset_id in ids:
            return "索引 data/datasets/index.json 已有 id=%s" % dataset_id
    return ""


def _write_sample_csv(tmp_dir):
    """在系统临时目录写小样 CSV，返回文件路径。"""
    path = os.path.join(tmp_dir, "demo_p3_%s.csv" % uuid.uuid4().hex[:8])
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(SAMPLE_HEADERS)
        writer.writerows(SAMPLE_ROWS)
    return path


def _cleanup(dataset_id, index_backup):
    """删除演示数据集目录并恢复索引原字节。"""
    ds_dir = os.path.join(DATASETS_DIR, dataset_id)
    if os.path.exists(ds_dir):
        shutil.rmtree(ds_dir, ignore_errors=False)
    exists = os.path.exists(INDEX_PATH)
    if index_backup is None:
        if exists:
            os.remove(INDEX_PATH)
        # 原仓库没有索引文件时，顺带收回空的 datasets 目录
        try:
            if os.path.isdir(DATASETS_DIR) and not os.listdir(DATASETS_DIR):
                os.rmdir(DATASETS_DIR)
        except OSError:
            pass
    elif not exists or _read_bytes(INDEX_PATH) != index_backup:
        with open(INDEX_PATH, "wb") as f:
            f.write(index_backup)


# --------------------------------------------------------------------------
# 五步
# --------------------------------------------------------------------------
def step_sample(tmp_dir):
    path = _write_sample_csv(tmp_dir)
    return path, "小样 CSV（%d 行）→ %s" % (len(SAMPLE_ROWS), path)


def step_ingest(dataset_id, csv_path):
    argv = [sys.executable, "-m", "ingest", "--file", csv_path,
            "--dataset", dataset_id, "--name", SAMPLE_NAME,
            "--source", SAMPLE_SOURCE, "--auto"]
    code, out, sec = _run(argv)
    if code != 0:
        raise StepError("导入数据集 %s 失败（exit=%d）" % (dataset_id, code), out)
    path = os.path.join(DATASETS_DIR, dataset_id, "students.json")
    if not os.path.exists(path):
        raise StepError("导入命令返回 0，但没有落盘 %s" % path, out)
    payload = _read_json(path, "students.json", out)
    rows = len(payload.get("students") or {})
    if rows != len(SAMPLE_ROWS):
        raise StepError("导入后学生数 %d ≠ 小样行数 %d" % (rows, len(SAMPLE_ROWS)), out)
    return "导入数据集 %s → students.json（%d 人）" % (dataset_id, rows), sec


def step_corpus(dataset_id):
    argv = [sys.executable, "-m", "data.corpus", "--dataset", dataset_id]
    code, out, sec = _run(argv)
    if code != 0:
        raise StepError("按数据集重建语料失败（exit=%d）" % code, out)
    path = os.path.join(DATASETS_DIR, dataset_id, "corpus.json")
    if not os.path.exists(path):
        raise StepError("语料命令返回 0，但没有落盘 %s" % path, out)
    corpus = _read_json(path, "corpus.json", out)
    if (corpus.get("meta") or {}).get("dataset") != dataset_id:
        raise StepError("corpus.json 的 meta.dataset 不是 %s" % dataset_id, out)
    return len(corpus.get("docs") or []), sec


def step_qa(dataset_id):
    argv = [sys.executable, "-m", "data.qa_rag", "--dataset", dataset_id]
    code, out, sec = _run(argv)
    if code != 0:
        raise StepError("按数据集重建题库失败（exit=%d）" % code, out)
    path = os.path.join(DATASETS_DIR, dataset_id, "qa.json")
    if not os.path.exists(path):
        raise StepError("题库命令返回 0，但没有落盘 %s" % path, out)
    qa = _read_json(path, "qa.json", out)
    if (qa.get("meta") or {}).get("dataset") != dataset_id:
        raise StepError("qa.json 的 meta.dataset 不是 %s" % dataset_id, out)
    return len(qa.get("items") or []), sec


def _get_json(client, url, label):
    resp = client.get(url)
    if resp.status_code != 200:
        raise StepError("%s 返回 %d（不是 200）" % (label, resp.status_code))
    try:
        return resp.get_json()
    except Exception as exc:
        raise StepError("%s 返回的不是 JSON：%s" % (label, exc))


def _expect(cond, message):
    if not cond:
        raise StepError(message)


def step_pages(dataset_id, sids, doc_count, item_count):
    """用 Flask test client 校验三个页面 200 与 ?ds= 跟随（不启常驻服务）。"""
    from app import app
    client = app.test_client()
    q_ds = quote(dataset_id)
    ds_attr = 'const DS = "%s";' % dataset_id
    selected = 'value="%s" selected' % dataset_id

    # /corpus?ds= ：统计与下拉都跟随该数据集
    resp = client.get("/corpus?ds=%s" % q_ds)
    _expect(resp.status_code == 200, "/corpus?ds=%s 返回 %d" % (dataset_id, resp.status_code))
    html = resp.get_data(as_text=True)
    _expect(ds_attr in html, "/corpus 页没有跟随数据集（缺少 %s）" % ds_attr)
    _expect(selected in html, "/corpus 页的数据集下拉没有选中 %s" % dataset_id)
    _expect(SAMPLE_NAME in html, "/corpus 页没有出现数据集显示名「%s」" % SAMPLE_NAME)

    # /desk?ds= ：页面标记跟随，名单接口返回小样学号
    resp = client.get("/desk?ds=%s" % q_ds)
    _expect(resp.status_code == 200, "/desk?ds=%s 返回 %d" % (dataset_id, resp.status_code))
    html = resp.get_data(as_text=True)
    _expect(ds_attr in html, "/desk 页没有跟随数据集（缺少 %s）" % ds_attr)
    _expect(selected in html, "/desk 页的数据集下拉没有选中 %s" % dataset_id)
    _expect(SAMPLE_NAME in html, "/desk 页没有出现数据集显示名「%s」" % SAMPLE_NAME)
    desk = _get_json(client, "/api/desk?ds=%s&limit=50" % q_ds, "/api/desk?ds=%s" % dataset_id)
    got = {r.get("sid") for r in desk.get("rows") or []}
    missing = [s for s in sids if s not in got]
    _expect(not missing, "/api/desk?ds=%s 缺少小样学号：%s" % (dataset_id, missing))
    _expect(desk.get("total") == len(sids),
            "/api/desk?ds=%s total=%s，应为小样人数 %d"
            % (dataset_id, desk.get("total"), len(sids)))

    # /ask?ds= ：该页当前不消费 ?ds=（只取全局基线计数），这里只保证 200 可达
    resp = client.get("/ask?ds=%s" % q_ds)
    _expect(resp.status_code == 200, "/ask?ds=%s 返回 %d" % (dataset_id, resp.status_code))

    # /api/stats?ds= ：计数与已落盘的语料 / 题库对齐
    stats = _get_json(client, "/api/stats?ds=%s" % q_ds, "/api/stats?ds=%s" % dataset_id)
    _expect(stats.get("dataset") == dataset_id,
            "/api/stats?ds=%s 返回的 dataset=%r" % (dataset_id, stats.get("dataset")))
    _expect(stats.get("doc_count") == doc_count,
            "/api/stats doc_count=%s，语料文件为 %d" % (stats.get("doc_count"), doc_count))
    _expect(stats.get("item_count") == item_count,
            "/api/stats item_count=%s，题库文件为 %d" % (stats.get("item_count"), item_count))
    _expect(stats.get("students") == len(sids),
            "/api/stats students=%s，小样为 %d 人" % (stats.get("students"), len(sids)))
    return ("/corpus?ds= /desk?ds= 跟随并出现「%s」，/ask 200（暂不消费 ?ds=）；"
            "/api/desk 返回 %d 个小样学号；/api/stats 与落盘语料/题库一致"
            % (SAMPLE_NAME, len(sids)), 0.0)


# --------------------------------------------------------------------------
# 入口
# --------------------------------------------------------------------------
def _step_line(idx, total, text, sec, ok=True):
    print("[%d/%d] %s %s（%.2fs）"
          % (idx, total, "OK  " if ok else "FAIL", text, sec))


def _fail(idx, total, message, output):
    _step_line(idx, total, message, 0.0, ok=False)
    tail = _tail(output)
    if tail:
        print("     子进程输出末尾：")
        for ln in tail.splitlines():
            print("       | %s" % ln)


def _print_keep_hint(dataset_id):
    print("[KEEP] 已保留 data/datasets/%s/ 与 data/datasets/index.json 中的条目，现场可直接看：" % dataset_id)
    print("       先启动：python app.py")
    print("       语料页：http://127.0.0.1:8080/corpus?ds=%s" % dataset_id)
    print("       工作台：http://127.0.0.1:8080/desk?ds=%s" % dataset_id)
    print("       问答页：http://127.0.0.1:8080/ask（当前版本不消费 ?ds=，问答钉在全局基线）")
    print("       演示完清理：删除目录 data/datasets/%s/，再从 data/datasets/index.json 的 "
          "datasets 数组里删掉 id=%s 那条（保留 default 不变）" % (dataset_id, dataset_id))


def run(dataset_id, keep=False):
    """执行五步并返回退出码；清理放在 finally，失败也恢复现场。"""
    index_backup = _read_bytes(INDEX_PATH)
    success = False
    print("演示数据集：%s（%s）" % (dataset_id, "保留产物 --keep" if keep else "默认清理临时产物"))
    try:
        with tempfile.TemporaryDirectory(prefix="demo_p3_") as tmp_dir:
            # 1 小样 CSV
            try:
                csv_path, text = step_sample(tmp_dir)
            except Exception as exc:
                _fail(1, 5, "生成小样 CSV 失败：%s" % exc, "")
                return 1
            _step_line(1, 5, text, 0.0)

            # 2 导入数据集
            try:
                text, sec = step_ingest(dataset_id, csv_path)
            except StepError as exc:
                _fail(2, 5, str(exc), exc.output)
                return 1
            _step_line(2, 5, text, sec)

            # 3 按数据集重建语料
            try:
                doc_count, sec = step_corpus(dataset_id)
            except StepError as exc:
                _fail(3, 5, str(exc), exc.output)
                return 1
            _step_line(3, 5, "按数据集重建语料 → corpus.json（%d 条片段）" % doc_count, sec)

            # 4 按数据集重建题库
            try:
                item_count, sec = step_qa(dataset_id)
            except StepError as exc:
                _fail(4, 5, str(exc), exc.output)
                return 1
            _step_line(4, 5, "按数据集重建题库 → qa.json（%d 道题）" % item_count, sec)

            # 5 页面 200 与 ?ds= 跟随校验
            sids = [row[0] for row in SAMPLE_ROWS]
            try:
                text, sec = step_pages(dataset_id, sids, doc_count, item_count)
            except StepError as exc:
                _fail(5, 5, str(exc), exc.output)
                return 1
            except Exception as exc:
                _fail(5, 5, "页面校验异常：%s: %s" % (exc.__class__.__name__, exc), "")
                return 1
            _step_line(5, 5, text, sec)

        success = True
        if keep:
            _print_keep_hint(dataset_id)
            print("[OK] 演示完成：数据集 %s 已保留（%d 名学生 / %d 条片段 / %d 道题）"
                  % (dataset_id, len(SAMPLE_ROWS), doc_count, item_count))
        else:
            # 清理在 finally 里真正执行，这里不提前声称「已清理」（清理失败会另打 [ERR]）
            print("[OK] 演示完成：数据集 %s 跑通全链路（%d 名学生 / %d 条片段 / %d 道题）"
                  % (dataset_id, len(SAMPLE_ROWS), doc_count, item_count))
        return 0
    finally:
        # 失败时无论是否 --keep 都清理半成品；成功且 --keep 才保留
        if not (success and keep):
            try:
                _cleanup(dataset_id, index_backup)
                print("[CLEAN] 已删除 data/datasets/%s/ 并还原 data/datasets/index.json" % dataset_id)
            except Exception as exc:
                print("[ERR] 清理失败：%s（请手动删除 data/datasets/%s/ 并还原 index.json）"
                      % (exc, dataset_id))


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m tools.demo_p3",
        description="答辩演示：小样 CSV → 导入数据集 → 按数据集重建语料/题库 → 页面 ?ds= 跟随")
    ap.add_argument("--dataset", default=DEFAULT_DATASET,
                    help="数据集 id（默认 %s；不能与已有数据集目录或索引条目重名）" % DEFAULT_DATASET)
    ap.add_argument("--keep", action="store_true",
                    help="成功后保留数据集与索引条目（供现场开页面；失败时仍清理）")
    args = ap.parse_args(argv)

    dataset_id = (args.dataset or "").strip()
    if not dataset_id or not DATASET_ID_RE.match(dataset_id):
        print("[ERR] 数据集 id 不合法：%r（只允许字母数字开头，后接字母数字 / _ / -）"
              % args.dataset)
        return 2
    conflict = _dataset_exists(dataset_id)
    if conflict:
        print("[ERR] 数据集 id 冲突：%s，不覆盖已有数据集（退出码 2）" % conflict)
        return 2
    return run(dataset_id, keep=args.keep)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    raise SystemExit(main())
