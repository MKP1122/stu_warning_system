# -*- coding: utf-8 -*-
"""
把《学生学业预警数据集（4424 名学生·真实数据）.xlsx》导入本项目
================================================================

用法：
    python tools/import_students_xlsx.py
    python tools/import_students_xlsx.py --xlsx "D:\\...\\xxx.xlsx" --out data/students_real.json

输入：Excel 第 1 张表《学生学业预警主表》+ 第 2 张表《原始数据（英文原字段）》
      （两张表按行一一对应，脚本会先校验行对齐）
输出：data/students_real.json —— 本项目唯一的学生数据源，由 data/students.py 读取。

依赖：pandas + openpyxl（仅导入时需要；Web 运行只读 JSON，不需要这两个包）。

字段映射（缺什么补什么，补法与理由都写进导出文件的 meta.mapping）
    学号            → sid（主键）
    专业/性别/年龄   → major / gender / age（原样保留）
    两学期平均分     → gpa = 平均分 / 5（0~20 分制 → 4.0 制，10 分及格 ↔ 2.0）
    二学期未通过门数 → failed_courses（最近学期挂科门数，对应「当前学期风险」）
    学期平均分+挂科门数 → courses（当学期课程明细；原表无课程级成绩，按均分与挂科数还原）
    课程学分表       → failed_credits（挂科学分；原表无学分，用课程目录的学分求和）
    二学期通过率+未参加考核占比 → absence_rate（原表无考勤，用两个过程信号合成，见下）
    两学期平均分对比 → trend（二学期均分比一学期低 0.5 分以上记 declining）
    预警等级/原因    → dataset_level / dataset_reason（数据集自带标注，仅作对照，不参与推理）
    最终学业结果     → outcome（事后标签，仅作校验，不参与推理）

缺数据补法（用户允许「缺的自己编」），全部确定性生成、同输入必得同输出：
    • 姓名：源数据已匿名化、不含真实姓名 → 按学号确定性生成脱敏化名（meta 里标注 generated）
    • 课程明细：按专业课程目录 + 学期均分 + 挂科门数还原，保证「挂科门数」与明细条数一致
    • 课程学分：课程目录里固定（专业核心课 6 学分，其余 3~4 学分），用于汇总 failed_credits
    • 缺勤率：源数据无考勤 → 0.6×(1−二学期通过率) + 0.4×未参加考核门数占比，截断到 [0, 0.95]
"""
import argparse
import hashlib
import json
import os
import statistics
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_XLSX = r"D:\Genshin Impact\学生学业预警数据集（4424名学生·真实数据）.xlsx"
DEFAULT_OUT = os.path.join(ROOT, "data", "students_real.json")
DEFAULT_PROFILE_OUT = os.path.join(ROOT, "data", "profile_subset.json")

# --------------------------------------------------------------------------
# 1. 专业 → 课程目录（课程名, 学分）
# --------------------------------------------------------------------------
COURSE_CATALOG = {
    "护理学": [("人体解剖学", 6), ("生理学", 6), ("基础护理学", 4), ("内科护理学", 4),
             ("外科护理学", 4), ("药理学", 4), ("健康评估", 3)],
    "管理学": [("管理学原理", 4), ("微观经济学", 4), ("会计学基础", 4), ("市场营销", 3),
             ("组织行为学", 3), ("商务统计学", 4), ("财务管理", 6)],
    "社会工作": [("社会学概论", 4), ("社会工作导论", 4), ("社会心理学", 3), ("个案工作", 3),
              ("社会政策", 4), ("社会调查方法", 4)],
    "兽医护理": [("动物解剖学", 6), ("动物生理学", 6), ("兽医微生物学", 4), ("动物病理学", 4),
              ("兽医药理学", 4), ("临床护理技术", 4)],
    "新闻与传播": [("新闻学概论", 4), ("传播学原理", 4), ("新闻采访与写作", 6), ("媒介伦理", 3),
               ("新媒体运营", 3), ("摄影基础", 3)],
    "管理学（夜校）": [("管理学原理", 4), ("经济学基础", 4), ("会计学基础", 4), ("人力资源管理", 3),
                  ("运营管理", 3), ("商务统计学", 4)],
    "广告与营销管理": [("市场营销学", 4), ("广告学概论", 6), ("消费者行为学", 3), ("品牌管理", 3),
                  ("市场调研", 4), ("数字营销", 3)],
    "旅游": [("旅游学概论", 4), ("旅游经济学", 4), ("酒店管理", 4), ("导游业务", 3),
           ("旅游规划", 6), ("旅游市场营销", 3)],
    "传播设计": [("设计基础", 6), ("平面构成", 3), ("视觉传达", 4), ("数字媒体设计", 4),
             ("排版与印刷", 3), ("交互设计", 4)],
    "动画与多媒体设计": [("动画原理", 4), ("三维建模", 6), ("数字图像处理", 4), ("影视后期", 4),
                   ("交互设计", 4), ("角色设计", 3)],
    "社会服务（夜校）": [("社会学概论", 4), ("社会服务管理", 4), ("社区工作", 3), ("社会政策", 3),
                   ("心理辅导", 3), ("社会调查方法", 4)],
    "农学": [("植物学", 6), ("土壤学", 4), ("作物栽培学", 6), ("植物保护", 4),
           ("农业生态学", 4), ("遗传学", 4)],
    "基础教育": [("教育学原理", 4), ("心理学基础", 4), ("课程与教学论", 6), ("教育心理学", 4),
             ("班级管理", 3), ("教育研究方法", 3)],
    "信息工程": [("程序设计", 6), ("数据结构", 6), ("计算机网络", 4), ("操作系统", 4),
             ("数据库原理", 4), ("数字电路", 4)],
    "马术研究": [("马匹解剖生理", 6), ("马术基础", 4), ("马匹营养学", 4), ("马房管理", 3),
             ("骑术训练", 4), ("马匹疾病防治", 4)],
    "口腔卫生": [("口腔解剖生理学", 6), ("口腔预防医学", 4), ("口腔内科学", 4), ("口腔外科学", 4),
             ("口腔材料学", 3), ("临床口腔护理", 4)],
    "生物燃料生产技术": [("生物化学", 6), ("微生物学", 6), ("发酵工程", 4), ("生物质转化技术", 4),
                   ("化工原理", 4), ("生物燃料工艺", 4)],
}

# --------------------------------------------------------------------------
# 2. 脱敏化名池（源数据不含姓名；按学号确定性生成，避免"同名同姓"到处撞）
# --------------------------------------------------------------------------
SURNAMES = list("王李张刘陈杨黄赵吴周徐孙马朱胡郭何高林罗郑梁谢宋唐许韩冯邓曹彭曾肖田董袁潘"
                "于蒋蔡余杜叶程苏魏吕丁任沈姚卢姜崔钟谭陆汪范金石廖贾夏韦付方白邹孟熊秦邱江尹")
GIVEN = ["子涵", "雨泽", "浩然", "欣怡", "梓萱", "宇轩", "思远", "佳琪", "俊杰", "诗涵",
         "明轩", "一诺", "晨曦", "嘉豪", "若曦", "天佑", "梦洁", "博文", "静怡", "昊然",
         "文博", "雪莹", "泽宇", "雅静", "鑫磊", "婉婷", "志强", "丽娜", "建国", "海燕",
         "书瑶", "承恩", "清扬", "沐辰", "芷若", "星河", "念慈", "亦凡", "知远", "南乔"]


def stable_int(*parts):
    """与进程无关的稳定哈希（不能用 Python 的 hash，它带随机盐）。"""
    raw = "|".join(str(p) for p in parts).encode("utf-8")
    return int(hashlib.md5(raw).hexdigest()[:12], 16)


def make_name(sid):
    n = stable_int("name", sid)
    return SURNAMES[n % len(SURNAMES)] + GIVEN[(n // 97) % len(GIVEN)]


# --------------------------------------------------------------------------
# 2b. 画像子集（RAG 语料层用）：抽样 + 哈希脱敏
# --------------------------------------------------------------------------
#: 画像脱敏盐：换盐即换一套假学号，salt 写进 meta 便于复核
PROFILE_SALT = "sws-portrait-v1"

#: 画像卡保留的字段。前 5 项是方案里点名的口径（GPA / 挂科门数 / 缺勤率 /
#: 已修课程 / 等级）；failed_credits 与 trend 是规则引擎判级的**必要输入**
#: （橙级要看挂科学分、黄蓝级要看趋势），不带上它们「等级」就无法由规则复算，
#: 反事实扰动也无从判定。两者都是计数 / 枚举，不含个人信息。
#:
#: sem1_avg / sem2_avg / avg_drop 是 trend 的**证据**：等级条款写的是「学期均分
#: 下滑超过 0.5 分」，若画像只给一个 declining 布尔值，模型无法从片段复算这条
#: 分支（要么编造幅度，要么拒答），C 类「为什么判黄色」就变成不可复算。带上
#: 两学期均分与差值，条款、画像、gold 三处才对得上。三者都是聚合分数，不含
#: 个人信息，也不会暴露单科成绩。
PROFILE_KEYS = ("gpa", "failed_courses", "failed_credits", "absence_rate",
                "trend", "sem1_avg", "sem2_avg", "avg_drop", "courses", "level")


def hash_sid(sid, salt=PROFILE_SALT):
    """学号 → 不可逆短哈希（保留可追溯的稳定映射，但无法反推原学号）。"""
    raw = ("%s|%s" % (salt, sid)).encode("utf-8")
    return "P-" + hashlib.sha256(raw).hexdigest()[:10]


def _rule_level(record):
    """用项目规则引擎判级（唯一口径），不引入第二套阈值。"""
    import os as _os
    import sys as _sys
    root = _os.path.dirname(os.path.dirname(_os.path.abspath(__file__)))
    if root not in _sys.path:
        _sys.path.insert(0, root)
    from resolution_engine import classify_profile
    return classify_profile(record)


def build_profile(record):
    """一条真实学生记录 → 一张脱敏画像卡（字段见 PROFILE_KEYS）。"""
    level = _rule_level(record)
    courses = dict(record.get("courses") or {})
    sem1 = record.get("sem1_avg")
    sem2 = record.get("sem2_avg")
    card = {
        "sid": hash_sid(record["sid"]),
        "gpa": round(float(record["gpa"]), 2),
        "failed_courses": int(record["failed_courses"]),
        "failed_credits": int(record.get("failed_credits", 0)),
        "absence_rate": round(float(record["absence_rate"]), 3),
        "trend": record.get("trend", "stable"),
        "courses": courses,
        "level": level,
    }
    # 两学期均分与差值：trend 的证据，让「下滑超过 0.5 分」可由片段复算
    if sem1 is not None and sem2 is not None:
        card["sem1_avg"] = round(float(sem1), 2)
        card["sem2_avg"] = round(float(sem2), 2)
        card["avg_drop"] = round(float(sem1) - float(sem2), 2)
        # 与 trend 定义（低于 0.5 分以上才记 declining）保持一致的硬校验
        expect = "declining" if card["avg_drop"] > 0.5 else "stable"
        if card["trend"] != expect:
            raise ValueError(
                "画像 %s 的 trend 与均分差值不一致：trend=%s 但 sem1=%.2f sem2=%.2f 差 %.2f"
                % (card["sid"], card["trend"], card["sem1_avg"], card["sem2_avg"],
                   card["avg_drop"]))
    return card


def sample_profiles(students, n=200, seed=7):
    """按规则等级分层抽样 n 张画像卡（每档均分，档内按稳定哈希取点）。

    分层而不是整体随机：五档都要有足够样本，A 类画像题、C 类判定题、F 类
    反事实题才能按档均衡；档内用 `stable_int(seed, sid)` 排序取前 k 个，
    同 seed 在任何机器上得到同一批学生。某档不足时把余量摊给其它档。
    """
    from collections import defaultdict

    by_level = defaultdict(list)
    for sid, rec in students.items():
        by_level[_rule_level(rec)].append(sid)

    levels = ("RED", "ORANGE", "YELLOW", "BLUE", "NORMAL")
    picked, quotas = [], {}
    per = n // len(levels)
    extra = n - per * len(levels)
    for i, lv in enumerate(levels):
        quotas[lv] = per + (1 if i < extra else 0)

    for lv in levels:
        rows = sorted(by_level.get(lv, []), key=lambda s: (stable_int("profile", seed, s), s))
        picked.extend((lv, sid) for sid in rows[:quotas[lv]])

    # 兜底：某些档样本不足时，从剩余学生里按稳定顺序补到 n
    if len(picked) < n:
        chosen = {sid for _lv, sid in picked}
        rest = sorted((sid for sid in students if sid not in chosen),
                      key=lambda s: (stable_int("profile", seed, s), s))
        for sid in rest[:n - len(picked)]:
            picked.append((_rule_level(students[sid]), sid))
    return [build_profile(students[sid]) for _lv, sid in picked[:n]]


def write_profile_subset(students, out, n=200, seed=7):
    """写 data/profile_subset.json：只报聚合指标的学生画像子集。"""
    profiles = sample_profiles(students, n=n, seed=seed)
    levels = Counter(p["level"] for p in profiles)
    payload = {
        "meta": {
            "purpose": "RAG 语料层的画像卡来源（查询 / 判定 / 反事实题的实体层）",
            "source": "data/students_real.json（源自 UCI #697，4424 名真实学生）",
            "rows": len(profiles),
            "sample": {"n": n, "seed": seed, "method": "按规则等级分层，档内稳定哈希取点"},
            "salt": PROFILE_SALT,
            "id_format": "P-<sha256(salt|学号)[:10]>",
            "fields": list(PROFILE_KEYS),
            "level_engine": "resolution_engine.classify_profile（与三种推理方法同一口径）",
            "level_distribution": {lv: levels.get(lv, 0) for lv in
                                   ("RED", "ORANGE", "YELLOW", "BLUE", "NORMAL")},
            "dropped": ["name", "gender", "age", "major", "study_mode", "fees_paid",
                        "admission_grade", "sem1_pass_rate", "sem2_pass_rate",
                        "dataset_level*",
                        "dataset_reason", "outcome", "failed_courses_total"],
            "notes": [
                "只保留判级必需的连续 / 枚举字段，姓名、专业、年龄等可识别信息一律不落盘。",
                "failed_credits 与 trend 是规则引擎判级的必要输入（橙级看学分、黄蓝级看趋势），带上它们等级才可复算。",
                "sem1_avg / sem2_avg / avg_drop 是 trend 的证据：等级条款写「学期均分下滑超过 0.5 分」，"
                "只给布尔值则模型无法从片段复算该分支。",
                "其余 4224 名学生不入语料，仅用于评测「库外实体应被拒答」。",
            ],
        },
        "profiles": profiles,
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1, sort_keys=True)
    print("画像子集已写入 %s（%d 张，seed=%d）" % (out, len(profiles), seed))
    print("画像等级分布：" + " ".join("%s=%d" % (lv, levels.get(lv, 0))
                                for lv in ("RED", "ORANGE", "YELLOW", "BLUE", "NORMAL")))
    return payload


def load_students_json(path):
    """xlsx 不在本机时的等价入口：直接读已导入的 data/students_real.json。"""
    with open(path, encoding="utf-8") as f:
        return json.load(f)["students"]


# --------------------------------------------------------------------------
# 3. 从一行原始数据生成项目字段
# --------------------------------------------------------------------------
def build_record(row, raw):
    sid = str(row["学号"]).strip()
    major = str(row["专业"]).strip()
    sem1_enr = int(row["一学期选课数"])
    sem1_apr = int(row["一学期通过门数"])
    sem1_avg = float(row["一学期平均分"])
    sem1_rate = float(row["一学期通过率"])
    sem2_enr = int(row["二学期选课数"])
    sem2_apr = int(row["二学期通过门数"])
    sem2_avg = float(row["二学期平均分"])
    sem2_rate = float(row["二学期通过率"])
    total_avg = float(row["两学期平均分"])
    failed_total = int(row["未通过门数合计"])

    # --- 过程信号：未参加考核占比（原始表有，主表没有）---
    enr_all = int(raw["Curricular units 1st sem (enrolled)"]) + int(raw["Curricular units 2nd sem (enrolled)"])
    noev_all = int(raw["Curricular units 1st sem (without evaluations)"]) + int(raw["Curricular units 2nd sem (without evaluations)"])
    no_eval_rate = (noev_all / enr_all) if enr_all > 0 else 0.0

    # --- 项目字段 ---
    gpa = round(total_avg / 5.0, 2)                      # 0~20 → 0~4.0
    failed_courses = max(0, sem2_enr - sem2_apr)         # 最近学期挂科门数
    trend = "declining" if sem2_avg < sem1_avg - 0.5 else "stable"
    absence_rate = min(0.95, max(0.0, 0.6 * (1.0 - sem2_rate) + 0.4 * no_eval_rate))
    absence_rate = round(absence_rate, 3)

    # --- 课程明细（当学期）：先按二学期选课数，没选课就退回一学期 ---
    shown_enr = sem2_enr if sem2_enr > 0 else sem1_enr
    shown_avg = sem2_avg if sem2_enr > 0 else sem1_avg
    n_courses = min(max(shown_enr, failed_courses), 12)
    catalog = COURSE_CATALOG.get(major) or [("专业基础课", 4), ("专业核心课", 6)]
    courses = {}
    failed_credits = 0
    if n_courses > 0:
        # 哪些课挂：确定性抽取，数量严格等于 failed_courses
        order = sorted(range(n_courses), key=lambda i: stable_int("fail", sid, i))
        fail_idx = set(order[:min(failed_courses, n_courses)])
        base = shown_avg * 5.0                            # 0~20 → 0~100
        for i in range(n_courses):
            name, credit = catalog[i % len(catalog)]
            if i >= len(catalog):
                name = "%s（补考重修）" % name
            if i in fail_idx:
                score = int(min(58, max(5, base * 0.55 + (stable_int("sc", sid, i) % 13) - 6)))
                failed_credits += credit
            else:
                score = int(min(100, max(60, base + (stable_int("sp", sid, i) % 17) - 8)))
            courses[name] = score

    return {
        "sid": sid,
        "name": make_name(sid),
        "major": major,
        "gender": str(row["性别"]),
        "age": int(row["年龄"]),
        "study_mode": str(row["就读形式"]),
        "fees_paid": str(row["学费是否缴清"]),
        "admission_grade": round(float(row["入学成绩"]), 1),
        "gpa": gpa,
        "failed_courses": failed_courses,
        "failed_credits": failed_credits,
        "absence_rate": absence_rate,
        "trend": trend,
        "courses": courses,
        # --- 数据集原始口径（只展示、不参与推理）---
        "sem1_avg": round(sem1_avg, 2),
        "sem2_avg": round(sem2_avg, 2),
        "sem1_pass_rate": round(sem1_rate, 4),
        "sem2_pass_rate": round(sem2_rate, 4),
        "failed_courses_total": failed_total,
        # total_avg / no_eval_rate 只用于推导 gpa / absence_rate，是中间量，
        # 不作为学生字段写出（零消费字段，见 data/students.py 字段清单）。
        "dataset_level": LEVEL_MAP[str(row["预警等级"]).strip()],
        "dataset_level_raw": str(row["预警等级"]).strip(),
        "dataset_reason": str(row["预警原因"]).strip(),
        "outcome": str(row["最终学业结果"]).strip(),
    }


LEVEL_MAP = {
    "一级预警（红）": "RED",
    "二级预警（橙）": "ORANGE",
    "三级预警（黄）": "YELLOW",
    "四级预警（蓝）": "BLUE",
    "正常": "NORMAL",
}


def _read_xlsx(path):
    """读 Excel 两张表并逐行对齐，返回 {sid: record}。"""
    import pandas as pd

    main_df = pd.read_excel(path, sheet_name=0)
    raw_df = pd.read_excel(path, sheet_name=1)
    if len(main_df) != len(raw_df):
        raise SystemExit("两张表行数不一致：%d vs %d" % (len(main_df), len(raw_df)))
    # 行对齐校验：主表「一学期选课数」必须等于原表 enrolled
    enr1 = main_df["一学期选课数"].to_numpy()
    raw1 = raw_df["Curricular units 1st sem (enrolled)"].to_numpy()
    if not (enr1 == raw1).all():
        raise SystemExit("两张表行顺序不对齐，无法合并")

    students = {}
    for i in range(len(main_df)):
        rec = build_record(main_df.iloc[i], raw_df.iloc[i])
        students[rec["sid"]] = rec
    return students


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default=DEFAULT_XLSX)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--from-json", default=DEFAULT_OUT,
                    help="xlsx 不在本机时，从已导入的 students_real.json 读学生")
    ap.add_argument("--sample", type=int, default=0,
                    help="另出一份脱敏画像子集（0 = 不出），例如 --sample 200")
    ap.add_argument("--seed", type=int, default=7, help="画像抽样种子")
    ap.add_argument("--profile-out", default=DEFAULT_PROFILE_OUT)
    ap.add_argument("--force-json", action="store_true",
                    help="即使 Excel 存在也从 JSON 读（调试用）")
    args = ap.parse_args()

    use_xlsx = os.path.exists(args.xlsx) and not args.force_json
    if use_xlsx:
        students = _read_xlsx(args.xlsx)
        _write_payload(students, args)
    else:
        # 没有原始 Excel：口径完全一致地复用已导入的 JSON（字段相同）
        if not os.path.exists(args.from_json):
            raise SystemExit("既没有 --xlsx（%s），也没有 %s" % (args.xlsx, args.from_json))
        students = load_students_json(args.from_json)
        print("未找到原始 Excel，改用已导入的 %s（%d 名）" % (args.from_json, len(students)))

    if args.sample:
        write_profile_subset(students, args.profile_out, n=args.sample, seed=args.seed)


def _write_payload(students, args):
    """把学生字典落成 data/students_real.json（与旧行为逐位一致）。"""
    levels = Counter(r["dataset_level"] for r in students.values())
    outcomes = Counter(r["outcome"] for r in students.values())
    majors = Counter(r["major"] for r in students.values())
    failed_c = [r["failed_courses"] for r in students.values()]
    gpas = [r["gpa"] for r in students.values()]

    meta = {
        "dataset": "Predict Students' Dropout and Academic Success（UCI #697）",
        "provider": "UCI Machine Learning Repository",
        "source_url": "https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success",
        "license": "CC BY 4.0",
        "population": "葡萄牙 Portalegre 理工学院 2015-2020 级本科生",
        "rows": len(students),
        "majors": len(majors),
        "level_distribution": {k: levels[k] for k in ["RED", "ORANGE", "YELLOW", "BLUE", "NORMAL"]},
        "outcome_distribution": dict(outcomes),
        "course_stats": {
            "failed_mean": round(statistics.mean(failed_c), 2),
            "gpa_mean": round(statistics.mean(gpas), 2),
        },
        "mapping": [
            ["学号", "sid", "原样，主键（源数据已匿名化）"],
            ["两学期平均分", "gpa", "÷5 换算到 4.0 制（0~20 分制，10 分及格 ↔ 2.0）"],
            ["二学期未通过门数", "failed_courses", "最近学期挂科门数；另存两学期合计 failed_courses_total"],
            ["—（按目录还原）", "failed_credits", "课程目录学分求和；原表无学分字段"],
            ["二学期通过率 + 未参加考核占比", "absence_rate",
             "0.6×(1−二学期通过率)+0.4×未参加考核占比；原表无考勤字段"],
            ["一/二学期平均分对比", "trend", "二学期均分比一学期低 0.5 分以上即 declining"],
            ["—（按目录还原）", "courses", "按专业课程目录 + 学期均分 + 挂科门数还原课程明细"],
            ["—（生成）", "name", "源数据不含姓名，按学号确定性生成脱敏化名"],
            ["预警等级", "dataset_level", "数据集自带标注，仅作口径对照，不参与推理"],
            ["最终学业结果", "outcome", "事后标签，仅作校验，不参与推理"],
        ],
        "notes": [
            "姓名、课程明细、学分、缺勤率在原数据集中不存在，按上表口径确定性补齐；同输入必得同输出。",
            "预警等级由原表规则（通过率 / 学期平均分 / 欠费）判定，与本项目规则（挂科门数 / 绩点 / 缺勤 / 趋势）口径不同，两者对照见 /dataset 页。",
            "最终学业结果（辍学/仍在读/已毕业）是事后标签，绝不作为推理输入。",
        ],
        "generated_from": os.path.basename(args.xlsx),
    }

    payload = {"meta": meta, "students": students}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))

    print("已写入 %s" % args.out)
    print("学生 %d 名 | 专业 %d 个 | 文件 %.2f MB"
          % (len(students), len(majors), os.path.getsize(args.out) / 1024 / 1024))
    print("数据集标注分布：", dict(meta["level_distribution"]))
    print("挂科门数均值 %.2f | 绩点均值 %.2f | 辍学 %d"
          % (meta["course_stats"]["failed_mean"], meta["course_stats"]["gpa_mean"],
             outcomes.get("辍学", 0)))


if __name__ == "__main__":
    main()
