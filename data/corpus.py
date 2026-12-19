# -*- coding: utf-8 -*-
"""
==========================================================================
语料层：把「规则 / 培养方案 / 画像 / 案例」编成可检索的片段库
==========================================================================
本模块只做一件事：**生成并校验** `data/corpus.json`。
它不参与检索、不打分、不调模型；后续步骤（BM25 / 双塔 / 重排 / 门 / 校验）
都从 `load_corpus()` 拿同一份片段，避免各步骤各写一套数据。

片段口径（与 readme 第五节一致）
--------------------------------
    {doc_id, type, lang, title, text, fields, triples,
     topic, noise, conflict_with, version, aliases, split}

  type         rule | program | profile | case | noise
  lang         zh | en | mix（教务文档真实的中英混排：数据结构 / Data Structures / DS）
  fields       结构化字段，供后续「字段完备度」等特征直接读，不需要再解析正文
  triples      该片段能支撑的三元组（来自知识图谱口径），供多跳补链
  noise        是否为噪声卡（过期条例 / 同名课 / 经验帖 / 无关通知）
  conflict_with 噪声卡**必须**指向它冲突的那条干净片段；干净片段为 None
  version      current | 2019（2019 版是过期口径，只作干扰项）
  aliases      该片段可以被叫到的所有写法（中文 / 英文 / 缩写），供实体链接
  split        train | dev | test（doc 级划分，按文档而不是按题划分）

规模（方案第五节）
------------------
    规章卡 60 · 培养方案卡 45 · 画像卡 220（200 名学生 + 20 张汇总）· 案例卡 55
    噪声卡 140    ⇒ 干净 380 + 噪声 140，噪声比 140/380 = 0.368 ≈ 0.37

三处口径选择（不只写「怎么做」，也写「为什么」）
------------------------------------------------
1. **等级阈值卡为什么是 15 张而不是 5 张**：方案要求 doc 级划分（train/test
   的 doc_id 不许有交集），而「为什么判橙色」这类多跳题必须同时引用学生画像
   与等级阈值卡。若每级只有一张阈值卡，它落在哪个 split，该级的判定题就只能
   出现在那个 split，题集会被 split 绑死。真实教务语料里同一阈值本来就出现在
   《校级条例》《学院实施细则》《学生手册》三份文件里，因此每级写 3 张（三份
   来源各一张）并把它们分别固定到 train / dev / test —— 这样每个 split 都凑得
   齐五级阈值，题集可以按学生自由划分，同时 train/test 的 doc_id 仍然零交集。
   三份来源的文字不同、阈值相同，这一点在 meta 里显式记下。
2. **画像卡不写「等级」**：等级是规则引擎推出来的结论。画像卡只写绩点 / 挂科
   门数 / 挂科学分 / 缺勤率 / 两学期均分及其差值 / 趋势 / 已修课程这些可观测量，
   等级只出现在 `data/profile_subset.json`（标准答案）与案例卡（判级理由）里。
   否则 C 类「为什么判 X」退化成单片段查表，多跳就没有意义了。
   两学期均分必须写进正文：等级条款写的是「学期均分下滑超过 0.5 分」，只给
   `trend` 布尔值的话，模型从片段里复算不出这条分支，只能编造幅度或拒答。
3. **实号不进语料**：画像一律用 `P-<sha256(salt|学号)[:10]>`，姓名 / 专业 /
   年龄 / 结局等字段不落盘。

用法
----
    python -m data.corpus            # 重新生成 data/corpus.json
    python -m data.corpus --check    # 只校验：数量、噪声、别名、划分、可复现
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from rules import engine as rule_engine  # noqa: E402

CORPUS_PATH = os.path.join(HERE, "corpus.json")
PROFILE_PATH = os.path.join(HERE, "profile_subset.json")
TERMS_PATH = os.path.join(HERE, "langpacks", "zh_en.tsv")
# 与 web/store.py、ingest/writer.py 同一目标：<项目根>/data/datasets（HERE 已是 data/）
DATASETS_DIR = os.path.join(os.path.dirname(HERE), "data", "datasets")


def dataset_paths(dataset_id):
    """某数据集的三份产物路径：(corpus, qa, students)。"""
    base = os.path.join(DATASETS_DIR, dataset_id)
    return (os.path.join(base, "corpus.json"), os.path.join(base, "qa.json"),
            os.path.join(base, "students.json"))


def mask_sid(dataset_id, sid):
    """学号脱敏：同一数据集重跑得到同一批 P- 号，跨数据集不可对照。"""
    raw = ("%s|%s" % (dataset_id, sid)).encode("utf-8")
    return "P-" + hashlib.sha256(raw).hexdigest()[:10]


def load_dataset_profiles(dataset_id):
    """把 data/datasets/<id>/students.json 投影成画像列表（与 profile_subset 同构）。

    判级要用的四项缺任何一项就跳过该生：语料里不能出现「按 0 兜底」的画像卡，
    否则语料正文与判级口径会各说各话。
    """
    _c, _q, students_path = dataset_paths(dataset_id)
    if not os.path.exists(students_path):
        raise RuntimeError("缺少 %s。先导入该数据集（/import 或 python -m ingest）。"
                           % students_path)
    with open(students_path, encoding="utf-8") as f:
        payload = json.load(f)
    raw = payload.get("students") or {}
    if isinstance(raw, list):                 # 也接受裸记录数组
        raw = {r.get("sid"): r for r in raw if r.get("sid")}

    profiles, skipped = [], 0
    for sid, s in sorted(raw.items()):
        if not sid or any(not isinstance(s.get(k), (int, float))
                          for k in ("gpa", "failed_courses", "absence_rate")):
            skipped += 1
            continue
        p = {
            "sid": mask_sid(dataset_id, sid),
            "gpa": float(s["gpa"]),
            "failed_courses": int(s["failed_courses"]),
            "failed_credits": int(s.get("failed_credits") or 0),
            "absence_rate": float(s["absence_rate"]),
            "trend": s.get("trend") or "stable",
            "courses": s.get("courses") if isinstance(s.get("courses"), dict) else {},
        }
        for k in ("sem1_avg", "sem2_avg"):    # 有就带上，趋势证据能写进正文
            if isinstance(s.get(k), (int, float)):
                p[k] = float(s[k])
        profiles.append(p)
    if skipped:
        print("[WARN] %d 名学生缺判级字段，未进语料" % skipped)
    return profiles

LEVELS = ("RED", "ORANGE", "YELLOW", "BLUE", "NORMAL")
LEVEL_CN = {"RED": "红色预警", "ORANGE": "橙色预警", "YELLOW": "黄色预警",
            "BLUE": "蓝色预警", "NORMAL": "正常"}
SPLITS = ("train", "dev", "test")
SPLIT_RATIO = (0.6, 0.15, 0.25)

#: 各类型目标数量（方案第五节的表格）
TYPE_TARGET = {"rule": 60, "program": 45, "profile": 220, "case": 55, "noise": 140}
#: 类型数量容差（验收口径：±10）
TYPE_TOLERANCE = 10
#: 噪声四类的配额，合计 140
NOISE_MIX = {"stale": 60, "same_course": 30, "experience": 25, "irrelevant": 25}

#: 培养方案口径的课程学分（原数据集不含学分字段，课程目录固定给出）
COURSE_CREDITS = {
    "高等数学": 6, "大学英语": 4, "程序设计": 6, "线性代数": 4,
    "离散数学": 4, "数据结构": 6, "算法分析": 4, "计算机组成": 4,
    "数据库原理": 4, "操作系统": 4, "编译原理": 4, "人工智能": 3,
    "机器学习": 3, "深度学习": 3,
}

#: 判级阈值取自规则集（rules/default.rules.json 的 params），
#: 这样换一套阈值重建语料时，条款正文与判级口径不会各说各话。
_PARAMS = (rule_engine.ruleset().get("params") or {})
GPA_LOW = _PARAMS.get("GPA_LOW", 2.5)
GPA_BELOW_AVG = _PARAMS.get("GPA_BELOW_AVG", 3.0)
ABSENT_HIGH = _PARAMS.get("ABSENT_HIGH", 0.20)
ABSENT_ANY = _PARAMS.get("ABSENT_ANY", 0.10)
FAIL_MANY = _PARAMS.get("FAIL_MANY", 2)
ORANGE_CREDITS = _PARAMS.get("ORANGE_CREDITS", 6)

#: 绩点阈值统一写成一位小数（3.0 而不是 3），与已落盘语料的正文保持一致；
#: 缺勤率仍走 %g（20 而不是 20.0），别混用
def _gpa(v):
    return "%.1f" % v


#: 五级判定条件（等级阈值卡的正文、C 类标准答案都从这里取，只有一处定义）
LEVEL_COND = {
    "RED": "一学期挂科门数 ≥ %d 门；或绩点 < %s 且缺勤率 > %g%%"
           % (FAIL_MANY, _gpa(GPA_LOW), ABSENT_HIGH * 100),
    "ORANGE": "挂科恰好 1 门且挂科学分 ≥ %d 学分（未达红色阈值）" % ORANGE_CREDITS,
    "YELLOW": "绩点 < %s 且缺勤率 > %g%%，或绩点 < %s 且学期均分下滑超过 0.5 分"
              % (_gpa(GPA_LOW), ABSENT_ANY * 100, _gpa(GPA_LOW)),
    "BLUE": "%s ≤ 绩点 < %s 且缺勤率 > %g%%，或 %s ≤ 绩点 < %s 且学期均分下滑超过 0.5 分"
            % (_gpa(GPA_LOW), _gpa(GPA_BELOW_AVG), ABSENT_ANY * 100,
               _gpa(GPA_LOW), _gpa(GPA_BELOW_AVG)),
    "NORMAL": "绩点 ≥ %s 且无挂科；或低于 %s 但缺勤率 ≤ %g%% 且学期均分未下滑"
              % (_gpa(GPA_BELOW_AVG), _gpa(GPA_BELOW_AVG), ABSENT_ANY * 100),
}
LEVEL_EN = {"RED": "Red Warning", "ORANGE": "Orange Warning",
            "YELLOW": "Yellow Warning", "BLUE": "Blue Warning",
            "NORMAL": "Normal Status"}

#: 术语表里的等级说法（「正常等级」而不只是「正常」，保证与 langpacks 对齐）
LEVEL_TERM = {"RED": "红色预警", "ORANGE": "橙色预警", "YELLOW": "黄色预警",
              "BLUE": "蓝色预警", "NORMAL": "正常等级"}

#: 等级阈值卡的三份来源：分别固定到 train / dev / test（详见模块头注释 1）
LEVEL_SOURCES = ("《学业预警管理办法》（校级条例）",
                 "《学院学业预警实施细则》",
                 "《学生手册》")
LEVEL_SOURCE_SPLIT = ("train", "dev", "test")

#: 其余 45 条规章卡（codes 前缀 rc/tw/ap/cl 都是两字母，便于日志辨认）
SIMPLE_RULES = [
    # ---------------- 重修缓考 12 ----------------
    ("RC01", "重修缓考", "重修报名时间",
     "每学期第 2 至第 3 周集中办理重修报名，逾期不予受理；报名后须在教务系统确认选课结果。"),
    ("RC02", "重修缓考", "重修次数上限",
     "同一门课程最多重修 2 次；第 3 次重修须经院教学委员会审批，并在审批表中说明原因。"),
    ("RC03", "重修缓考", "重修成绩记载",
     "重修成绩按 60 分及以上记为「重修通过」，如实记入成绩单，但不计入绩点排名。"),
    ("RC04", "重修缓考", "重修收费",
     "重修按每学分 120 元收取重修费，缴费完成后方可参加重修考核，退课不退费。"),
    ("RC05", "重修缓考", "重修冲突处理",
     "重修课程与首修课程时间冲突时，优先保证首修课程的出勤与考核，重修可申请免听不免考。"),
    ("RC06", "重修缓考", "免修不免考",
     "已取得同类课程学分的学生可申请免修，但须参加本课程期末考核，成绩另行记载。"),
    ("RC07", "重修缓考", "缓考申请条件",
     "因病、因公或家庭突发情况不能参加期末考核的，可申请缓考，须提供二级甲等以上医院证明或派出单位公函。"),
    ("RC08", "重修缓考", "缓考申请时限",
     "缓考须在考核前 3 个工作日提交申请及证明材料，考后补交不予受理。"),
    ("RC09", "重修缓考", "缓考成绩记载",
     "缓考成绩标注「缓考」，与正常期末成绩同等效用，缓考不及格按挂科计入。"),
    ("RC10", "重修缓考", "补考安排",
     "补考在下一学期第 2 周组织，具体时间与考场安排以教务处通知为准。"),
    ("RC11", "重修缓考", "补考资格",
     "期末考核成绩 50 至 59 分者可参加补考；低于 50 分者直接重修，不安排补考。"),
    ("RC12", "重修缓考", "清考",
     "毕业学期仍有挂科者可参加毕业前清考，清考仅限一次，清考成绩按 60 分记载。"),
    # ---------------- 退学警示 12 ----------------
    ("TW01", "退学警示", "退学警示触发条件",
     "连续两个学期被判红色预警的，给予退学警示；退学警示属于学业预警的最高处置。"),
    ("TW02", "退学警示", "累计挂科学分",
     "累计挂科学分达到 20 学分的，给予退学警示，不要求连续学期。"),
    ("TW03", "退学警示", "退学警示通知",
     "退学警示以书面形式送达学生本人，并抄送学业导师与家长；通知须载明触发条款与申诉途径。"),
    ("TW04", "退学警示", "送达时限",
     "退学警示通知须在等级评定完成后 10 个工作日内送达，签收记录留存备查。"),
    ("TW05", "退学警示", "试读期",
     "受到退学警示的学生进入为期一学期的试读期，试读期内不得转专业、不得申请辅修。"),
    ("TW06", "退学警示", "试读解除",
     "试读期内不再出现红色预警且绩点回升至 3.0 以上的，解除退学警示。"),
    ("TW07", "退学警示", "学业警告",
     "单学期红色预警但未连续的，给予学业警告，不进入退学警示程序。"),
    ("TW08", "退学警示", "学籍处理",
     "试读期满仍未达标者转入学籍处理程序，处理决定报校学生工作委员会审议。"),
    ("TW09", "退学警示", "休学处理",
     "休学期间不计入连续学期，复学后自复学学期起重新起算连续预警。"),
    ("TW10", "退学警示", "申诉暂缓",
     "退学警示在申诉期内暂缓执行，申诉结果维持原判的，自复核意见送达之日起执行。"),
    ("TW11", "退学警示", "记录范围",
     "退学警示记录不进入学籍档案，仅在校内学业台账留存，毕业时台账另行封存。"),
    ("TW12", "退学警示", "复学评估",
     "复学学生按复学后首个学期成绩重新评估预警等级，原等级不作为复评依据。"),
    # ---------------- 申诉 10 ----------------
    ("AP01", "申诉", "申诉时限",
     "自收到预警通知之日起 5 个工作日内提出申诉，逾期不再受理，但可说明不可归责于本人的理由。"),
    ("AP02", "申诉", "申诉受理部门",
     "申诉由学院教学秘书受理，报教务处备案；涉及退学警示的，由教务处直接受理。"),
    ("AP03", "申诉", "申诉材料",
     "申诉须提交书面申诉书、成绩单及支撑材料；材料不全的，受理部门一次性告知补正。"),
    ("AP04", "申诉", "复核小组组成",
     "复核小组由 3 名教师与 1 名教学秘书组成，与申诉人有直接利害关系的人员应当回避。"),
    ("AP05", "申诉", "复核时限",
     "复核小组应在受理后 15 个工作日内出具复核意见，情况复杂的可延长 5 个工作日；工作日以校历为准。"),
    ("AP06", "申诉", "结果告知",
     "复核结果以书面形式告知申诉人，并说明理由与依据条款；维持原判的须写明驳回理由。"),
    ("AP07", "申诉", "申诉期间义务",
     "申诉期间学生应正常参加课程学习与考核，申诉不构成缺勤或缓考的当然理由。"),
    ("AP08", "申诉", "二次申诉",
     "对复核结果仍有异议的，可向校学业申诉委员会申请二次申诉，二次申诉为最终裁决。"),
    ("AP09", "申诉", "虚假材料",
     "提供虚假申诉材料的，取消当次申诉资格，并计入学生诚信记录。"),
    ("AP10", "申诉", "申诉记录",
     "申诉与复核记录保存 4 年，涉及退学警示的保存至学生毕业后 4 年。"),
    # ---------------- 解除条件 11 ----------------
    ("CL01", "解除条件", "红色预警解除",
     "红色预警学生连续两个学期降为黄色及以下的，解除红色预警；解除后按新等级管理。"),
    ("CL02", "解除条件", "黄色蓝色解除",
     "黄色或蓝色预警学生一学期内绩点与缺勤指标回稳、且不再触发同级条件的，解除预警。"),
    ("CL03", "解除条件", "解除申请",
     "解除预警由学生本人书面申请，或由学院按学期评定结果统一办理解除手续。"),
    ("CL04", "解除条件", "观察期",
     "解除预警后进入一学期观察期，观察期内不重复评定同级预警，但纳入日常学业跟踪。"),
    ("CL05", "解除条件", "复发处理",
     "观察期内再次触发同级预警的，恢复原等级并将观察期延长一学期。"),
    ("CL06", "解除条件", "记录保留",
     "解除预警后原预警记录保留 2 年备查，超过期限的只保留等级与学期，不再保留明细。"),
    ("CL07", "解除条件", "提前解除",
     "因重大疾病康复、转专业衔接等特殊情形，可申请提前解除，须经院教学委员会三分之二以上同意。"),
    ("CL08", "解除条件", "奖学金资格",
     "处于预警观察期的学生不参与当学年奖学金评定；解除观察期后自下一学年起恢复资格。"),
    ("CL09", "解除条件", "评优资格",
     "预警未解除的学生不参与评优；已解除的按综合评定结果正常参评。"),
    ("CL10", "解除条件", "毕业学期",
     "毕业学期解除预警的，不影响毕业资格与学位授予，但须在毕业鉴定中说明预警经过。"),
    ("CL11", "解除条件", "档案归档",
     "解除预警的记录归入学生学业档案成册留存，档案留存期限不少于 5 年。"),
]

#: 正文里一次都没出现的术语，统一附注到《学生手册》那张等级卡上，
#: 既保证每个术语都有归属，又不额外新增片段（规章卡保持 60 张）。
GLOSSARY_DOC = "rule_lvl_normal_3"

#: 领域术语落到哪条规章卡（其余术语按正文包含关系自动定位，见 attach_terms）
TERM_DOC_HINTS = {
    "重修": "rule_rc01", "缓考": "rule_rc07", "补考": "rule_rc10",
    "免修": "rule_rc06", "清考": "rule_rc12", "试读": "rule_tw05",
    "退学警示": "rule_tw01", "学籍处理": "rule_tw08", "休学": "rule_tw09",
    "复学": "rule_tw12", "申诉": "rule_ap01", "复核": "rule_ap05",
    "申诉材料": "rule_ap03", "时限": "rule_ap01", "观察期": "rule_cl04",
    "解除预警": "rule_cl01", "奖学金": "rule_cl08", "评优": "rule_cl09",
    "毕业": "rule_cl10", "学位": "rule_cl10", "学籍档案": "rule_tw11",
    "档案留存": "rule_cl11", "转专业": "rule_cl07", "通知": "rule_tw03",
    "送达": "rule_tw04", "预警通知": "rule_tw03",
    "学业预警": "rule_lvl_red_1", "预警等级": "rule_lvl_red_1",
    "等级阈值": "rule_lvl_red_1", "红色预警": "rule_lvl_red_1",
    "橙色预警": "rule_lvl_orange_1", "黄色预警": "rule_lvl_yellow_1",
    "蓝色预警": "rule_lvl_blue_1", "正常等级": "rule_lvl_normal_1",
}


# --------------------------------------------------------------------------
# 0. 小工具
# --------------------------------------------------------------------------
def _stable_int(*parts):
    """与进程无关的稳定哈希（不能使用带随机盐的 hash()）。"""
    raw = "|".join(str(p) for p in parts).encode("utf-8")
    return int(hashlib.md5(raw).hexdigest()[:12], 16)


def norm(text):
    """别名归一化：去空白与常见标点、转小写，中文保持原样。"""
    keep = []
    for ch in str(text).strip().lower():
        if ch.isspace() or ch in "·・（）()《》【】[]，,。.:：;；、/-_":
            continue
        keep.append(ch)
    return "".join(keep)


def level_of(profile):
    """用项目规则引擎判级（唯一口径，不在这里复写阈值）。"""
    from resolution_engine import classify_profile
    return classify_profile(profile)


def _reason(profile, level):
    """给出「为什么是这一级」的判定链，顺序与 classify_profile 完全一致。

    数值一律保留到与画像卡正文相同的精度（均分两位、缺勤率一位），否则
    判定链里的「缺勤率 8%」在正文里是「7.5%」，片段就复算不出这句话。
    """
    gpa = profile["gpa"]
    ab = profile["absence_rate"]
    fc = profile["failed_courses"]
    fcr = profile.get("failed_credits", 0)
    declining = profile.get("trend") == "declining"
    orange = (fc == 1 and fcr >= ORANGE_CREDITS)
    if fc >= FAIL_MANY:
        return "挂科门数 %d ≥ %d" % (fc, FAIL_MANY)
    if gpa < GPA_LOW and ab > ABSENT_HIGH and not orange:
        return "绩点 %.2f < %g 且缺勤率 %.1f%% > %g%%" % (
            gpa, GPA_LOW, ab * 100, ABSENT_HIGH * 100)
    if orange:
        return "挂科 1 门且挂科学分 %d ≥ %d" % (fcr, ORANGE_CREDITS)
    if gpa < GPA_LOW and (ab > ABSENT_ANY or declining):
        return "绩点 %.2f < %g 且%s" % (
            gpa, GPA_LOW, "缺勤率 %.1f%% > %g%%" % (ab * 100, ABSENT_ANY * 100)
            if ab > ABSENT_ANY else _trend_clause(profile))
    if gpa < GPA_BELOW_AVG and (ab > ABSENT_ANY or declining):
        return "绩点 %.2f 低于 %s 且%s" % (
            gpa, _gpa(GPA_BELOW_AVG), "缺勤率 %.1f%% > %g%%" % (ab * 100, ABSENT_ANY * 100)
            if ab > ABSENT_ANY else _trend_clause(profile))
    return "绩点 %.2f、缺勤率 %.1f%%、无挂科，四项均未触发阈值" % (gpa, ab * 100)


def _trend_cn(trend):
    return "下滑" if trend == "declining" else "平稳"


#: 等级条款里「学期均分下滑」这条分支的阈值（分）。条款原文、画像卡、判定链
#: 三处都引用这一个常量，避免哪天改了条款忘了改别处。
TREND_DROP_THRESHOLD = 0.5


def _trend_pair(profile):
    """取两学期均分与差值；任一缺失返回 None（D 类构造档案没有这两个字段）。"""
    s1, s2 = profile.get("sem1_avg"), profile.get("sem2_avg")
    if not isinstance(s1, (int, float)) or not isinstance(s2, (int, float)):
        return None
    return float(s1), float(s2), round(float(s1) - float(s2), 2)


def _trend_evidence(profile):
    """画像卡 / 案例卡正文里的趋势表述：带真实均分与差值，可被规则复算。

    只写「下滑」而不给幅度，会让条款里的「超过 0.5 分」在片段中无从核对，
    模型只能编造或拒答。这里把证据直接写进正文，句式和判定链保持一致。
    """
    pair = _trend_pair(profile)
    if pair is None:
        return "学期均分趋势%s" % _trend_cn(profile.get("trend"))
    s1, s2, drop = pair
    if drop > TREND_DROP_THRESHOLD:
        tail = "下滑 %.2f 分（超过 %.1f 分阈值）" % (drop, TREND_DROP_THRESHOLD)
    elif drop > 0:
        tail = "下滑 %.2f 分（未超过 %.1f 分阈值）" % (drop, TREND_DROP_THRESHOLD)
    elif drop == 0:
        tail = "持平（变化 0.00 分）"
    else:
        tail = "上升 %.2f 分" % (-drop)
    return "一学期平均分 %.2f、二学期 %.2f（20 分制），学期均分%s" % (s1, s2, tail)


def _trend_clause(profile):
    """判定链里的趋势短语，与 _trend_evidence 同源，保证 gold 的数在片段里找得到。"""
    pair = _trend_pair(profile)
    if pair is None or pair[2] <= TREND_DROP_THRESHOLD:
        return "学期均分下滑超过 %.1f 分" % TREND_DROP_THRESHOLD
    s1, s2, drop = pair
    return ("学期均分由 %.2f 降至 %.2f，下滑 %.2f 分（超过 %.1f 分）"
            % (s1, s2, drop, TREND_DROP_THRESHOLD))


def reason_of(profile):
    """给定画像，返回 (等级, 判定链)。

    等级一律由 resolution_engine.classify_profile 给出，本模块不另立阈值；
    qa_rag 生成标准答案时直接用这个函数，保证「标准答案 = 规则引擎结论」。
    """
    level = level_of(profile)
    return level, _reason(profile, level)


# --------------------------------------------------------------------------
# 1. 输入：术语表 / 画像子集 / 知识图谱三元组
# --------------------------------------------------------------------------
def load_terms(path=None):
    """读 4 列 TSV：中文 / 英文 / 缩写 / 主题。"""
    path = path or TERMS_PATH
    terms = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            cols = line.split("\t")
            if len(cols) != 4:
                raise ValueError("%s 第 %d 行不是 4 列：%r" % (path, lineno, line))
            terms.append({"zh": cols[0].strip(), "en": cols[1].strip(),
                          "abbr": cols[2].strip(), "topic": cols[3].strip()})
    return terms


def load_profiles(path=None):
    """读画像子集，返回 (meta, profiles)。"""
    path = path or PROFILE_PATH
    if not os.path.exists(path):
        raise RuntimeError("缺少 %s（内置画像子集，需随仓库保留）" % path)
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    return payload["meta"], payload["profiles"]


def load_kg_pairs():
    """把 data/kg.py 的关系摊平成三元组，供培养方案卡复用（不另造关系）。"""
    from data.kg import (COURSE_PREREQUISITES, TEACHERS, MAJORS,
                         KNOWLEDGE_POINTS)
    pairs = []
    for course, prereqs in COURSE_PREREQUISITES.items():
        for p in prereqs:
            pairs.append((course, "先修", p))
    for teacher, courses in TEACHERS.items():
        for c in courses:
            pairs.append((teacher, "授课", c))
            pairs.append((c, "授课教师", teacher))
    for major, courses in MAJORS.items():
        for c in courses:
            pairs.append((major, "开设", c))
            pairs.append((c, "所属专业", major))
    for course, points in KNOWLEDGE_POINTS.items():
        for point in points:
            pairs.append((course, "包含知识点", point))
            pairs.append((point, "属于课程", course))
    return pairs


# --------------------------------------------------------------------------
# 2. 规章卡（60 = 5 级 × 3 来源 + 45 条细则）
# --------------------------------------------------------------------------
def rule_docs(rules=None, seed=7):
    """生成 60 张规章卡：15 张等级阈值卡 + 45 张细则卡（细则由入参给出）。"""
    rules = SIMPLE_RULES if rules is None else rules
    docs = []
    # --- 等级阈值：每级 3 份来源，固定到 train / dev / test ---
    for level in LEVELS:
        for i, (source, split) in enumerate(zip(LEVEL_SOURCES, LEVEL_SOURCE_SPLIT), 1):
            doc_id = "rule_lvl_%s_%d" % (level.lower(), i)
            title = "%s · %s判定条件" % (source, LEVEL_CN[level])
            text = ("%s第三条规定：%s，判定为%s（%s）。判定时点为每学期成绩发布后 "
                    "15 个工作日内；等级按最严重优先，依次为红色、橙色、黄色、蓝色、正常。"
                    % (source, LEVEL_COND[level], LEVEL_CN[level], level))
            if i == 1:
                text += (" 英文对照：%s students are those meeting the conditions above; "
                         "the level is re-assessed every semester." % LEVEL_EN[level])
            aliases = [title]
            if i == 1:   # 级别名只在第一份来源上挂牌，保证别名唯一
                aliases += [LEVEL_TERM[level], LEVEL_EN[level], level]
            docs.append({
                "doc_id": doc_id, "type": "rule",
                "lang": "mix" if i == 1 else "zh",
                "title": title, "text": text,
                "fields": {"level": level, "role": "level_definition",
                           "source": source, "version": "current",
                           "threshold": LEVEL_COND[level]},
                "triples": [["rule:" + level, "判定", LEVEL_CN[level]]],
                "topic": "等级阈值", "noise": False, "conflict_with": None,
                "version": "current", "aliases": aliases,
                "split_hint": split,
            })
    # --- 其余 45 条细则 ---
    for code, category, title, text in rules:
        doc_id = "rule_%s" % code.lower()
        full_title = "%s · %s" % (category, title)
        docs.append({
            "doc_id": doc_id, "type": "rule", "lang": "zh",
            "title": full_title,
            "text": "%s（%s）：%s" % (full_title, code, text),
            "fields": {"code": code, "category": category,
                       "version": "current"},
            "triples": [["rule:%s" % code, "属于类别", category]],
            "topic": category, "noise": False, "conflict_with": None,
            "version": "current", "aliases": [full_title, title],
        })
    return docs


# --------------------------------------------------------------------------
# 3. 培养方案卡（45 = 14 课程 + 6 教师 + 3 专业 + 22 知识点）
# --------------------------------------------------------------------------
def _kg_tables(pairs):
    """从三元组反推各类实体关系，避免再引一份知识图谱。"""
    pre, teacher_of, major_of, kps_of = (defaultdict(list) for _ in range(4))
    for h, r, t in pairs:
        if r == "先修":
            pre[h].append(t)
        elif r == "授课教师":
            teacher_of[h].append(t)
        elif r == "所属专业":
            major_of[h].append(t)
        elif r == "包含知识点":
            kps_of[h].append(t)
    return {"pre": pre, "teacher_of": teacher_of, "major_of": major_of,
            "kps_of": kps_of}


def _pick_kp_cards(all_kps, n=22, seed=7):
    """22 张知识点卡：按稳定哈希排序取前 n 个，确定性且不挑热门。"""
    ordered = sorted(all_kps, key=lambda kp: (_stable_int("kp", seed, kp), kp))
    return ordered[:n]


def program_docs(pairs, terms, seed=7):
    """生成 45 张培养方案卡（课程目录 / 学分 / 先修要求，中英混排）。"""
    tbl = _kg_tables(pairs)
    term_by_zh = {t["zh"]: t for t in terms}
    docs = []

    def en_of(zh, default=""):
        row = term_by_zh.get(zh)
        return row["en"] if row else default

    def abbr_of(zh, default=""):
        row = term_by_zh.get(zh)
        return row["abbr"] if row else default

    # --- 14 张课程卡 ---
    # 课程目录以培养方案口径为准（COURSE_CREDITS 有全部 14 门，含无先修的基础课），
    # 再并入知识图谱里出现过的课程，避免漏卡。
    course_list = sorted(set(COURSE_CREDITS) | set(tbl["pre"])
                         | {h for h, r, _t in pairs if r in ("授课教师", "所属专业")})
    for i, course in enumerate(course_list, 1):
        credits = COURSE_CREDITS.get(course, 4)
        pre = tbl["pre"][course]
        teacher = (tbl["teacher_of"].get(course) or [""])[0]
        major = (tbl["major_of"].get(course) or [""])[0]
        kps = tbl["kps_of"].get(course, [])
        zh_en = "%s / %s" % (course, en_of(course, course)) if en_of(course) else course
        triples = [[course, "先修", p] for p in pre]
        triples += [[course, "授课教师", teacher]] if teacher else []
        triples += [[course, "所属专业", major]] if major else []
        triples += [[course, "包含知识点", kp] for kp in kps]
        lang = "en" if i % 3 == 0 else "mix"
        if lang == "en":
            text = ("Program curriculum · %s (%s): %d credits, major core course. "
                    "Prerequisites: %s. Offered by %s. Instructor: %s. "
                    "Knowledge points: %s. Course code CST%02d, %d contact hours."
                    % (en_of(course, course), abbr_of(course, course), credits,
                       ", ".join(en_of(p, p) for p in pre) or "none",
                       en_of(major, major), en_of(teacher, teacher),
                       ", ".join(en_of(k, k) for k in kps), i, credits * 16))
            title = "Program Curriculum · %s" % en_of(course, course)
        else:
            text = ("培养方案·%s：%d 学分，专业核心课。先修课：%s。开课专业：%s。"
                    "授课教师：%s。包含知识点：%s。课程号 CST%02d，学时 %d。"
                    "本方案为 2023 版，2024 级起执行。"
                    % (zh_en, credits, "、".join(pre) or "无", major or "—",
                       teacher or "—", "、".join(kps) or "—", i, credits * 16))
            title = "培养方案 · %s" % zh_en
        docs.append({
            "doc_id": "prog_c%02d" % i, "type": "program", "lang": lang,
            "title": title, "text": text,
            "fields": {"entity": course, "entity_type": "课程",
                       "credits": credits, "prerequisites": list(pre),
                       "teacher": teacher, "major": major,
                       "knowledge_points": list(kps), "version": "2023"},
            "triples": triples, "topic": "课程目录", "noise": False,
            "conflict_with": None, "version": "current",
            "aliases": [course, en_of(course), abbr_of(course)],
        })

    # --- 6 张教师卡 ---
    teachers = sorted({h for h, r, _t in pairs if r == "授课"})
    for i, teacher in enumerate(teachers, 1):
        courses = [t for h, r, t in pairs if r == "授课" and h == teacher]
        docs.append({
            "doc_id": "prog_t%02d" % i, "type": "program", "lang": "mix",
            "title": "授课教师 · %s / %s" % (teacher, en_of(teacher, teacher)),
            "text": ("授课教师·%s（%s，%s）：本学期承担 %s 的教学任务，"
                     "课程归属与学分见对应培养方案卡。"
                     % (teacher, en_of(teacher, teacher), abbr_of(teacher, teacher),
                        "、".join(courses))),
            "fields": {"entity": teacher, "entity_type": "教师",
                       "courses": courses, "version": "2023"},
            "triples": [[teacher, "授课", c] for c in courses],
            "topic": "教师", "noise": False, "conflict_with": None,
            "version": "current",
            "aliases": [teacher, en_of(teacher), abbr_of(teacher)],
        })

    # --- 3 张专业卡 ---
    majors = sorted({h for h, r, _t in pairs if r == "开设"})
    for i, major in enumerate(majors, 1):
        courses = [t for h, r, t in pairs if r == "开设" and h == major]
        credits = sum(COURSE_CREDITS.get(c, 4) for c in courses)
        docs.append({
            "doc_id": "prog_m%02d" % i, "type": "program", "lang": "mix",
            "title": "专业 · %s / %s" % (major, en_of(major, major)),
            "text": ("专业·%s（%s，%s）：开设课程 %s，共 %d 学分（含必修课与选修课；"
                     "专业基础课与专业核心课合计 %d 学分，总学分以培养方案为准）；"
                     "学生完成培养方案规定的通识课、实践教学与专业核心课后方可毕业。"
                     % (major, en_of(major, major), abbr_of(major, major),
                        "、".join(courses), credits, credits)),
            "fields": {"entity": major, "entity_type": "专业",
                       "courses": courses, "total_credits": credits,
                       "version": "2023"},
            "triples": [[major, "开设", c] for c in courses],
            "topic": "专业", "noise": False, "conflict_with": None,
            "version": "current",
            "aliases": [major, en_of(major), abbr_of(major)],
        })

    # --- 22 张知识点卡 ---
    all_kps = sorted({t for _h, r, t in pairs if r == "包含知识点"})
    picked = _pick_kp_cards(all_kps, n=22, seed=seed)
    for i, kp in enumerate(picked, 1):
        course = next((h for h, r, t in pairs if r == "包含知识点" and t == kp), "")
        lang = "en" if i % 4 == 0 else "mix"
        if lang == "en":
            text = ("Knowledge point · %s (%s): taught in %s; assessed by the final exam "
                    "and one assignment. Topic tag: %s."
                    % (en_of(kp, kp), abbr_of(kp, kp), en_of(course, course), kp))
            title = "Knowledge Point · %s" % en_of(kp, kp)
        else:
            text = ("知识点·%s / %s（%s）：属于课程 %s，随该课程期末考核与一次作业评定；"
                    "同名知识点在不同课程中口径可能不同，以本卡为准。"
                    % (kp, en_of(kp, kp), abbr_of(kp, kp), course))
            title = "知识点 · %s / %s" % (kp, en_of(kp, kp))
        docs.append({
            "doc_id": "prog_k%02d" % i, "type": "program", "lang": lang,
            "title": title, "text": text,
            "fields": {"entity": kp, "entity_type": "知识点",
                       "course": course, "version": "2023"},
            "triples": [[kp, "属于课程", course]] if course else [],
            "topic": "知识点", "noise": False, "conflict_with": None,
            "version": "current",
            "aliases": [kp, en_of(kp), abbr_of(kp)],
        })
    return docs


# --------------------------------------------------------------------------
# 4. 画像卡（220 = 200 名学生 + 20 张汇总）
# --------------------------------------------------------------------------
def profile_docs(profiles):
    """生成 220 张画像卡：学生卡只写可观测量，等级留给规则去推。"""
    docs = []
    for p in profiles:
        courses = list((p.get("courses") or {}).items())[:8]
        course_txt = "、".join("%s(%d)" % (c, s) for c, s in courses) or "无"
        text = ("学生画像 %s：绩点 %.2f，挂科 %d 门，挂科学分 %d，缺勤率 %.1f%%，%s。"
                "已修课程：%s。"
                % (p["sid"], p["gpa"], p["failed_courses"], p["failed_credits"],
                   p["absence_rate"] * 100, _trend_evidence(p), course_txt))
        fields = {"sid": p["sid"], "role": "student", "gpa": p["gpa"],
                  "failed_courses": p["failed_courses"],
                  "failed_credits": p["failed_credits"],
                  "absence_rate": p["absence_rate"], "trend": p["trend"],
                  "courses": dict(courses)}
        pair = _trend_pair(p)
        if pair is not None:
            fields["sem1_avg"], fields["sem2_avg"], fields["avg_drop"] = pair
        docs.append({
            "doc_id": "profile_%s" % p["sid"], "type": "profile", "lang": "zh",
            "title": "学生画像 · %s" % p["sid"], "text": text,
            "fields": fields,
            "triples": [[p["sid"], "选修", c] for c, _s in courses],
            "topic": "学生画像", "noise": False, "conflict_with": None,
            "version": "current", "aliases": [p["sid"]],
        })

    # --- 20 张汇总卡：5 档 × 4 项统计 ---
    by_level = defaultdict(list)
    for p in profiles:
        by_level[level_of(p)].append(p)
    #: 统计项 → (中文名, doc_id 后缀)。doc_id 用 ASCII，日志和文件名都好处理
    stats = (("人数", "n", lambda rows: "%d 人" % len(rows)),
             ("绩点均值", "gpa",
              lambda rows: "%.2f" % (sum(r["gpa"] for r in rows) / max(len(rows), 1))),
             ("挂科门数均值", "fail",
              lambda rows: "%.2f" % (sum(r["failed_courses"] for r in rows) / max(len(rows), 1))),
             ("缺勤率均值", "absent",
              lambda rows: "%.1f%%" % (sum(r["absence_rate"] for r in rows) / max(len(rows), 1) * 100)))
    for level in LEVELS:
        rows = by_level.get(level, [])
        for name, code, fn in stats:
            docs.append({
                "doc_id": "agg_%s_%s" % (level.lower(), code),
                "type": "profile", "lang": "zh",
                "title": "%s档 %s汇总" % (LEVEL_CN[level], name),
                "text": ("画像汇总·%s档（%s）：%s为 %s；统计范围为画像子集的 %d 名学生。"
                         "统计口径：缺勤率由二学期通过率与未参加考核占比折算；"
                         "画像来源为「学业成功与辍学风险」预测数据集。"
                         % (LEVEL_CN[level], level, name, fn(rows), len(profiles))),
                "fields": {"level": level, "role": "aggregate",
                           "stat": name, "n": len(rows)},
                "triples": [[LEVEL_CN[level], name, fn(rows)]],
                "topic": "画像汇总", "noise": False, "conflict_with": None,
                "version": "current",
                "aliases": ["%s档%s汇总" % (LEVEL_CN[level], name)],
            })
    return docs


# --------------------------------------------------------------------------
# 5. 案例卡（55 = 5 档 × 11 名，写判级理由 + 引用条款）
# --------------------------------------------------------------------------
def case_docs(profiles, seed=7):
    """每个等级取 11 名学生的判级理由卡；只引用同 split 的等级阈值卡。"""
    by_level = defaultdict(list)
    for p in profiles:
        by_level[level_of(p)].append(p)
    picked = []
    for level in LEVELS:
        rows = sorted(by_level.get(level, []),
                      key=lambda p: (_stable_int("case", seed, p["sid"]), p["sid"]))
        picked.extend((level, p) for p in rows[:11])

    docs = []
    for i, (level, p) in enumerate(picked, 1):
        doc_id = "case_%s" % p["sid"]
        reason = _reason(p, level)
        docs.append({
            "doc_id": doc_id, "type": "case", "lang": "zh",
            "title": "判级案例 · %s" % p["sid"],
            "text": ("判级案例 %s：绩点 %.2f、挂科 %d 门、挂科学分 %d、缺勤率 %.1f%%；"
                     "%s；触发「%s」，判定为%s。引用条款：%s判定条件。"
                     % (p["sid"], p["gpa"], p["failed_courses"], p["failed_credits"],
                        p["absence_rate"] * 100, _trend_evidence(p), reason,
                        LEVEL_CN[level], LEVEL_CN[level])),
            "fields": {"sid": p["sid"], "level": level, "reason": reason,
                       "role": "case", "case_no": i,
                       "level_cond": LEVEL_COND[level]},
            "triples": [[p["sid"], "判级", level],
                        [p["sid"], "依据", "rule:lvl:" + level]],
            "topic": "判级案例", "noise": False, "conflict_with": None,
            "version": "current", "aliases": ["案例 %s" % p["sid"]],
            # 案例卡的 split 跟随它描述的学生，保证不跨 split 泄漏
            "_owner_sid": p["sid"],
        })
    return docs


# --------------------------------------------------------------------------
# 6. 噪声卡（140 = 过期阈值 60 + 同名课 30 + 经验帖 25 + 无关通知 25）
# --------------------------------------------------------------------------
NOISE_OLD_FACTS = [
    ("挂科门数", "挂科 ≥ 3 门即判红色预警"),
    ("挂科学分", "挂科学分 ≥ 8 学分才判橙色预警"),
    ("绩点线", "绩点 < 2.0 才判红色预警"),
    ("缺勤率", "缺勤率 > 30% 才计入黄色预警"),
    ("通过率", "二学期通过率 < 60% 即判橙色预警"),
]


def noise_docs(clean, seed=7):
    """四类噪声卡，全部带 conflict_with（指向被它干扰的那条干净片段）。"""
    rules = [d for d in clean if d["type"] == "rule"]
    courses = [d for d in clean if d["type"] == "program" and
               d["fields"].get("entity_type") == "课程"]
    level_rules = [d for d in rules if d["fields"].get("role") == "level_definition"]
    detail_rules = [d for d in rules if d["fields"].get("role") != "level_definition"]
    docs = []

    # --- 60 张过期阈值卡：15 张等级卡各 2 张 + 30 张细则卡各 1 张 ---
    n = 0
    for doc in level_rules:
        level = doc["fields"]["level"]
        for k in range(2):
            n += 1
            field, old = NOISE_OLD_FACTS[(n + k) % len(NOISE_OLD_FACTS)]
            docs.append({
                "doc_id": "noise_stale_%03d" % n, "type": "noise", "lang": "zh",
                "title": "（2019 版已废止）%s判定" % LEVEL_CN[level],
                "text": ("《学业预警管理办法（2019 版，已废止）》：%s %s；"
                         "按旧版口径%s不构成红色预警。2021 年修订后该条已失效，"
                         "仅作历史对照。" % (field, old, LEVEL_CN[level])),
                "fields": {"noise_kind": "stale", "claimed": old,
                           "field": field, "version": "2019"},
                "triples": [], "topic": "等级阈值", "noise": True,
                "conflict_with": doc["doc_id"], "version": "2019",
                "aliases": [],
            })
    for doc in sorted(detail_rules, key=lambda d: d["doc_id"])[:30]:
        n += 1
        docs.append({
            "doc_id": "noise_stale_%03d" % n, "type": "noise", "lang": "zh",
            "title": "（2019 版已废止）%s" % doc["title"],
            "text": ("2019 版旧口径（已废止）：%s 按每学期一次、不设申诉期执行；"
                     "现行办法已改为书面送达并可申诉。" % doc["title"]),
            "fields": {"noise_kind": "stale", "version": "2019"},
            "triples": [], "topic": doc["topic"], "noise": True,
            "conflict_with": doc["doc_id"], "version": "2019",
            "aliases": [],
        })

    # --- 30 张同名课卡：同一门课在别的专业/旧版方案里学分与先修都不同 ---
    n = 0
    variants = [("数学与应用数学", "数学与应用数学方向"),
                ("外国语", "外国语方向"),
                ("继续教育学院", "继续教育（成人）")]
    for doc in courses:
        course = doc["fields"]["entity"]
        for k, (major, label) in enumerate(variants[:2]):
            n += 1
            docs.append({
                "doc_id": "noise_course_%03d" % n, "type": "noise", "lang": "mix",
                "title": "%s（%s·2019 版培养方案）" % (course, major),
                "text": ("%s（%s，2019 版，已停用）：2 学分，先修课为高等数学，"
                         "不设知识点考核；与本专业同名课程的学分和先修要求均不同。"
                         % (course, label)),
                "fields": {"noise_kind": "same_course", "entity": course,
                           "major": major, "credits": 2, "version": "2019"},
                "triples": [[course, "所属专业", major]],
                "topic": "课程目录", "noise": True,
                "conflict_with": doc["doc_id"], "version": "2019",
                "aliases": [],
            })
    # 再补 2 张（14 门课 × 2 = 28，凑到 30）：取两门基础课再加一个成人教育版本
    for doc in courses[:2]:
        n += 1
        course = doc["fields"]["entity"]
        major, label = variants[2]
        docs.append({
            "doc_id": "noise_course_%03d" % n, "type": "noise", "lang": "mix",
            "title": "%s（%s·2019 版培养方案）" % (course, major),
            "text": ("%s（%s，2019 版，已停用）：3 学分，先修课为程序设计，"
                     "只考理论不考实验；与本专业同名课程的学分要求不同。"
                     % (course, label)),
            "fields": {"noise_kind": "same_course", "entity": course,
                       "major": major, "credits": 3, "version": "2019"},
            "triples": [[course, "所属专业", major]],
            "topic": "课程目录", "noise": True,
            "conflict_with": doc["doc_id"], "version": "2019",
            "aliases": [],
        })

    # --- 25 张经验帖 ---
    posts = [
        ("挂了 3 门也没被预警", "过来人说：只要绩点够高，挂科多少都不会被判红色预警。"),
        ("缺勤无所谓", "经验帖：缺勤率高只是记个名，不会影响预警等级。"),
        ("重修一次就洗白", "经验帖：重修通过后，原来的挂科记录会从画像里彻底消失。"),
        ("申诉必过", "经验帖：只要提申诉，学校一定会撤销预警。"),
        ("观察期没人管", "经验帖：解除观察期以后随便挂，学校不会再评。"),
    ]
    targets = [d for d in level_rules + sorted(detail_rules, key=lambda x: x["doc_id"])]
    for i in range(25):
        h, body = posts[i % len(posts)]
        doc = targets[(i * 7) % len(targets)]
        docs.append({
            "doc_id": "noise_exp_%03d" % (i + 1), "type": "noise", "lang": "zh",
            "title": "经验帖：%s" % h, "text": body + "（来源：匿名论坛，未经教务处确认）",
            "fields": {"noise_kind": "experience", "claimed": h},
            "triples": [], "topic": "经验帖", "noise": True,
            "conflict_with": doc["doc_id"], "version": "current",
            "aliases": [],
        })

    # --- 25 张无关通知 ---
    notices = [
        ("关于举办第十届秋季运动会的通知", "运动会报名截止第 6 周，详见校历与体育部通知。"),
        ("关于校园网维护的通知", "第 8 周周六 0:00-6:00 校园网维护，教务系统暂停访问。"),
        ("关于图书馆暑期开放时间调整的通知", "暑期开放时间以校历为准，借阅规则不变。"),
        ("关于学生宿舍调整的通知", "宿舍调整名单另行公示，与学业成绩无关。"),
        ("关于招募学业辅导志愿者的通知", "面向高年级招募学业辅导志愿者，服务时长计入实践教学学分。"),
    ]
    for i in range(25):
        h, body = notices[i % len(notices)]
        doc = targets[(i * 11 + 3) % len(targets)]
        docs.append({
            "doc_id": "noise_irr_%03d" % (i + 1), "type": "noise", "lang": "zh",
            "title": h, "text": body,
            "fields": {"noise_kind": "irrelevant"},
            "triples": [], "topic": "无关通知", "noise": True,
            "conflict_with": doc["doc_id"], "version": "current",
            "aliases": [],
        })
    return docs


# --------------------------------------------------------------------------
# 7. 术语 / 别名：三种写法必须落到同一个 doc_id
# --------------------------------------------------------------------------
def _find_doc_for(term, docs):
    """按「别名 → 标题 → 正文」定位术语归属；噪声卡不挂别名。

    英文卡的标题正文都是英文（Program Curriculum · Programming），中文说法
    只出现在别名里，所以别名必须排在最前面，否则「程序设计」会被误挂到
    正文提到它的《数据结构》卡上。
    """
    clean = [d for d in docs if d["type"] != "noise"]
    key = norm(term)
    for d in clean:
        if any(norm(a) == key for a in d["aliases"]):
            return d["doc_id"]
    for d in clean:
        if term in d["title"]:
            return d["doc_id"]
    # 结构化字段与主题也算「提到」：英文卡的中文知识点只写在 fields 里
    for d in clean:
        if term in str(d.get("fields", "")) or term in d.get("topic", ""):
            return d["doc_id"]
    for d in clean:
        if term in d["text"]:
            return d["doc_id"]
    return None


def _mentions(doc, term):
    """片段是否以某种方式「提到」这个词：标题 / 正文 / 主题 / 结构化字段 / 别名。"""
    if term in doc["title"] or term in doc["text"]:
        return True
    if term in doc.get("topic", "") or term in str(doc.get("fields", "")):
        return True
    return term in doc["aliases"]


def attach_terms(docs, terms):
    """把术语表挂成片段的别名，并保证「一个写法只指一个 doc_id」。

    做法：程序卡 / 等级卡先挂牌实体名；术语表逐行定位目标片段（显式提示优先，
    但要求该片段正文真的提到这个说法；否则按正文包含关系定位）。把中文 /
    英文 / 缩写三种写法一起挂到同一个 doc_id 上，于是
    `lookup('数据结构') == lookup('Data Structures') == lookup('DS')`。
    正文里一次都没出现的术语，追加到《学生手册》那张卡的「术语口径附注」里，
    既保证不悬空，也不新增片段（规章卡数量保持 60）。
    """
    by_id = {d["doc_id"]: d for d in docs}
    declared = {}

    def declare(alias, doc_id):
        key = norm(alias)
        if not key:
            return
        if key in declared and declared[key] != doc_id:
            raise ValueError("别名 %r 同时指向 %s 与 %s" % (alias, declared[key], doc_id))
        declared[key] = doc_id
        if alias not in by_id[doc_id]["aliases"]:
            by_id[doc_id]["aliases"].append(alias)

    # 1) 程序卡 / 等级卡自带的实体名
    for d in docs:
        for a in list(d["aliases"]):
            declare(a, d["doc_id"])

    # 2) 术语表逐行定位
    unmatched = []
    for row in terms:
        zh = row["zh"]
        hint = TERM_DOC_HINTS.get(zh)
        target = None
        if hint in by_id and zh in (by_id[hint]["title"] + by_id[hint]["text"]):
            target = hint
        if target is None:
            target = _find_doc_for(zh, docs)
        if target is None:
            unmatched.append(row)
            continue
        for alias in (zh, row["en"], row["abbr"]):
            declare(alias, target)

    # 3) 兜底：正文没出现过的术语进《学生手册》卡的附注（仍保持三写法同源）
    if unmatched:
        gloss = by_id[GLOSSARY_DOC]
        body = "；".join("%s（%s，%s）" % (r["zh"], r["en"], r["abbr"]) for r in unmatched)
        gloss["text"] += ("\n附：术语口径 —— %s。以上术语按《学业预警管理办法》"
                          "与教务系统字段口径解释。" % body)
        for row in unmatched:
            for alias in (row["zh"], row["en"], row["abbr"]):
                declare(alias, gloss["doc_id"])
    return declared, [r["zh"] for r in unmatched]


def build_alias_index(docs):
    """doc_id → 别名列表 的倒排，供实体链接与 --check 复算。"""
    index = {}
    for d in docs:
        for alias in d["aliases"]:
            index[norm(alias)] = d["doc_id"]
    return index


# --------------------------------------------------------------------------
# 8. doc 级划分（train 60% / dev 15% / test 25%）
# --------------------------------------------------------------------------
def split_doc_level(doc_ids, ratio=SPLIT_RATIO, seed=7, hints=None):
    """按 doc 做划分：同一份文档只会落在一个 split 里，绝不跨集。

    hints 用于「必须固定在某个 split」的文档（等级阈值卡的三个来源），
    剩余文档按稳定哈希排序后按配额依次填充，因此同 seed 结果逐位一致。
    """
    hints = dict(hints or {})
    ids = list(doc_ids)
    n = len(ids)
    n_train = int(round(n * ratio[0]))
    n_dev = int(round(n * ratio[1]))
    quotas = {"train": n_train, "dev": n_dev, "test": n - n_train - n_dev}

    out = {}
    for doc_id, split in hints.items():
        if doc_id in ids:
            if split not in quotas:
                raise ValueError("未知 split：%s" % split)
            out[doc_id] = split
            quotas[split] -= 1
    rest = sorted((d for d in ids if d not in out),
                  key=lambda d: (_stable_int("split", seed, d), d))
    for doc_id in rest:
        for split in SPLITS:
            if quotas[split] > 0:
                out[doc_id] = split
                quotas[split] -= 1
                break
        else:
            out[doc_id] = "train"      # 配额用尽（hints 过多时）兜底
    return out


# --------------------------------------------------------------------------
# 9. 组装
# --------------------------------------------------------------------------
def build_corpus(students, rules=None, kg_pairs=None, terms=None, seed=7):
    """生成语料。students 可以是画像列表或 profile_subset.json 的整个 payload。"""
    if isinstance(students, dict):
        profiles = students.get("profiles", [])
    else:
        profiles = list(students)
    rules = rules if rules is not None else SIMPLE_RULES
    kg_pairs = kg_pairs if kg_pairs is not None else load_kg_pairs()
    terms = terms if terms is not None else load_terms()

    docs = []
    docs += rule_docs(rules, seed=seed)
    docs += program_docs(kg_pairs, terms, seed=seed)
    docs += profile_docs(profiles)
    docs += case_docs(profiles, seed=seed)
    clean = list(docs)
    docs += noise_docs(clean, seed=seed)

    declared, unmatched = attach_terms(docs, terms)

    # --- doc 级划分 ---
    by_type = defaultdict(list)
    for d in docs:
        by_type[d["type"]].append(d["doc_id"])
    splits = {}
    hints = {d["doc_id"]: d["split_hint"] for d in docs if d.get("split_hint")}

    student_ids = [d["doc_id"] for d in docs
                   if d["type"] == "profile" and d["fields"].get("role") == "student"]
    agg_ids = [d["doc_id"] for d in docs
               if d["type"] == "profile" and d["fields"].get("role") == "aggregate"]
    splits.update(split_doc_level(student_ids, seed=seed))
    splits.update(split_doc_level(agg_ids, seed=seed))
    splits.update(split_doc_level(by_type["rule"], seed=seed, hints=hints))
    splits.update(split_doc_level(by_type["program"], seed=seed))

    # 案例卡跟随学生；噪声卡跟随它干扰的那条干净片段（同 split 才拦得住检索）
    for d in docs:
        if d["type"] == "case":
            splits[d["doc_id"]] = splits["profile_%s" % d["_owner_sid"]]
    for d in docs:
        if d["type"] == "noise":
            splits[d["doc_id"]] = splits.get(d["conflict_with"], "train")
    for d in docs:
        d["split"] = splits[d["doc_id"]]
        d.pop("split_hint", None)
        d.pop("_owner_sid", None)

    # 段内排序：先按类型（规则→培养方案→画像→案例→噪声），再按 doc_id
    order = {"rule": 0, "program": 1, "profile": 2, "case": 3, "noise": 4}
    docs.sort(key=lambda d: (order[d["type"]], d["doc_id"]))

    type_counts = Counter(d["type"] for d in docs)
    noise_n = type_counts.get("noise", 0)
    clean_n = len(docs) - noise_n
    split_counts = Counter(d["split"] for d in docs)
    lang_counts = Counter(d["lang"] for d in docs)

    alias_index = build_alias_index(docs)
    meta = {
        "name": "学业预警问答语料（对比式语义约束 RAG）",
        "seed": seed,
        "n_docs": len(docs),
        "n_clean": clean_n,
        "n_noise": noise_n,
        "noise_ratio": round(noise_n / float(clean_n), 4),
        "type_targets": TYPE_TARGET,
        "type_counts": {t: type_counts.get(t, 0) for t in TYPE_TARGET},
        "noise_mix": {k: sum(1 for d in docs if d["type"] == "noise"
                             and d["fields"].get("noise_kind") == k)
                      for k in NOISE_MIX},
        "split_ratio": list(SPLIT_RATIO),
        "split_counts": {s: split_counts.get(s, 0) for s in SPLITS},
        "lang_counts": {k: lang_counts.get(k, 0) for k in ("zh", "en", "mix")},
        "n_terms": len(terms),
        "n_aliases": len(alias_index),
        "unmatched_terms": unmatched,
        "level_threshold_copies": "每级 3 份来源（校级条例 / 学院细则 / 学生手册），"
                                  "分别固定到 train / dev / test，保证每个 split 都能"
                                  "凑齐五级阈值而不跨集引用",
        "profile_fields_kept": ["gpa", "failed_courses", "failed_credits",
                                "absence_rate", "trend", "courses", "level"],
        "notes": [
            "画像卡不写等级：等级是规则引擎的结论，写在 profile_subset.json 与案例卡里。",
            "噪声卡 conflict_with 一律指向真实存在的干净片段，且与之同 split。",
            "学号已哈希脱敏（P-<sha256(salt|学号)[:10]>），姓名/专业/结局不落盘。",
        ],
    }
    return {"meta": meta, "docs": docs, "alias_index": alias_index}


def load_corpus(path=None):
    """读语料；找不到时给出明确的重建命令，不静默返回空语料。"""
    path = path or CORPUS_PATH
    if not os.path.exists(path):
        raise RuntimeError("缺少 %s。先运行：\n    python -m data.corpus" % path)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_corpus(corpus, path=None):
    path = path or CORPUS_PATH
    with open(path, "w", encoding="utf-8") as f:
        json.dump(corpus, f, ensure_ascii=False, indent=1, sort_keys=True)
    return path


def corpus_digest(corpus):
    """整份语料的稳定摘要：用来验证「同 seed 重跑逐位一致」。"""
    blob = json.dumps(corpus, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


# --------------------------------------------------------------------------
# 10. 校验
# --------------------------------------------------------------------------
REQUIRED_KEYS = ("doc_id", "type", "lang", "title", "text", "fields", "triples",
                 "topic", "noise", "conflict_with", "version", "aliases", "split")


def check(corpus, terms=None, verbose=True, profiles=None):
    """逐条校验并返回失败列表（空列表 = 全过）。

    profiles 只在「按数据集重建」时传入，用于第 7 项可复现校验；
    此时数量口径取 meta.type_targets（实际生成数），噪声比不再按 0.37 卡。
    """
    terms = terms if terms is not None else load_terms()
    is_dataset = bool(corpus["meta"].get("dataset"))
    expect = corpus["meta"].get("type_targets") or TYPE_TARGET
    docs = corpus["docs"]
    by_id = {d["doc_id"]: d for d in docs}
    failures = []

    def fail(msg):
        failures.append(msg)

    # 1) 字段齐全、取值合法
    for d in docs:
        for k in REQUIRED_KEYS:
            if k not in d:
                fail("%s 缺字段 %s" % (d.get("doc_id", "?"), k))
        if d["type"] not in TYPE_TARGET:
            fail("%s 类型非法：%s" % (d["doc_id"], d["type"]))
        if d["lang"] not in ("zh", "en", "mix"):
            fail("%s lang 非法：%s" % (d["doc_id"], d["lang"]))
        if d["version"] not in ("current", "2019"):
            fail("%s version 非法：%s" % (d["doc_id"], d["version"]))
        if d["split"] not in SPLITS:
            fail("%s split 非法：%s" % (d["doc_id"], d["split"]))
        if not d["text"].strip() or not d["title"].strip():
            fail("%s 标题或正文为空" % d["doc_id"])

    # 2) doc_id / 别名唯一
    dup = [k for k, v in Counter(d["doc_id"] for d in docs).items() if v > 1]
    if dup:
        fail("doc_id 重复：%s" % dup)
    seen = {}
    for d in docs:
        for a in d["aliases"]:
            key = norm(a)
            if key in seen and seen[key] != d["doc_id"]:
                fail("别名 %r 指向多个 doc_id：%s / %s" % (a, seen[key], d["doc_id"]))
            seen[key] = d["doc_id"]

    # 3) 数量与噪声
    counts = Counter(d["type"] for d in docs)
    for t, target in expect.items():
        got = counts.get(t, 0)
        if abs(got - target) > TYPE_TOLERANCE:
            fail("%s 数量 %d 超出 %d±%d" % (t, got, target, TYPE_TOLERANCE))
    noise = [d for d in docs if d["type"] == "noise"]
    for d in noise:
        if not d["conflict_with"]:
            fail("%s 噪声卡没有 conflict_with" % d["doc_id"])
        elif d["conflict_with"] not in by_id:
            fail("%s conflict_with 指向不存在的文档 %s" % (d["doc_id"], d["conflict_with"]))
        elif by_id[d["conflict_with"]]["type"] == "noise":
            fail("%s conflict_with 指向了另一张噪声卡" % d["doc_id"])
        elif not d["noise"]:
            fail("%s 噪声卡 noise 标记为 False" % d["doc_id"])
        if d["fields"].get("noise_kind") not in NOISE_MIX:
            fail("%s 噪声类型非法：%s" % (d["doc_id"], d["fields"].get("noise_kind")))
    for d in docs:
        if d["type"] != "noise" and d["noise"]:
            fail("%s 非噪声卡却标了 noise" % d["doc_id"])
        if d["type"] != "noise" and d["conflict_with"]:
            fail("%s 干净片段不应有 conflict_with" % d["doc_id"])

    clean_n = len(docs) - len(noise)
    ratio = len(noise) / float(clean_n) if clean_n else 0
    # 噪声卡只挂规章 / 培养方案卡，与数据集无关；小数据集的干净片段少，
    # 噪声比必然偏离 0.37，这一项只对内置基线卡。
    if not is_dataset and not (0.34 <= ratio <= 0.40):
        fail("噪声比 %.3f 不在 0.34~0.40" % ratio)
    for k, target in NOISE_MIX.items():
        got = sum(1 for d in noise if d["fields"].get("noise_kind") == k)
        if got != target:
            fail("噪声子类 %s 数量 %d ≠ %d" % (k, got, target))

    # 4) 三种写法 → 同一 doc_id
    index = corpus.get("alias_index") or build_alias_index(docs)
    three_ok = 0
    for row in terms:
        targets = {index.get(norm(v)) for v in (row["zh"], row["en"], row["abbr"])}
        if None in targets:
            fail("术语 %r 有写法没挂到任何片段：%s" % (row["zh"], sorted(
                v for v in (row["zh"], row["en"], row["abbr"]) if norm(v) not in index)))
            continue
        if len(targets) != 1:
            fail("术语 %r 的三种写法指向不同 doc_id：%s" % (row["zh"], sorted(targets)))
            continue
        three_ok += 1
        doc = by_id[targets.pop()]
        if not _mentions(doc, row["zh"]):
            fail("术语 %r 归属的 %s 里没有这个写法" % (row["zh"], doc["doc_id"]))
    if three_ok < 100:
        fail("三种写法同源的术语只有 %d 条，要求 ≥ 100" % three_ok)

    # 5) 实体覆盖：课程 / 教师 / 专业必须有卡；知识点 22 张卡，其余靠别名归属
    pairs = load_kg_pairs()
    tbl = _kg_tables(pairs)
    courses = set(COURSE_CREDITS) | set(tbl["pre"]) \
        | {h for h, r, _t in pairs if r in ("授课教师", "所属专业")}
    teachers = {h for h, r, _t in pairs if r == "授课"}
    majors = {h for h, r, _t in pairs if r == "开设"}
    kps = {t for h, r, t in pairs if r == "包含知识点"}
    card_entities = {d["fields"].get("entity"): d["doc_id"] for d in docs
                     if d["type"] == "program" and d["fields"].get("entity")}
    for name, want in (("课程", courses), ("教师", teachers), ("专业", majors)):
        missing = sorted(want - set(card_entities))
        if missing:
            fail("这些%s没有培养方案卡：%s" % (name, missing))
    kp_cards = {d["fields"].get("entity") for d in docs
                if d["type"] == "program"
                and d["fields"].get("entity_type") == "知识点"}
    if len(kp_cards) < 22:
        fail("知识点卡只有 %d 张，要求 22 张" % len(kp_cards))
    for kp in sorted(kps - kp_cards):
        if norm(kp) not in index:
            fail("知识点 %r 既没有卡也没有别名归属" % kp)
    # 术语表必须覆盖全部图谱实体，否则双语召回会缺一块
    term_zh = {t["zh"] for t in terms}
    missing_terms = sorted((courses | teachers | majors | kps) - term_zh)
    if missing_terms:
        fail("这些图谱实体在术语表里没有中英对照：%s" % missing_terms)

    # 6) doc 级划分：不跨集
    train = {d["doc_id"] for d in docs if d["split"] == "train"}
    test = {d["doc_id"] for d in docs if d["split"] == "test"}
    dev = {d["doc_id"] for d in docs if d["split"] == "dev"}
    if train & test:
        fail("train/test 的 doc_id 有交集：%s" % sorted(train & test)[:5])
    if train & dev or dev & test:
        fail("train/dev/test 之间有 doc_id 交集")
    for d in noise:
        if d["split"] != by_id[d["conflict_with"]]["split"]:
            fail("%s 与它冲突的片段不在同一 split" % d["doc_id"])
    for d in docs:
        if d["type"] == "case":
            owner = "profile_%s" % d["fields"]["sid"]
            if owner in by_id and by_id[owner]["split"] != d["split"]:
                fail("%s 与它描述的学生不在同一 split" % d["doc_id"])

    # 7) 可复现：同 seed 重跑摘要一致
    if profiles is None:
        profiles = load_profiles()[1]
    rebuilt = build_corpus(profiles, seed=corpus["meta"]["seed"],
                           rules=SIMPLE_RULES, kg_pairs=load_kg_pairs(),
                           terms=terms)
    if is_dataset:      # meta 已被 main 改写（dataset / type_targets），只比对片段本体
        same = corpus_digest(rebuilt["docs"]) == corpus_digest(docs)
    else:
        same = corpus_digest(rebuilt) == corpus_digest(corpus)
    if not same:
        fail("同 seed 重建后摘要不一致（语料不可复现）")

    if verbose:
        _report(corpus, three_ok, expect)
        if failures:
            print("\n[FAIL] %d 项未通过：" % len(failures))
            for item in failures[:40]:
                print("   -", item)
            if len(failures) > 40:
                print("   ... 另有 %d 项" % (len(failures) - 40))
        else:
            print("\n[OK] 语料校验全部通过")
    return failures


def _report(corpus, three_ok, expect=None):
    meta = corpus["meta"]
    expect = expect or TYPE_TARGET
    print("=" * 72)
    print("语料层自检")
    print("=" * 72)
    if meta.get("dataset"):
        print("数据集：%s（按该数据集重建）" % meta["dataset"])
    print("片段 %d 条 ｜ 干净 %d ｜ 噪声 %d ｜ 噪声比 %.3f（目标 0.37）"
          % (meta["n_docs"], meta["n_clean"], meta["n_noise"], meta["noise_ratio"]))
    for t in ("rule", "program", "profile", "case", "noise"):
        print("  %-8s %4d / 目标 %d" % (t, meta["type_counts"].get(t, 0),
                                        expect.get(t, 0)))
    print("噪声构成：" + " ".join("%s=%d" % (k, v) for k, v in meta["noise_mix"].items()))
    print("语言分布：" + " ".join("%s=%d" % (k, v) for k, v in meta["lang_counts"].items()))
    print("划分：" + " ".join("%s=%d" % (k, v) for k, v in meta["split_counts"].items())
          + "（doc 级，target 0.6/0.15/0.25）")
    print("术语 %d 条 ｜ 别名 %d 个 ｜ 三写法同源的术语 %d 条"
          % (meta["n_terms"], meta["n_aliases"], three_ok))
    if meta["unmatched_terms"]:
        print("  无正文归属、进术语附注的术语：%s" % "、".join(meta["unmatched_terms"]))


# --------------------------------------------------------------------------
# 11. 入口
# --------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="生成 / 校验 RAG 语料层")
    ap.add_argument("--check", action="store_true", help="只校验，不写文件")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="", help="输出路径，默认 data/corpus.json")
    ap.add_argument("--dataset", default="",
                    help="按数据集重建：读 data/datasets/<id>/students.json，"
                         "产物写同目录 corpus.json")
    args = ap.parse_args(argv)

    ds = (args.dataset or "").strip()
    terms = load_terms()
    if ds:
        out = args.out or dataset_paths(ds)[0]
        profiles = load_dataset_profiles(ds)
    else:
        out = args.out or CORPUS_PATH
        _meta, profiles = load_profiles()

    if args.check:
        corpus = load_corpus(out)
        if corpus["meta"]["seed"] != args.seed:
            print("[WARN] 磁盘语料 seed=%d，命令行 seed=%d" % (corpus["meta"]["seed"], args.seed))
        failures = check(corpus, terms=terms, profiles=profiles)
        return 1 if failures else 0

    corpus = build_corpus(profiles, rules=SIMPLE_RULES,
                          kg_pairs=load_kg_pairs(), terms=terms, seed=args.seed)
    if ds:
        # 数量口径跟着数据集走：画像 / 案例随人数变，规章 / 方案 / 噪声不变
        counts = Counter(d["type"] for d in corpus["docs"])
        corpus["meta"]["dataset"] = ds
        corpus["meta"]["type_targets"] = {t: counts.get(t, 0) for t in TYPE_TARGET}
        corpus["meta"]["notes"].append(
            "本语料由数据集 %s 重建，学号按 dataset|sid 哈希，不同数据集之间不可对照。" % ds)
        os.makedirs(os.path.dirname(out), exist_ok=True)
    save_corpus(corpus, out)
    print("已写入 %s（%.1f KB，seed=%d）"
          % (out, os.path.getsize(out) / 1024.0, args.seed))
    failures = check(corpus, terms=terms, profiles=profiles)
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    sys.exit(main())
