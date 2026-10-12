# -*- coding: utf-8 -*-
"""
知识表示方法一：产生式规则表示法
基于 IF-THEN 规则的学业预警推理引擎

特点：
- 知识以"条件-结论"对的形式存储
- 推理过程是模式匹配 + 冲突消解
- 优点：解释性强、模块化、易于维护
- 缺点：规则间关系不直观、组合爆炸风险、缺乏结构化语义
"""

from data import STUDENTS, WARNING_LEVELS


class Rule:
    """产生式规则：IF 条件 THEN 结论"""
    def __init__(self, rule_id, conditions, conclusion, priority=1, description=""):
        self.rule_id = rule_id
        self.conditions = conditions  # list of callables
        self.conclusion = conclusion  # str: warning level
        self.priority = priority      # 数字越大优先级越高
        self.description = description

    def evaluate(self, student_data):
        """检查学生数据是否满足所有条件"""
        satisfied_results = []
        for cond in self.conditions:
            result = cond(student_data)
            if not result[0]:
                return False, []
            satisfied_results.append(result[1])
        return True, satisfied_results


class RuleEngine:
    """规则推理引擎"""
    def __init__(self):
        self.rules = []

    def add_rule(self, rule):
        self.rules.append(rule)

    def infer(self, student_id, student_data):
        """对单个学生进行推理，返回最高优先级的命中规则"""
        fired_rules = []
        for rule in self.rules:
            matched, evidence = rule.evaluate(student_data)
            if matched:
                fired_rules.append({
                    "rule_id": rule.rule_id,
                    "conclusion": rule.conclusion,
                    "priority": rule.priority,
                    "description": rule.description,
                    "evidence": evidence
                })
        # 按优先级排序，取最高优先级的结论
        fired_rules.sort(key=lambda x: x["priority"], reverse=True)
        return fired_rules


# ========== 定义条件函数 ==========
def cond_failed_count_ge(n):
    return lambda d: (d["failed_courses"] >= n, f"挂科门数={d['failed_courses']}≥{n}")

def cond_failed_credits_ge(n):
    return lambda d: (d["failed_credits"] >= n, f"挂科学分={d['failed_credits']}≥{n}")

def cond_absence_rate_ge(r):
    return lambda d: (d["absence_rate"] >= r, f"缺勤率={d['absence_rate']*100:.0f}%≥{r*100:.0f}%")

def cond_gpa_le(g):
    return lambda d: (d["gpa"] <= g, f"绩点={d['gpa']}≤{g}")

def cond_trend_is(t):
    return lambda d: (d["trend"] == t, f"成绩趋势={d['trend']}")

def cond_no_failed():
    return lambda d: (d["failed_courses"] == 0, f"无挂科")

def cond_absence_rate_lt(r):
    return lambda d: (d["absence_rate"] < r, f"缺勤率={d['absence_rate']*100:.0f}%<{r*100:.0f}%")


# ========== 构建规则库 ==========
def build_rule_base():
    engine = RuleEngine()

    # 红色预警规则（优先级最高 = 3）
    engine.add_rule(Rule(
        rule_id="R001",
        conditions=[cond_failed_credits_ge(10)],
        conclusion="RED",
        priority=3,
        description="累计挂科学分≥10，达到退学警戒线"
    ))
    engine.add_rule(Rule(
        rule_id="R002",
        conditions=[cond_absence_rate_ge(0.4)],
        conclusion="RED",
        priority=3,
        description="多门课缺勤率≥40%，严重缺乏学习参与"
    ))
    engine.add_rule(Rule(
        rule_id="R003",
        conditions=[cond_gpa_le(1.0)],
        conclusion="RED",
        priority=3,
        description="绩点≤1.0，学业表现极差"
    ))

    # 黄色预警规则（优先级 = 2）
    engine.add_rule(Rule(
        rule_id="R004",
        conditions=[cond_failed_count_ge(2)],
        conclusion="YELLOW",
        priority=2,
        description="挂科门数≥2门，学业风险较高"
    ))
    engine.add_rule(Rule(
        rule_id="R005",
        conditions=[cond_absence_rate_ge(0.2)],
        conclusion="YELLOW",
        priority=2,
        description="单课程缺勤率≥20%，出勤不佳"
    ))
    engine.add_rule(Rule(
        rule_id="R006",
        conditions=[cond_trend_is("declining"), cond_failed_count_ge(1)],
        conclusion="YELLOW",
        priority=2,
        description="成绩持续下滑且有挂科，需重点关注"
    ))

    # 蓝色预警规则（优先级 = 1）
    engine.add_rule(Rule(
        rule_id="R007",
        conditions=[cond_failed_count_ge(1), cond_absence_rate_lt(0.15)],
        conclusion="BLUE",
        priority=1,
        description="仅1门挂科且缺勤率低，轻度风险"
    ))
    engine.add_rule(Rule(
        rule_id="R008",
        conditions=[cond_no_failed(), cond_absence_rate_ge(0.1)],
        conclusion="BLUE",
        priority=1,
        description="无挂科但缺勤率≥10%，需提醒出勤"
    ))

    return engine


def run_rule_inference():
    """运行规则推理，返回结果"""
    engine = build_rule_base()
    results = {}

    print("=" * 60)
    print("【方法一：产生式规则推理】")
    print("=" * 60)

    for sid, sdata in STUDENTS.items():
        fired = engine.infer(sid, sdata)
        if fired:
            top = fired[0]
            level = top["conclusion"]
        else:
            level = "NORMAL"
            top = {"description": "未命中任何预警规则", "evidence": []}

        results[sid] = {
            "name": sdata["name"],
            "level": level,
            "level_name": WARNING_LEVELS[level],
            "fired_rules": fired,
            "top_rule": top
        }

        print(f"\n学生：{sdata['name']}（学号：{sid}）")
        print(f"  挂科门数：{sdata['failed_courses']}，挂科学分：{sdata['failed_credits']}，"
              f"缺勤率：{sdata['absence_rate']*100:.0f}%，绩点：{sdata['gpa']}")
        print(f"  推理结果：{WARNING_LEVELS[level]}")
        if fired:
            print(f"  命中规则：{len(fired)} 条")
            for fr in fired:
                print(f"    - [{fr['rule_id']}] {fr['description']}")
                print(f"      证据：{', '.join(fr['evidence'])}")
        else:
            print(f"  未命中预警规则，学业状态正常")

    return results


if __name__ == "__main__":
    run_rule_inference()
