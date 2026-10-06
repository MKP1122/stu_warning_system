# -*- coding: utf-8 -*-
"""
知识表示方法二：知识图谱 / 语义网络表示法
基于三元组（实体-关系-实体）的学业预警推理

特点：
- 知识以图结构存储，节点=实体，边=关系
- 推理通过图遍历、路径查询实现
- 优点：结构化语义、可发现隐含关系、支持多跳推理
- 缺点：构建成本高、规则推理效率较低、数据稀疏时效果差
"""

from data import STUDENTS, COURSE_PREREQUISITES, WARNING_LEVELS


class KnowledgeGraph:
    """简易知识图谱：用字典存储三元组"""
    def __init__(self):
        self.entities = set()       # 所有实体
        self.triples = []           # 所有三元组 (head, relation, tail)

    def add_triple(self, head, relation, tail):
        self.triples.append((head, relation, tail))
        self.entities.add(head)
        self.entities.add(tail)

    def query(self, head=None, relation=None, tail=None):
        """模式匹配查询：head/relation/tail 为 None 表示通配"""
        results = []
        for h, r, t in self.triples:
            if head is not None and h != head:
                continue
            if relation is not None and r != relation:
                continue
            if tail is not None and t != tail:
                continue
            results.append((h, r, t))
        return results

    def get_neighbors(self, entity, relation=None):
        """获取某实体的所有邻居节点"""
        neighbors = set()
        for h, r, t in self.triples:
            if h == entity and (relation is None or r == relation):
                neighbors.add(t)
            if t == entity and (relation is None or r == relation):
                neighbors.add(h)
        return neighbors


def build_student_knowledge_graph():
    """构建学生学业知识图谱"""
    kg = KnowledgeGraph()

    # 实体类型：学生、课程、成绩等级、预警等级
    # 关系：选课、获得成绩、挂科、缺勤率高、先修、触发预警

    for sid, sdata in STUDENTS.items():
        student_node = f"学生_{sid}_{sdata['name']}"
        kg.add_triple(student_node, "是学生", sdata["name"])

        # 选课程关系
        for course, score in sdata["courses"].items():
            course_node = f"课程_{course}"
            kg.add_triple(student_node, "选修", course_node)
            kg.add_triple(course_node, "属于课程", course)

            # 成绩等级
            if score >= 90:
                grade = "优秀"
            elif score >= 80:
                grade = "良好"
            elif score >= 60:
                grade = "及格"
            else:
                grade = "不及格"
            grade_node = f"成绩_{grade}"
            kg.add_triple(student_node, f"在{course}获得", grade_node)

            # 挂科关系
            if score < 60:
                kg.add_triple(student_node, "挂科", course_node)

        # 挂科数量
        kg.add_triple(student_node, "挂科门数", str(sdata["failed_courses"]))
        kg.add_triple(student_node, "挂科学分", str(sdata["failed_credits"]))
        kg.add_triple(student_node, "缺勤率", f"{sdata['absence_rate']*100:.0f}%")
        kg.add_triple(student_node, "绩点", str(sdata["gpa"]))

    # 课程先修关系（领域知识）
    for course, prereqs in COURSE_PREREQUISITES.items():
        for prereq in prereqs:
            kg.add_triple(f"课程_{course}", "先修要求", f"课程_{prereq}")

    # 预警触发规则（图上的推理规则）
    # 规则A：挂科门数≥2 -> 黄色预警
    # 规则B：挂科学分≥10 -> 红色预警
    # 规则C：缺勤率≥40% -> 红色预警
    # 规则D：绩点≤1.0 -> 红色预警
    # 规则E：先修课挂科 -> 后续课程风险（多跳推理）

    return kg


def infer_warning_via_kg(kg, sid, sdata):
    """基于知识图谱进行推理"""
    student_node = f"学生_{sid}_{sdata['name']}"
    triggered = []

    # 规则A：挂科门数≥2
    failed_courses = kg.query(head=student_node, relation="挂科")
    if len(failed_courses) >= 2:
        triggered.append({
            "rule": "KG-R1",
            "path": f"学生 -[挂科]-> 课程 (共{len(failed_courses)}门)",
            "conclusion": "YELLOW",
            "reason": f"图遍历发现挂科课程{len(failed_courses)}门≥2"
        })

    # 规则B：挂科学分≥10
    if sdata["failed_credits"] >= 10:
        triggered.append({
            "rule": "KG-R2",
            "path": f"学生 -[挂科学分]-> {sdata['failed_credits']}",
            "conclusion": "RED",
            "reason": f"挂科学分{sdata['failed_credits']}≥10"
        })

    # 规则C：缺勤率≥40%
    if sdata["absence_rate"] >= 0.4:
        triggered.append({
            "rule": "KG-R3",
            "path": f"学生 -[缺勤率]-> {sdata['absence_rate']*100:.0f}%",
            "conclusion": "RED",
            "reason": f"缺勤率{sdata['absence_rate']*100:.0f}%≥40%"
        })

    # 多跳推理：先修课挂科 -> 后续课程风险
    failed_course_names = [tc for _, _, tc in failed_courses]
    for fc in failed_course_names:
        # 找哪些课程以挂科课程为先修
        downstream = kg.query(relation="先修要求", tail=fc)
        for ds_head, _, ds_tail in downstream:
            triggered.append({
                "rule": "KG-R4 (多跳推理)",
                "path": f"学生挂科{fc} -> {ds_head}先修要求{fc} -> {ds_head}有风险",
                "conclusion": "YELLOW",
                "reason": f"先修课{fc}挂科，后续课程{ds_head}学习风险升高"
            })

    # 取最高等级
    if any(t["conclusion"] == "RED" for t in triggered):
        final_level = "RED"
    elif any(t["conclusion"] == "YELLOW" for t in triggered):
        final_level = "YELLOW"
    elif triggered:
        final_level = "BLUE"
    else:
        final_level = "NORMAL"

    return final_level, triggered


def run_kg_inference():
    """运行知识图谱推理"""
    kg = build_student_knowledge_graph()

    print("\n" + "=" * 60)
    print("【方法二：知识图谱 / 语义网络推理】")
    print("=" * 60)

    # 输出图谱统计
    print(f"\n知识图谱统计：")
    print(f"  实体数量：{len(kg.entities)}")
    print(f"  三元组数量：{len(kg.triples)}")

    # 展示部分三元组
    print(f"\n部分三元组示例：")
    for h, r, t in kg.triples[:8]:
        print(f"  ({h}) -[{r}]-> ({t})")

    results = {}
    for sid, sdata in STUDENTS.items():
        level, triggered = infer_warning_via_kg(kg, sid, sdata)
        results[sid] = {
            "name": sdata["name"],
            "level": level,
            "level_name": WARNING_LEVELS[level],
            "triggered": triggered
        }

        print(f"\n学生：{sdata['name']}（学号：{sid}）")
        print(f"  图谱推理结果：{WARNING_LEVELS[level]}")
        if triggered:
            for t in triggered:
                print(f"    - [{t['rule']}] {t['reason']}")
                print(f"      路径：{t['path']}")
        else:
            print(f"  无风险路径，学业正常")

    return kg, results


if __name__ == "__main__":
    run_kg_inference()
