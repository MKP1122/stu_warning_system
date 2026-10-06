# -*- coding: utf-8 -*-
"""
学生学业预警推理系统 - 主程序
对比两种知识表示方法：产生式规则 vs 知识图谱
"""

import json
import time
from data import STUDENTS, WARNING_LEVELS
from rule_based_engine import run_rule_inference
from knowledge_graph import run_kg_inference


def compare_methods(rule_results, kg_results):
    """对比两种方法的推理结果"""
    print("\n" + "=" * 60)
    print("【两种知识表示方法推理结果对比】")
    print("=" * 60)
    print(f"{'学生':<8} {'规则推理结果':<20} {'图谱推理结果':<20} {'一致性':<8}")
    print("-" * 60)

    consistent = 0
    total = len(STUDENTS)

    for sid in STUDENTS:
        name = STUDENTS[sid]["name"]
        r_level = rule_results[sid]["level"]
        k_level = kg_results[sid]["level"]
        match = "一致" if r_level == k_level else "有差异"
        if r_level == k_level:
            consistent += 1
        print(f"{name:<8} {WARNING_LEVELS[r_level]:<20} {WARNING_LEVELS[k_level]:<20} {match:<8}")

    print("-" * 60)
    print(f"一致性：{consistent}/{total} = {consistent/total*100:.0f}%")


def performance_test():
    """性能对比测试"""
    print("\n" + "=" * 60)
    print("【性能测试：推理耗时对比】")
    print("=" * 60)

    # 规则推理耗时
    start = time.time()
    for _ in range(1000):
        run_rule_inference()
    rule_time = (time.time() - start) / 1000

    # 知识图谱推理耗时
    start = time.time()
    for _ in range(1000):
        run_kg_inference()
    kg_time = (time.time() - start) / 1000

    print(f"规则推理单次耗时：{rule_time*1000:.4f} ms")
    print(f"知识图谱推理单次耗时：{kg_time*1000:.4f} ms")
    print(f"规则推理速度是图谱的 {kg_time/rule_time:.1f} 倍")


def save_results(rule_results, kg_results):
    """保存结果到JSON"""
    output = {
        "rule_based": {},
        "knowledge_graph": {}
    }

    for sid in rule_results:
        output["rule_based"][sid] = {
            "name": rule_results[sid]["name"],
            "level": rule_results[sid]["level"],
            "level_name": rule_results[sid]["level_name"],
            "fired_rule_count": len(rule_results[sid]["fired_rules"]),
            "top_rule": rule_results[sid]["top_rule"]["description"]
        }

    for sid in kg_results:
        output["knowledge_graph"][sid] = {
            "name": kg_results[sid]["name"],
            "level": kg_results[sid]["level"],
            "level_name": kg_results[sid]["level_name"],
            "triggered_count": len(kg_results[sid]["triggered"])
        }

    with open("output/inference_results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存到 output/inference_results.json")


def main():
    print("=" * 60)
    print("  学生学业预警推理系统")
    print("  知识表示与推理课程演示")
    print("=" * 60)

    # 方法一：规则推理
    rule_results = run_rule_inference()

    # 方法二：知识图谱推理
    kg, kg_results = run_kg_inference()

    # 对比
    compare_methods(rule_results, kg_results)

    # 性能测试
    performance_test()

    # 保存结果
    save_results(rule_results, kg_results)

    print("\n" + "=" * 60)
    print("演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
