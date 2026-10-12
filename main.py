# -*- coding: utf-8 -*-
"""
学生学业预警推理系统 - 主程序
对比两种知识表示方法：产生式规则 vs 知识图谱

演示流程对应四项任务要求：
  要求1 → analysis.compare_methods_detail()：两种方法核心逻辑/优缺点/适用场景对比
  要求2 → analysis.industry_case_study()：高校学业预警行业案例落地流程
  要求3 → knowledge_graph.demo_path_reasoning()：小型推理任务演示（路径查询推理）
  要求4 → analysis.limitations_and_future()：现存局限与未来发展方向分析
"""

import json
import time
from data import STUDENTS, WARNING_LEVELS
from rule_based_engine import run_rule_inference
from knowledge_graph import run_kg_inference, demo_path_reasoning
from analysis import (
    compare_methods_detail,
    industry_case_study,
    limitations_and_future,
)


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
    print("注：差异源于图谱多跳推理能发现规则未覆盖的先修风险传导。")


def performance_test():
    """性能对比测试（抑制推理过程中的打印输出，仅测纯推理耗时）"""
    import io
    import contextlib

    print("\n" + "=" * 60)
    print("【性能测试：推理耗时对比】")
    print("=" * 60)

    iterations = 1000

    # 规则推理耗时（静默执行）
    with contextlib.redirect_stdout(io.StringIO()):
        start = time.time()
        for _ in range(iterations):
            run_rule_inference()
        rule_time = (time.time() - start) / iterations

    # 知识图谱推理耗时（静默执行）
    with contextlib.redirect_stdout(io.StringIO()):
        start = time.time()
        for _ in range(iterations):
            run_kg_inference()
        kg_time = (time.time() - start) / iterations

    print(f"测试次数：每方法 {iterations} 次")
    print(f"规则推理单次耗时：{rule_time*1000:.4f} ms")
    print(f"知识图谱推理单次耗时：{kg_time*1000:.4f} ms")
    if rule_time > 0:
        print(f"规则推理速度是图谱的 {kg_time/rule_time:.1f} 倍")
    print("→ 规则法推理更快，图谱法以时间换取关联推理能力。")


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

    import os
    os.makedirs("output", exist_ok=True)
    with open("output/inference_results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存到 output/inference_results.json")


def main():
    print("=" * 60)
    print("  学生学业预警推理系统")
    print("  知识表示与推理课程演示")
    print("=" * 60)
    print("演示涵盖四项任务要求：")
    print("  ① 两种知识表示方法核心逻辑对比")
    print("  ② 行业案例落地流程")
    print("  ③ 小型推理任务演示")
    print("  ④ 局限性与未来发展方向")

    # === 要求1：方法优缺点对比 ===
    compare_methods_detail()

    # === 要求2：行业案例落地流程 ===
    industry_case_study()

    # 方法一：规则推理（实证演示）
    rule_results = run_rule_inference()

    # 方法二：知识图谱推理（实证演示）
    kg, kg_results = run_kg_inference()

    # === 要求3：小型推理任务演示 ===
    demo_path_reasoning(kg)

    # 对比两种方法推理结果
    compare_methods(rule_results, kg_results)

    # 性能测试
    performance_test()

    # === 要求4：局限性与未来方向 ===
    limitations_and_future()

    # 保存结果
    save_results(rule_results, kg_results)

    print("\n" + "=" * 60)
    print("演示完成！四项任务要求均已覆盖。")
    print("=" * 60)


if __name__ == "__main__":
    main()
