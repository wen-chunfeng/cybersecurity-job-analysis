
# scripts/validate_project.py
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CHECKS = {
    "原始 JD": ROOT / "data/raw/jobs_raw.jsonl",
    "采集汇总": ROOT / "data/raw/collection_summary.json",
    "清洗 JD": ROOT / "data/processed/jobs_clean.jsonl",
    "清洗 CSV": ROOT / "data/processed/jobs_clean.csv",
    "清洗报告": ROOT / "data/interim/cleaning_report.json",
    "数据统计": ROOT / "data/processed/dataset_statistics.json",
    "人工标注模板": ROOT / "data/annotation/annotation_template.csv",
    "开发集": ROOT / "data/annotation/development_set.csv",
    "测试集": ROOT / "data/annotation/test_set.csv",
    "人工真值": ROOT / "data/annotation/gold_labels.csv",
    "LLM 预测": ROOT / "results/llm/llm_predictions.jsonl",
    "正则预测": ROOT / "results/regex/regex_predictions.jsonl",
    "效果评估": ROOT / "results/evaluation/evaluation_report.json",
    "聚类报告": ROOT / "results/clustering/clustering_report.json",
    "参考文献": ROOT / "report/references.md",
    "报告大纲": ROOT / "report/report_outline.md",
    "README": ROOT / "README.md"
}

def read_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path} 第 {line_no} 行解析失败：{exc}"
                )
    return rows

def main():
    print("=" * 55)
    print("网络安全招聘岗位分析项目验收")
    print("=" * 55)

    passed = 0
    missing = []

    for name, path in CHECKS.items():
        exists = path.exists()
        print(f"[{'通过' if exists else '未完成'}] {name}: {path}")

        if exists:
            passed += 1
        else:
            missing.append(name)

    print("\n文件检查：")
    print(f"已完成：{passed}")
    print(f"未完成：{len(missing)}")

    raw_path = ROOT / "data/raw/jobs_raw.jsonl"
    clean_path = ROOT / "data/processed/jobs_clean.jsonl"

    if raw_path.exists():
        raw_rows = read_jsonl(raw_path)
        print(f"\n原始记录数量：{len(raw_rows)}")

    if clean_path.exists():
        clean_rows = read_jsonl(clean_path)
        ids = [
            row.get("job_id")
            for row in clean_rows
            if row.get("job_id")
        ]

        print(f"清洗记录数量：{len(clean_rows)}")
        print(f"岗位 ID 数量：{len(ids)}")
        print(f"唯一岗位 ID：{len(set(ids))}")
        print(f"重复岗位 ID：{len(ids) - len(set(ids))}")

        relevant = sum(
            row.get("relevance_status") == "relevant"
            for row in clean_rows
        )
        review = sum(
            row.get("relevance_status") == "review"
            for row in clean_rows
        )

        print(f"明确相关岗位：{relevant}")
        print(f"待人工复核岗位：{review}")

    if missing:
        print("\n尚未完成的内容：")
        for item in missing:
            print(" -", item)
    else:
        print("\n所有预期文件均已生成。")

    print("\n注意：文件存在不代表实验结果有效。")
    print("人工标注、模型运行和评估指标仍需检查实际内容。")

if __name__ == "__main__":
    main()