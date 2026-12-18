
# scripts/build_annotation.py
from __future__ import annotations

import csv
import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/processed/jobs_clean.jsonl"
OUT_DIR = ROOT / "data/annotation"

RANDOM_SEED = 42
TARGET_ANNOTATIONS = 60
DEVELOPMENT_SIZE = 20


def load_rows():
    rows = []
    with INPUT.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row.get("relevance_status") == "relevant":
                    rows.append(row)
    return rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = load_rows()
    random.Random(RANDOM_SEED).shuffle(rows)

    selected = rows[:TARGET_ANNOTATIONS]
    development = selected[:min(DEVELOPMENT_SIZE, len(selected))]
    test = selected[len(development):]

    fields = [
        "job_id", "company", "title", "jd_text",
        "gold_skills", "gold_education", "gold_experience",
        "annotation_notes"
    ]

    def export(path, data):
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()

            for row in data:
                writer.writerow({
                    "job_id": row.get("job_id", ""),
                    "company": row.get("company", ""),
                    "title": row.get("title", ""),
                    "jd_text": row.get("jd_text", ""),
                    "gold_skills": "",
                    "gold_education": "",
                    "gold_experience": "",
                    "annotation_notes": ""
                })

    export(OUT_DIR / "annotation_template.csv", selected)
    export(OUT_DIR / "development_set.csv", development)
    export(OUT_DIR / "test_set.csv", test)

    # gold_labels.csv 先生成表头和空白标注行。
    # 人工标注完成后再用于评估，禁止用模型结果自动填充真值。
    gold_fields = [
        "job_id", "gold_skills", "annotator",
        "review_status", "notes"
    ]

    with (OUT_DIR / "gold_labels.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=gold_fields)
        writer.writeheader()
        for row in test:
            writer.writerow({
                "job_id": row.get("job_id", ""),
                "gold_skills": "",
                "annotator": "",
                "review_status": "pending",
                "notes": ""
            })

    report = {
        "random_seed": RANDOM_SEED,
        "eligible_relevant_count": len(rows),
        "selected_count": len(selected),
        "development_count": len(development),
        "test_count": len(test),
        "manual_annotation_required": True,
        "instruction": (
            "gold_skills 必须由人工根据 JD 正文填写，"
            "多个技能使用英文分号分隔，不能复制模型预测结果。"
        )
    }

    (OUT_DIR / "annotation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("人工标注集创建完成")
    print(f"可用明确相关岗位：{len(rows)}")
    print(f"抽样总数：{len(selected)}")
    print(f"开发集：{len(development)}")
    print(f"测试集：{len(test)}")
    print(f"标注目录：{OUT_DIR}")


if __name__ == "__main__":
    main()
