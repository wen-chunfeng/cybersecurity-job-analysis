
# scripts/evaluate.py
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from sklearn.metrics import (
    precision_recall_fscore_support
)

ROOT = Path(__file__).resolve().parents[1]

GOLD_FILE = ROOT / "data/annotation/gold_labels.csv"
LLM_FILE = ROOT / "results/llm/llm_predictions.jsonl"
REGEX_FILE = ROOT / "results/regex/regex_predictions.jsonl"

OUT_DIR = ROOT / "results/evaluation"

def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def read_jsonl(path):
    rows = {}
    if not path.exists():
        return rows

    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[row["job_id"]] = row

    return rows

def parse_skills(value):
    return {
        x.strip()
        for x in str(value or "").split(";")
        if x.strip()
    }

def calculate_metrics(gold_map, prediction_map, method):
    y_true = []
    y_pred = []
    labels = sorted({
        skill
        for skills in gold_map.values()
        for skill in skills
    } | {
        skill
        for skills in prediction_map.values()
        for skill in skills
    })

    if not labels:
        raise ValueError("没有可评估的技能标签")

    for job_id in gold_map:
        gold = gold_map[job_id]
        pred = prediction_map.get(job_id, set())

        y_true.append([int(label in gold) for label in labels])
        y_pred.append([int(label in pred) for label in labels])

    micro = precision_recall_fscore_support(
        y_true, y_pred, average="micro", zero_division=0
    )

    macro = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    per_label = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )

    details = {}

    for i, label in enumerate(labels):
        details[label] = {
            "precision": float(per_label[0][i]),
            "recall": float(per_label[1][i]),
            "f1": float(per_label[2][i]),
            "support": int(per_label[3][i])
        }

    return {
        "method": method,
        "test_jobs": len(gold_map),
        "skill_labels": len(labels),
        "micro": {
            "precision": float(micro[0]),
            "recall": float(micro[1]),
            "f1": float(micro[2])
        },
        "macro": {
            "precision": float(macro[0]),
            "recall": float(macro[1]),
            "f1": float(macro[2])
        },
        "per_skill": details
    }

def prediction_map(rows):
    result = {}

    for job_id, row in rows.items():
        result[job_id] = {
            x.get("name", "").strip()
            for x in row.get("skills", [])
            if x.get("name")
        }

    return result

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    gold_rows = read_csv(GOLD_FILE)

    gold_map = {}
    pending = []

    for row in gold_rows:
        job_id = row.get("job_id", "").strip()
        skills = parse_skills(row.get("gold_skills", ""))

        if not job_id or not skills:
            pending.append(job_id)
            continue

        gold_map[job_id] = skills

    if pending:
        raise ValueError(
            f"人工真值尚未完整填写，未完成岗位数：{len(pending)}。"
            "请先填写 gold_labels.csv。"
        )

    llm_rows = read_jsonl(LLM_FILE)
    regex_rows = read_jsonl(REGEX_FILE)

    llm_map = prediction_map(llm_rows)
    regex_map = prediction_map(regex_rows)

    llm_metrics = calculate_metrics(
        gold_map, llm_map, "LLM"
    )
    regex_metrics = calculate_metrics(
        gold_map, regex_map, "Regex"
    )

    llm_valid = sum(
        bool(row.get("json_valid"))
        for row in llm_rows.values()
    )

    llm_valid_rate = (
        llm_valid / len(llm_rows)
        if llm_rows else 0
    )

    errors = []

    for job_id, gold in gold_map.items():
        for method, pred_map in (
            ("LLM", llm_map),
            ("Regex", regex_map)
        ):
            pred = pred_map.get(job_id, set())

            errors.append({
                "job_id": job_id,
                "method": method,
                "false_positive": sorted(pred - gold),
                "false_negative": sorted(gold - pred)
            })

    result = {
        "evaluation_protocol": {
            "same_test_set": True,
            "same_skill_dictionary": True,
            "gold_source": "人工标注 gold_labels.csv",
            "test_jobs": len(gold_map)
        },
        "llm": llm_metrics,
        "regex": regex_metrics,
        "llm_json_valid_rate": llm_valid_rate,
        "prediction_coverage": {
            "llm": len(llm_map),
            "regex": len(regex_map),
            "gold": len(gold_map)
        },
        "errors": errors
    }

    (OUT_DIR / "evaluation_report.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    with (OUT_DIR / "error_cases.jsonl").open(
        "w", encoding="utf-8"
    ) as f:
        for item in errors:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print("评估完成")
    print(f"测试岗位：{len(gold_map)}")
    print(f"LLM JSON 有效率：{llm_valid_rate:.4f}")
    print("LLM Micro F1：", round(llm_metrics["micro"]["f1"], 4))
    print("Regex Micro F1：", round(regex_metrics["micro"]["f1"], 4))
    print(f"报告：{OUT_DIR / 'evaluation_report.json'}")

if __name__ == "__main__":
    main()