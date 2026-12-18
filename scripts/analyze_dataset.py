
# scripts/analyze_dataset.py
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data/processed/jobs_clean.jsonl"
DICT_FILE = ROOT / "config/skill_dictionary.json"

OUT_JSON = ROOT / "data/processed/dataset_statistics.json"
FIG_DIR = ROOT / "results/figures"


def load_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_dictionary():
    return json.loads(DICT_FILE.read_text(encoding="utf-8-sig"))


def count_field(rows, field):
    counter = Counter()
    for row in rows:
        value = str(row.get(field, "")).strip()
        if value:
            counter[value] += 1
    return counter


def save_bar(counter, title, filename, top_n=15):
    if not counter:
        return

    items = counter.most_common(top_n)
    labels = [x[0] for x in items][::-1]
    values = [x[1] for x in items][::-1]

    plt.figure(figsize=(10, max(5, len(labels) * 0.35)))
    plt.barh(labels, values)
    plt.title(title)
    plt.xlabel("岗位数量")
    plt.tight_layout()
    plt.savefig(FIG_DIR / filename, dpi=180)
    plt.close()


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl(DATA_FILE)
    dictionary = load_dictionary()

    relevant = [
        r for r in rows
        if r.get("relevance_status") == "relevant"
    ]
    review = [
        r for r in rows
        if r.get("relevance_status") == "review"
    ]

    city_counter = count_field(rows, "city")
    education_counter = count_field(rows, "education")
    experience_counter = count_field(rows, "experience")
    type_counter = count_field(rows, "recruit_type")

    skill_counts = Counter()
    skill_category_counts = Counter()

    for row in rows:
        text = str(row.get("jd_text", "")).lower()

        for category, skills in dictionary["categories"].items():
            for skill, aliases in skills.items():
                if any(alias.lower() in text for alias in aliases):
                    skill_counts[skill] += 1
                    skill_category_counts[category] += 1

    total = len(rows)
    skill_frequency = {
        skill: {
            "count": count,
            "rate": round(count / total, 4) if total else 0
        }
        for skill, count in skill_counts.most_common()
    }

    statistics = {
        "total_clean_records": total,
        "confirmed_relevant": len(relevant),
        "needs_review": len(review),
        "city_distribution": dict(city_counter.most_common()),
        "education_distribution": dict(education_counter.most_common()),
        "experience_distribution": dict(experience_counter.most_common()),
        "recruit_type_distribution": dict(type_counter.most_common()),
        "skill_frequency": skill_frequency,
        "skill_category_frequency": dict(skill_category_counts.most_common()),
        "skill_frequency_denominator": total,
        "notes": [
            "技能频率按包含该技能的岗位数统计。",
            "技能覆盖率分母为全部清洗保留记录。",
            "技能词典匹配属于初步统计，不等于人工确认的技能要求。"
        ]
    }

    OUT_JSON.write_text(
        json.dumps(statistics, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    save_bar(city_counter, "招聘城市分布", "city_distribution.png")
    save_bar(education_counter, "学历要求分布", "education_distribution.png")
    save_bar(experience_counter, "工作经验要求分布", "experience_distribution.png")
    save_bar(type_counter, "招聘类型分布", "recruit_type_distribution.png")
    save_bar(skill_counts, "网络安全岗位技能频率", "skill_frequency.png", 20)
    save_bar(skill_category_counts, "技能类别分布", "skill_category_distribution.png")

    print("数据统计完成")
    print(f"清洗保留记录：{total}")
    print(f"明确相关岗位：{len(relevant)}")
    print(f"待复核岗位：{len(review)}")
    print(f"识别技能种类：{len(skill_counts)}")
    print(f"统计文件：{OUT_JSON}")
    print(f"图表目录：{FIG_DIR}")


if __name__ == "__main__":
    main()
