
# scripts/extract_regex.py
from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/annotation/test_set.csv"
DICT_FILE = ROOT / "config/skill_dictionary.json"
OUTPUT = ROOT / "results/regex/regex_predictions.jsonl"

def load_dictionary():
    return json.loads(DICT_FILE.read_text(encoding="utf-8-sig"))

def load_jobs():
    with INPUT.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def compile_pattern(alias):
    # 对英文缩写和工具名称增加边界，避免把 IDS 匹配到普通单词内部。
    if re.fullmatch(r"[A-Za-z0-9+#. -]+", alias):
        escaped = re.escape(alias.strip())
        return re.compile(
            rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])",
            re.I
        )

    return re.compile(re.escape(alias), re.I)

def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    dictionary = load_dictionary()
    jobs = load_jobs()

    existing = set()

    if OUTPUT.exists():
        with OUTPUT.open("r", encoding="utf-8-sig") as f:
            for line in f:
                if line.strip():
                    existing.add(json.loads(line).get("job_id"))

    with OUTPUT.open("a", encoding="utf-8") as out:
        for index, job in enumerate(jobs, 1):
            job_id = job.get("job_id", "")

            if job_id in existing:
                continue

            text = job.get("jd_text", "")
            skills = []

            for category, category_skills in dictionary["categories"].items():
                for skill_name, aliases in category_skills.items():
                    evidence = []

                    for alias in aliases:
                        pattern = compile_pattern(alias)

                        for match in pattern.finditer(text):
                            evidence.append(match.group(0))

                    if evidence:
                        skills.append({
                            "name": skill_name,
                            "category": category,
                            "evidence": list(dict.fromkeys(evidence))
                        })

            record = {
                "job_id": job_id,
                "method": "regex",
                "skills": skills,
                "json_valid": True,
                "generated_at": datetime.now(timezone.utc).isoformat()
            }

            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"[{index}/{len(jobs)}] 完成：{job_id}")

    print(f"\n正则抽取完成：{OUTPUT}")

if __name__ == "__main__":
    main()