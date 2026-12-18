
# scripts/clean_jobs.py
from __future__ import annotations

import csv
import hashlib
import html
import json
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]

RAW_FILE = ROOT / "data/raw/jobs_raw.jsonl"
CLEAN_FILE = ROOT / "data/processed/jobs_clean.jsonl"
CSV_FILE = ROOT / "data/processed/jobs_clean.csv"

DEDUP_FILE = ROOT / "data/interim/jobs_deduplicated.jsonl"
EXCLUDED_FILE = ROOT / "data/interim/jobs_excluded.jsonl"
REVIEW_FILE = ROOT / "data/interim/jobs_review.jsonl"
REPORT_FILE = ROOT / "data/interim/cleaning_report.json"

MIN_TEXT_LENGTH = 30

POSITIVE_TITLE = [
    "网络安全", "信息安全", "安全工程师", "安全运营",
    "安全分析师", "安全运维", "渗透测试", "应用安全",
    "安全开发", "漏洞研究", "应急响应", "威胁分析",
    "云安全", "数据安全", "工控安全", "工业控制安全",
    "AI安全", "大模型安全", "网络攻防", "红队", "蓝队",
    "security engineer", "cyber security", "cybersecurity",
    "penetration tester", "application security",
    "security analyst", "security operations"
]

POSITIVE_BODY = [
    "网络安全", "信息安全", "渗透测试", "漏洞挖掘",
    "漏洞扫描", "安全运营", "安全事件响应", "应急响应",
    "威胁情报", "安全监控", "入侵检测", "入侵防御",
    "防火墙", "网络隔离", "网络分区", "零信任",
    "应用安全", "代码审计", "安全开发", "云安全",
    "容器安全", "数据安全", "工控安全", "工业控制系统",
    "OT安全", "IEC 62443", "SOC", "SIEM", "IDS", "IPS",
    "OWASP", "NIST", "CISSP", "Burp Suite", "Nessus",
    "Metasploit", "漏洞管理", "安全基线", "攻防演练",
    "security operations", "incident response",
    "penetration testing", "vulnerability", "firewall",
    "threat intelligence", "security monitoring",
    "application security", "cloud security"
]

NEGATIVE_CONTEXT = [
    "食品安全", "药品安全", "医疗安全", "生产安全",
    "消防安全", "交通安全", "施工安全", "安全生产",
    "质量安全", "食品质量", "药物安全"
]

CONTENT_SAFETY_TERMS = [
    "内容审核", "内容治理", "社区审核", "图文审核",
    "视频审核", "直播审核", "舆情审核", "内容标注"
]

FIELD_ALIASES = {
    "job_id": ["job_id", "id", "position_id", "positionId"],
    "company": ["company", "company_name", "companyName",
                "employer", "brand_name"],
    "title": ["title", "job_title", "position_name",
              "positionName", "name"],
    "city": ["city", "location", "work_city", "workCity"],
    "recruit_type": ["recruit_type", "type", "job_type",
                     "employment_type"],
    "education": ["education", "degree", "education_requirement"],
    "experience": ["experience", "work_years", "experience_requirement"],
    "description": ["description", "job_description",
                    "responsibilities", "job_content"],
    "requirements": ["requirements", "requirement",
                     "qualifications", "job_requirements"],
    "source": ["source", "source_name", "platform"],
    "source_url": ["source_url", "url", "job_url", "detail_url"]
}

TEXT_FIELDS = [
    "description", "requirements", "responsibilities",
    "qualifications", "job_content", "job_description"
]

PII_PATTERNS = {
    "phone": re.compile(
        r"(?<!\d)(?:\+?86[- ]?)?1[3-9]\d{9}(?!\d)"
    ),
    "email": re.compile(
        r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"
    ),
    "id_card": re.compile(
        r"(?<!\d)\d{17}[\dXx](?!\d)"
    ),
    "qq": re.compile(
        r"(?i)(?:QQ|qq号|联系QQ|企鹅号)\s*[:：]?\s*\d{5,12}"
    ),
    "wechat": re.compile(
        r"(?i)(?:微信|微信号|WeChat|wechat)\s*[:：]?\s*[A-Za-z][-_A-Za-z0-9]{5,19}"
    )
}


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"找不到原始数据文件：{path}")

    rows = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"[警告] 第 {line_no} 行 JSON 无法解析：{exc}")
                continue

            if isinstance(obj, dict):
                rows.append(obj)

    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def first_value(obj: dict, names: list[str], default: Any = "") -> Any:
    for name in names:
        value = obj.get(name)
        if value is not None and value != "":
            return value
    return default


def find_nested_value(obj: dict, names: list[str]) -> Any:
    value = first_value(obj, names, None)
    if value is not None:
        return value

    for key in ("job", "data", "position", "result", "detail"):
        nested = obj.get(key)
        if isinstance(nested, dict):
            value = first_value(nested, names, None)
            if value is not None:
                return value

    return None


def clean_text(value: Any) -> str:
    if value is None:
        return ""

    if isinstance(value, list):
        value = "\n".join(str(x) for x in value)
    elif isinstance(value, dict):
        value = json.dumps(value, ensure_ascii=False)

    text = html.unescape(str(value))
    text = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def redact_text(text: str) -> tuple[str, dict]:
    counts = Counter()

    for name, pattern in PII_PATTERNS.items():
        matches = list(pattern.finditer(text))
        counts[name] += len(matches)
        text = pattern.sub(f"[{name.upper()}_REDACTED]", text)

    return text, dict(counts)


def normalize_for_hash(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[，。；：、,.!?！？（）()【】\[\]\"'“”‘’]", "", text)
    return text


def sha256_text(text: str) -> str:
    return hashlib.sha256(
        normalize_for_hash(text).encode("utf-8")
    ).hexdigest()


def contains_any(text: str, words: list[str]) -> list[str]:
    lower = text.lower()
    return [word for word in words if word.lower() in lower]


def relevance_check(title: str, body: str) -> tuple[str, int, list[str]]:
    title_hits = contains_any(title, POSITIVE_TITLE)
    body_hits = contains_any(body, POSITIVE_BODY)
    negative_hits = contains_any(body + " " + title, NEGATIVE_CONTEXT)
    content_hits = contains_any(body + " " + title, CONTENT_SAFETY_TERMS)

    score = len(title_hits) * 4 + min(len(body_hits), 10)
    reasons = []

    if title_hits:
        reasons.append("标题命中：" + "、".join(title_hits[:8]))

    if body_hits:
        reasons.append("正文命中：" + "、".join(body_hits[:12]))

    if negative_hits:
        reasons.append("负向语境：" + "、".join(negative_hits))

    if content_hits:
        reasons.append("内容审核相关：" + "、".join(content_hits))

    # 标题明确为网络安全相关岗位，且正文有技术证据
    if title_hits and body_hits:
        return "relevant", score, reasons

    # 正文存在明确安全技术词，但标题不明确
    if body_hits and not negative_hits:
        return "review", score, reasons

    # 标题明确相关，但正文缺乏技术信息
    if title_hits:
        return "review", score, reasons

    # 只有内容审核语境且缺少网络安全技术证据
    if content_hits and not body_hits:
        return "excluded", score, reasons

    # 明确属于其他安全领域
    if negative_hits and not body_hits:
        return "excluded", score, reasons

    return "excluded", score, reasons or ["未发现网络安全相关证据"]


def extract_record(raw: dict) -> dict:
    record = {}

    for field, aliases in FIELD_ALIASES.items():
        value = find_nested_value(raw, aliases)
        record[field] = clean_text(value)

    # 部分采集结果可能把 JD 正文放在单独字段
    if not record["description"]:
        record["description"] = clean_text(
            first_value(raw, ["jd_text", "content", "text"], "")
        )

    if not record["requirements"]:
        record["requirements"] = clean_text(
            first_value(raw, ["job_requirements", "requirement_text"], "")
        )

    body = "\n".join(
        x for x in [record["description"], record["requirements"]]
        if x
    )

    # 如果 description 和 requirements 都没有，尝试从完整正文读取
    if not body:
        body = clean_text(first_value(raw, ["jd", "detail_text"], ""))

    redacted_counts = Counter()
    for field in ("description", "requirements"):
        record[field], counts = redact_text(record[field])
        redacted_counts.update(counts)

    record["jd_text"] = "\n".join(
        x for x in [record["description"], record["requirements"]]
        if x
    )

    record["pii_redaction_counts"] = dict(redacted_counts)
    record["jd_characters"] = len(record["jd_text"])
    record["raw_record"] = raw

    return record


def main():
    print("开始清洗网络安全招聘 JD……")

    raw_rows = load_jsonl(RAW_FILE)
    print(f"读取原始记录：{len(raw_rows)}")

    records = []
    excluded = []
    review = []

    id_seen = set()
    exact_seen = {}
    company_title_seen = {}

    exact_duplicate_count = 0
    near_duplicate_count = 0
    pii_total = Counter()

    for index, raw in enumerate(raw_rows, 1):
        record = extract_record(raw)

        job_id = record["job_id"]
        if not job_id:
            job_id = f"missing_id_{index}"
            record["job_id"] = job_id

        if job_id in id_seen:
            exact_duplicate_count += 1
            record["exclusion_reason"] = "重复 job_id"
            excluded.append(record)
            continue

        id_seen.add(job_id)

        if record["jd_characters"] < MIN_TEXT_LENGTH:
            record["exclusion_reason"] = "JD 正文长度不足"
            excluded.append(record)
            continue

        status, score, reasons = relevance_check(
            record["title"], record["jd_text"]
        )

        record["relevance_status"] = status
        record["relevance_score"] = score
        record["relevance_reasons"] = reasons

        full_hash = sha256_text(
            record["company"] + record["title"] + record["jd_text"]
        )

        if full_hash in exact_seen:
            exact_duplicate_count += 1
            record["duplicate_of"] = exact_seen[full_hash]
            record["exclusion_reason"] = "公司、岗位和正文完全重复"
            excluded.append(record)
            continue

        exact_seen[full_hash] = job_id

        company_key = normalize_for_hash(record["company"])
        title_key = normalize_for_hash(record["title"])
        group_key = (company_key, title_key)

        record["duplicate_of"] = None
        record["near_duplicate"] = False

        if company_key and title_key and group_key in company_title_seen:
            previous = company_title_seen[group_key]
            similarity = SequenceMatcher(
                None,
                normalize_for_hash(record["jd_text"]),
                normalize_for_hash(previous["jd_text"])
            ).ratio()

            if similarity >= 0.90:
                record["near_duplicate"] = True
                record["duplicate_of"] = previous["job_id"]
                record["duplicate_similarity"] = round(similarity, 4)
                near_duplicate_count += 1
                review.append(record)

        else:
            company_title_seen[group_key] = record

        pii_total.update(record["pii_redaction_counts"])

        if status == "relevant":
            records.append(record)
        elif status == "review":
            review.append(record)
            records.append(record)
        else:
            record["exclusion_reason"] = "网络安全岗位相关性不足"
            excluded.append(record)

    # 只保留可用于统计的岗位主记录。
    # review 岗位保留在 clean 数据中，并通过 relevance_status 区分。
    deduplicated = records

    write_jsonl(CLEAN_FILE, records)
    write_jsonl(DEDUP_FILE, deduplicated)
    write_jsonl(EXCLUDED_FILE, excluded)
    write_jsonl(REVIEW_FILE, review)

    csv_fields = [
        "job_id", "company", "title", "city", "recruit_type",
        "education", "experience", "description", "requirements",
        "jd_text", "source", "source_url", "relevance_status",
        "relevance_score", "relevance_reasons",
        "pii_redaction_counts", "duplicate_of", "near_duplicate",
        "duplicate_similarity", "jd_characters"
    ]

    with CSV_FILE.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()

        for row in records:
            out = {}
            for field in csv_fields:
                value = row.get(field, "")
                if isinstance(value, (dict, list)):
                    value = json.dumps(value, ensure_ascii=False)
                out[field] = value
            writer.writerow(out)

    relevant_count = sum(
        x["relevance_status"] == "relevant" for x in records
    )
    review_count = sum(
        x["relevance_status"] == "review" for x in records
    )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_count": len(raw_rows),
        "exact_duplicate_count": exact_duplicate_count,
        "near_duplicate_count": near_duplicate_count,
        "relevant_count": relevant_count,
        "review_count": review_count,
        "excluded_count": len(excluded),
        "output_count": len(records),
        "pii_redaction_counts": dict(pii_total),
        "relevance_distribution": {
            "relevant": relevant_count,
            "review": review_count,
            "excluded": len(excluded)
        },
        "quality": {
            "average_jd_characters": round(
                sum(x["jd_characters"] for x in records) / len(records), 2
            ) if records else 0,
            "minimum_jd_characters": min(
                (x["jd_characters"] for x in records), default=0
            ),
            "maximum_jd_characters": max(
                (x["jd_characters"] for x in records), default=0
            )
        },
        "notes": [
            "原始数据未修改。",
            "review 记录保留在 jobs_clean.jsonl 中。",
            "疑似重复记录进入人工复核列表，不自动删除。",
            "自动脱敏可能存在误报，发布前应抽样检查。",
            "本报告中的 output_count 包含 relevant 和 review。"
        ]
    }

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("\n清洗完成")
    print(f"原始记录：{len(raw_rows)}")
    print(f"保留记录：{len(records)}")
    print(f"明确相关：{relevant_count}")
    print(f"待人工复核：{review_count}")
    print(f"排除记录：{len(excluded)}")
    print(f"完全重复：{exact_duplicate_count}")
    print(f"疑似重复：{near_duplicate_count}")
    print(f"脱敏命中：{sum(pii_total.values())}")
    print(f"\n输出文件：{CLEAN_FILE}")
    print(f"输出文件：{CSV_FILE}")
    print(f"报告文件：{REPORT_FILE}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n清洗程序发生错误：{exc}")
        raise
