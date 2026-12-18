
import csv
import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

BASE_FILE = ROOT / "data/processed/jobs_clean.jsonl"
REVIEW_FILE = ROOT / "data/interim/jobs_review.jsonl"
EXCEL_FILE = ROOT / "data/interim/jobs_manual_review.xlsx"

PROCESSED_DIR = ROOT / "data/processed"
REPORT_DIR = ROOT / "results/evaluation"
BACKUP_DIR = ROOT / "data/backups"

EXPECTED_BASE = 174
EXPECTED_INCLUDE = 62
EXPECTED_REVIEW_TOTAL = 147


PHONE_RE = re.compile(
    r"(?<!\d)1[3-9]\d{9}(?!\d)"
)
EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)
ID_RE = re.compile(
    r"(?<!\d)\d{17}[\dXx](?!\d)"
)


def read_jsonl(path):
    if not path.exists():
        raise FileNotFoundError(f"文件不存在：{path}")

    rows = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path.name} 第 {line_no} 行 JSON 无效：{exc}"
                )
    return rows


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )


def clean_text(value):
    if value is None:
        return ""

    text = str(value)
    text = PHONE_RE.sub("[手机号已脱敏]", text)
    text = EMAIL_RE.sub("[邮箱已脱敏]", text)
    text = ID_RE.sub("[身份证号已脱敏]", text)
    return text.strip()


def normalize(value):
    value = str(value or "").lower()
    value = re.sub(r"\s+", "", value)
    value = re.sub(r"[，。；：、,.!?！？:;（）()\[\]【】\-_/]", "", value)
    return value


def remove_private_fields(value):
    """递归移除 raw_record，保留其余业务字段。"""
    if isinstance(value, dict):
        return {
            k: remove_private_fields(v)
            for k, v in value.items()
            if k != "raw_record"
        }

    if isinstance(value, list):
        return [remove_private_fields(x) for x in value]

    return value


def body_of(row):
    for key in (
        "jd_text",
        "description",
        "content",
        "job_description",
        "text",
    ):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def get_identity(row):
    return str(row.get("job_id") or row.get("id") or "").strip()


def fingerprint(row):
    company = normalize(row.get("company"))
    title = normalize(row.get("title"))
    body = normalize(body_of(row))

    raw = company + "|" + title + "|" + body
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def flatten_for_csv(row):
    result = {}
    for key, value in row.items():
        if isinstance(value, (dict, list)):
            result[key] = json.dumps(
                value, ensure_ascii=False
            )
        else:
            result[key] = value
    return result


def main():
    print("=" * 60)
    print("人工复核合并程序")
    print("=" * 60)

    if not BASE_FILE.exists():
        raise FileNotFoundError(
            f"原清洗数据不存在：{BASE_FILE}"
        )

    if not REVIEW_FILE.exists():
        raise FileNotFoundError(
            f"待复核数据不存在：{REVIEW_FILE}"
        )

    if not EXCEL_FILE.exists():
        raise FileNotFoundError(
            f"人工审核 Excel 不存在：{EXCEL_FILE}"
        )

    base_rows = read_jsonl(BASE_FILE)
    review_rows = read_jsonl(REVIEW_FILE)

    df = pd.read_excel(EXCEL_FILE)

    required = {
        "job_id",
        "company",
        "title",
        "jd_text",
        "manual_decision",
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Excel 缺少必要列：{sorted(missing)}"
        )

    # 只把 borderline 作为用户明确标记的纳入项。
    decisions = (
        df["manual_decision"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    include_df = df[decisions == "borderline"].copy()
    blank_count = int((decisions == "").sum())

    print(f"原清洗数据：{len(base_rows)}")
    print(f"待复核数据：{len(review_rows)}")
    print(f"Excel 总记录：{len(df)}")
    print(f"标记纳入：{len(include_df)}")
    print(f"空白未处理：{blank_count}")

    if len(df) != EXPECTED_REVIEW_TOTAL:
        raise ValueError(
            f"Excel 应有 {EXPECTED_REVIEW_TOTAL} 条，"
            f"实际为 {len(df)} 条。请先检查文件。"
        )

    if len(include_df) != EXPECTED_INCLUDE:
        raise ValueError(
            f"预期纳入 {EXPECTED_INCLUDE} 条，"
            f"实际识别到 {len(include_df)} 条。"
            "程序已停止，避免错误合并。"
        )

    if blank_count != 85:
        raise ValueError(
            f"预期空白 85 条，实际为 {blank_count} 条。"
            "程序已停止，请检查 Excel。"
        )

    # jobs_clean.jsonl 当前包含：
    # 174 条明确相关岗位 + 147 条待复核岗位。
    # 合并前只保留明确相关岗位，待复核岗位由 Excel 决策处理。

    base_rows = [
        row for row in base_rows
        if str(row.get("relevance_status", "")).strip().lower()
        == "relevant"
    ]

    if len(base_rows) != EXPECTED_BASE:
        raise ValueError(
            f"筛选后的明确相关岗位应为 {EXPECTED_BASE} 条，"
            f"实际为 {len(base_rows)} 条。"
            "请检查 relevance_status 字段。"
        )

    review_by_id = {}
    for row in review_rows:
        job_id = get_identity(row)
        if job_id:
            review_by_id[job_id] = row

    selected = []
    missing_review_ids = []

    for _, excel_row in include_df.iterrows():
        job_id = str(excel_row["job_id"]).strip()

        if not job_id or job_id.lower() == "nan":
            raise ValueError("纳入记录中存在空 job_id。")

        source = review_by_id.get(job_id)

        if source is None:
            missing_review_ids.append(job_id)
            source = {}

        # 优先使用 review JSONL 的完整字段。
        record = dict(source)

        # Excel 中的审核表字段作为人工审核依据。
        for key in (
            "job_id",
            "company",
            "title",
            "relevance_reasons",
            "jd_text",
        ):
            value = excel_row.get(key)
            if pd.notna(value):
                record[key] = value

        record["job_id"] = job_id
        record["relevance_status"] = "relevant"
        record["manual_decision"] = "include"
        record["manual_review_source"] = (
            "jobs_manual_review.xlsx"
        )

        selected.append(record)

    if missing_review_ids:
        raise ValueError(
            "以下 Excel 岗位在 jobs_review.jsonl 中找不到，"
            "为避免丢失完整字段，程序停止：\n"
            + "\n".join(missing_review_ids[:20])
        )

    # 合并之前先备份。
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = BACKUP_DIR / f"merge_run_{timestamp}"
    backup.mkdir(parents=True, exist_ok=True)

    for path in (
        BASE_FILE,
        PROCESSED_DIR / "jobs_clean.csv",
    ):
        if path.exists():
            shutil.copy2(path, backup / path.name)

    # 清理并合并。
    combined = []

    for row in base_rows + selected:
        row = remove_private_fields(row)

        body = clean_text(body_of(row))
        if not body:
            continue

        row["jd_text"] = body
        row["relevance_status"] = "relevant"

        # 统一关键字段。
        row["job_id"] = get_identity(row)
        row["company"] = clean_text(row.get("company"))
        row["title"] = clean_text(row.get("title"))

        combined.append(row)

    # 去重：先按 job_id，再按公司+岗位+正文完全一致。
    final_rows = []
    seen_ids = set()
    seen_fingerprints = set()
    duplicate_records = []

    for row in combined:
        job_id = get_identity(row)
        fp = fingerprint(row)

        if job_id and job_id in seen_ids:
            duplicate_records.append({
                "job_id": job_id,
                "reason": "duplicate_job_id",
                "company": row.get("company"),
                "title": row.get("title"),
            })
            continue

        if fp in seen_fingerprints:
            duplicate_records.append({
                "job_id": job_id,
                "reason": "same_company_title_and_body",
                "company": row.get("company"),
                "title": row.get("title"),
            })
            continue

        if job_id:
            seen_ids.add(job_id)

        seen_fingerprints.add(fp)
        final_rows.append(row)

    # 生成实际去重后的正式数据集。
    write_jsonl(
        PROCESSED_DIR / "jobs_clean.jsonl",
        final_rows,
    )

    write_jsonl(
        ROOT / "data/interim/jobs_deduplicated.jsonl",
        final_rows,
    )

    csv_rows = [flatten_for_csv(x) for x in final_rows]
    csv_path = PROCESSED_DIR / "jobs_clean.csv"

    if csv_rows:
        fields = sorted({
            key
            for row in csv_rows
            for key in row.keys()
        })

        with csv_path.open(
            "w", encoding="utf-8-sig", newline=""
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=fields,
                extrasaction="ignore",
            )
            writer.writeheader()
            writer.writerows(csv_rows)

    report = {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "base_relevant_count": len(base_rows),
        "manual_review_total": len(df),
        "manual_include_count": len(selected),
        "manual_blank_untouched_count": blank_count,
        "combined_before_dedup": len(combined),
        "duplicate_count": len(duplicate_records),
        "final_unique_count": len(final_rows),
        "meets_200_requirement": len(final_rows) >= 200,
        "privacy": {
            "raw_record_removed": True,
            "phone_email_id_redaction_applied": True,
        },
        "duplicate_records": duplicate_records,
        "backup_directory": str(backup),
    }

    report_path = (
        REPORT_DIR / "manual_review_merge_report.json"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)

    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n合并完成")
    print(f"原明确相关岗位：{len(base_rows)}")
    print(f"人工纳入岗位：{len(selected)}")
    print(f"合并前：{len(combined)}")
    print(f"重复记录：{len(duplicate_records)}")
    print(f"最终唯一岗位：{len(final_rows)}")
    print(f"是否达到 200 条：{len(final_rows) >= 200}")
    print(f"合并报告：{report_path}")
    print(f"备份目录：{backup}")


if __name__ == "__main__":
    main()
