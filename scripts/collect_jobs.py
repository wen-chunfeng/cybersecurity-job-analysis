
from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# ============================================================
# 1. 项目路径与配置
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

CONFIG_DIR = ROOT / "config"
RAW_DIR = ROOT / "data" / "raw"
SEARCH_DIR = RAW_DIR / "search_results"
LOG_DIR = ROOT / "logs"

KEYWORDS_FILE = CONFIG_DIR / "keywords.json"
SETTINGS_FILE = CONFIG_DIR / "settings.json"

RAW_FILE = RAW_DIR / "jobs_raw.jsonl"
CANDIDATES_FILE = RAW_DIR / "candidates.jsonl"
SUMMARY_FILE = RAW_DIR / "collection_summary.json"
FAILED_FILE = LOG_DIR / "collection_failed.jsonl"
LOG_FILE = LOG_DIR / "collection.log"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def append_jsonl(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(data, ensure_ascii=False) + "\n"
        )


def read_jsonl(path: Path) -> list[dict]:
    records = []

    if not path.exists():
        return records

    with path.open("r", encoding="utf-8-sig") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                logging.warning(
                    "忽略损坏的 JSONL 行：%s，第 %s 行",
                    path,
                    line_number
                )

    return records


def setup_logging() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(
                LOG_FILE,
                encoding="utf-8"
            ),
            logging.StreamHandler(sys.stdout)
        ],
        force=True
    )


# ============================================================
# 2. 调用 JobSearchRadar
# ============================================================

def run_command(
    command: list[str],
    timeout: int
) -> tuple[bool, Any, str]:

    try:
        result = subprocess.run(
            command,
            cwd=str(ROOT),
            capture_output=True,
            text=False,
            timeout=timeout,
            shell=False
        )

        stdout = result.stdout.decode(
            "utf-8-sig",
            errors="replace"
        ).strip()

        stderr = result.stderr.decode(
            "utf-8-sig",
            errors="replace"
        ).strip()

        if result.returncode != 0:
            return False, None, (
                f"退出码={result.returncode}; "
                f"stderr={stderr[:1000]}; "
                f"stdout={stdout[:500]}"
            )

        if not stdout:
            return False, None, "命令没有返回内容"

        try:
            return True, json.loads(stdout), ""
        except json.JSONDecodeError:
            return False, None, (
                "输出不是有效 JSON："
                + stdout[:1000]
            )

    except subprocess.TimeoutExpired:
        return False, None, f"命令超时：{timeout} 秒"

    except FileNotFoundError:
        return False, None, (
            "找不到 jobradar 命令。"
            "请确认虚拟环境已激活且 JobSearchRadar 已安装。"
        )

    except Exception as exc:
        return False, None, repr(exc)


# ============================================================
# 3. 从不同 JSON 结构中提取岗位记录
# ============================================================

def looks_like_job(obj: dict) -> bool:
    if not isinstance(obj, dict):
        return False

    job_id = obj.get("id") or obj.get("job_id")

    return bool(job_id)


def find_job_records(data: Any) -> list[dict]:
    """
    兼容搜索结果可能出现的不同 JSON 包装结构。
    只提取带有岗位 ID 的字典。
    """

    found = []
    seen_objects = set()

    def walk(obj: Any) -> None:
        if isinstance(obj, dict):

            if looks_like_job(obj):
                object_id = str(
                    obj.get("id") or obj.get("job_id")
                )

                if object_id not in seen_objects:
                    seen_objects.add(object_id)
                    found.append(obj)

            for value in obj.values():
                if isinstance(value, (dict, list)):
                    walk(value)

        elif isinstance(obj, list):
            for item in obj:
                walk(item)

    walk(data)

    return found


def find_full_job(data: Any) -> dict | None:
    """
    在 show 返回结果中寻找岗位正文对象。
    优先选择包含 description 或 requirements 的岗位记录。
    """

    records = find_job_records(data)

    if not records:
        return None

    records.sort(
        key=lambda item: (
            bool(item.get("description")),
            bool(item.get("requirements")),
            len(str(item.get("description") or "")),
            len(str(item.get("requirements") or ""))
        ),
        reverse=True
    )

    return records[0]


def extract_job_id(job: dict) -> str | None:
    value = job.get("id") or job.get("job_id")

    if value is None:
        return None

    return str(value).strip() or None


def get_jd_text(job: dict) -> str:
    """
    汇总常见正文文本字段。
    不修改原始岗位内容。
    """

    fields = [
        "description",
        "requirements",
        "responsibilities",
        "job_description",
        "job_requirements",
        "content"
    ]

    parts = []

    for field in fields:
        value = job.get(field)

        if isinstance(value, str) and value.strip():
            parts.append(value.strip())

        elif isinstance(value, list):
            text_parts = [
                str(item).strip()
                for item in value
                if item is not None and str(item).strip()
            ]

            if text_parts:
                parts.append("\n".join(text_parts))

    return "\n".join(parts).strip()


# ============================================================
# 4. 搜索岗位
# ============================================================

def search_jobs(
    keywords: list[str],
    settings: dict
) -> dict[str, dict]:

    candidates: dict[str, dict] = {}

    limit = int(settings["search_limit"])
    timeout = int(settings["command_timeout_seconds"])

    for index, keyword in enumerate(keywords, start=1):

        logging.info(
            "开始关键词搜索 [%s/%s]：%s",
            index,
            len(keywords),
            keyword
        )

        command = [
            "jobradar",
            "search",
            "--text",
            keyword,
            "--limit",
            str(limit),
            "--format",
            "json",
            "--no-dedupe"
        ]

        success, data, error = run_command(
            command,
            timeout
        )

        if not success:
            logging.error(
                "关键词搜索失败：%s；%s",
                keyword,
                error
            )

            continue

        if settings.get("save_search_results", True):
            output_file = (
                SEARCH_DIR
                / f"search_{index:03d}.json"
            )

            output_file.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            with output_file.open(
                "w",
                encoding="utf-8"
            ) as f:
                json.dump(
                    data,
                    f,
                    ensure_ascii=False,
                    indent=2
                )

        records = find_job_records(data)

        total = (
            data.get("total")
            if isinstance(data, dict)
            else None
        )

        returned = (
            data.get("returned")
            if isinstance(data, dict)
            else None
        )

        truncated = (
            data.get("truncated")
            if isinstance(data, dict)
            else None
        )

        logging.info(
            "关键词=%s；返回岗位=%s；total=%s；returned=%s；truncated=%s",
            keyword,
            len(records),
            total,
            returned,
            truncated
        )

        for job in records:

            job_id = extract_job_id(job)

            if not job_id:
                continue

            if job_id not in candidates:
                candidates[job_id] = {
                    "job_id": job_id,
                    "search_keywords": [],
                    "search_metadata": job
                }

            if keyword not in candidates[job_id]["search_keywords"]:
                candidates[job_id]["search_keywords"].append(
                    keyword
                )

        time.sleep(
            float(settings["request_interval_seconds"])
        )

    return candidates


# ============================================================
# 5. 持久化候选岗位队列
# ============================================================

def save_candidate_queue(
    new_candidates: dict[str, dict]
) -> dict[str, dict]:

    existing = {}

    for record in read_jsonl(CANDIDATES_FILE):
        job_id = record.get("job_id")

        if job_id:
            existing[str(job_id)] = record

    for job_id, record in new_candidates.items():

        if job_id in existing:
            old_keywords = existing[job_id].get(
                "search_keywords",
                []
            )

            for keyword in record["search_keywords"]:
                if keyword not in old_keywords:
                    old_keywords.append(keyword)

            existing[job_id]["search_keywords"] = old_keywords

        else:
            existing[job_id] = {
                **record,
                "first_seen_at": utc_now()
            }

    CANDIDATES_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with CANDIDATES_FILE.open(
        "w",
        encoding="utf-8"
    ) as f:

        for record in existing.values():
            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

    logging.info(
        "候选队列已保存，共 %s 个唯一岗位。",
        len(existing)
    )

    return existing


# ============================================================
# 6. 获取已成功采集的岗位
# ============================================================

def get_existing_success_ids() -> set[str]:
    ids = set()

    for record in read_jsonl(RAW_FILE):

        job = record.get("job", {})
        job_id = (
            record.get("job_id")
            or extract_job_id(job)
        )

        if job_id and record.get("collection_status") == "success":
            ids.add(str(job_id))

    return ids


# ============================================================
# 7. 获取完整 JD
# ============================================================

def collect_one_job(
    candidate: dict,
    settings: dict
) -> tuple[bool, dict | None, str]:

    job_id = candidate["job_id"]

    timeout = int(
        settings["command_timeout_seconds"]
    )

    retries = int(settings["max_retries"])

    minimum_chars = int(
        settings["minimum_jd_characters"]
    )

    for attempt in range(retries + 1):

        command = [
            "jobradar",
            "show",
            job_id
        ]

        success, data, error = run_command(
            command,
            timeout
        )

        if success:

            job = find_full_job(data)

            if job:

                jd_text = get_jd_text(job)

                if len(jd_text) >= minimum_chars:

                    record = {
                        "job_id": job_id,
                        "job": job,
                        "search_keywords": candidate.get(
                            "search_keywords",
                            []
                        ),
                        "collected_at": utc_now(),
                        "collection_status": "success",
                        "jd_character_count": len(jd_text),
                        "source_snapshot": "2026-12-16T12:37:14Z"
                    }

                    return True, record, ""

                error = (
                    "岗位记录存在，但正文不足："
                    f"{len(jd_text)} 个字符"
                )

            else:
                error = (
                    "show 返回结果中未找到有效岗位记录"
                )

        if attempt < retries:

            logging.warning(
                "岗位获取失败，准备重试：%s；第 %s 次；%s",
                job_id,
                attempt + 1,
                error
            )

            time.sleep(
                float(settings["retry_interval_seconds"])
            )

    return False, None, error


# ============================================================
# 8. 批量采集
# ============================================================

def collect_all(
    candidates: dict[str, dict],
    settings: dict
) -> dict:

    existing_ids = get_existing_success_ids()

    pending = [
        candidate
        for job_id, candidate in candidates.items()
        if job_id not in existing_ids
    ]

    max_candidates = int(
        settings["max_candidates"]
    )

    pending = pending[:max_candidates]

    logging.info(
        "候选总数=%s；已成功=%s；本轮待采集=%s",
        len(candidates),
        len(existing_ids),
        len(pending)
    )

    success_count = 0
    failure_count = 0

    failed_records = []

    for index, candidate in enumerate(
        pending,
        start=1
    ):

        job_id = candidate["job_id"]

        logging.info(
            "采集进度 [%s/%s]：%s",
            index,
            len(pending),
            job_id
        )

        success, record, error = collect_one_job(
            candidate,
            settings
        )

        if success and record:

            append_jsonl(RAW_FILE, record)
            success_count += 1

            logging.info(
                "采集成功：%s；正文长度=%s",
                job_id,
                record["jd_character_count"]
            )

        else:

            failure_count += 1

            failed = {
                "job_id": job_id,
                "search_keywords": candidate.get(
                    "search_keywords",
                    []
                ),
                "failed_at": utc_now(),
                "error": error
            }

            failed_records.append(failed)
            append_jsonl(FAILED_FILE, failed)

            logging.error(
                "采集失败：%s；%s",
                job_id,
                error
            )

        time.sleep(
            float(settings["request_interval_seconds"])
        )

    return {
        "attempted": len(pending),
        "success": success_count,
        "failure": failure_count,
        "previous_success": len(existing_ids)
    }


# ============================================================
# 9. 生成采集汇总报告
# ============================================================

def generate_summary(
    candidate_count: int,
    collection_result: dict
) -> None:

    raw_records = read_jsonl(RAW_FILE)

    successful_ids = {
        str(record.get("job_id"))
        for record in raw_records
        if record.get("collection_status") == "success"
        and record.get("job_id")
    }

    jd_lengths = [
        int(record.get("jd_character_count", 0))
        for record in raw_records
        if record.get("collection_status") == "success"
    ]

    summary = {
        "generated_at": utc_now(),
        "candidate_unique_count": candidate_count,
        "raw_record_count": len(raw_records),
        "successful_unique_count": len(successful_ids),
        "current_run": collection_result,
        "average_jd_characters": (
            round(sum(jd_lengths) / len(jd_lengths), 2)
            if jd_lengths else 0
        ),
        "minimum_jd_characters": (
            min(jd_lengths) if jd_lengths else 0
        ),
        "maximum_jd_characters": (
            max(jd_lengths) if jd_lengths else 0
        ),
        "raw_data_file": str(
            RAW_FILE.relative_to(ROOT)
        ),
        "candidate_file": str(
            CANDIDATES_FILE.relative_to(ROOT)
        ),
        "failed_log_file": str(
            FAILED_FILE.relative_to(ROOT)
        )
    }

    with SUMMARY_FILE.open(
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            summary,
            f,
            ensure_ascii=False,
            indent=2
        )

    logging.info(
        "采集汇总已保存：%s",
        SUMMARY_FILE
    )


# ============================================================
# 10. 主程序
# ============================================================

def main() -> None:

    setup_logging()

    logging.info("=" * 60)
    logging.info("网络安全招聘数据采集程序启动")
    logging.info("项目目录：%s", ROOT)
    logging.info("=" * 60)

    if not KEYWORDS_FILE.exists():
        raise FileNotFoundError(
            f"关键词配置不存在：{KEYWORDS_FILE}"
        )

    if not SETTINGS_FILE.exists():
        raise FileNotFoundError(
            f"采集参数配置不存在：{SETTINGS_FILE}"
        )

    keywords = load_json(KEYWORDS_FILE)
    settings = load_json(SETTINGS_FILE)

    if not isinstance(keywords, list) or not keywords:
        raise ValueError("关键词配置必须是非空列表")

    if not isinstance(settings, dict):
        raise ValueError("采集参数配置格式错误")

    for directory in [
        RAW_DIR,
        SEARCH_DIR,
        LOG_DIR
    ]:
        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    logging.info("关键词数量：%s", len(keywords))

    # 第一步：搜索所有关键词
    new_candidates = search_jobs(
        keywords,
        settings
    )

    # 第二步：合并持久化候选队列
    all_candidates = save_candidate_queue(
        new_candidates
    )

    # 第三步：批量获取完整 JD
    collection_result = collect_all(
        all_candidates,
        settings
    )

    # 第四步：生成统计结果
    generate_summary(
        len(all_candidates),
        collection_result
    )

    logging.info("=" * 60)
    logging.info("采集程序执行结束")
    logging.info(
        "本轮成功=%s；本轮失败=%s",
        collection_result["success"],
        collection_result["failure"]
    )
    logging.info(
        "候选岗位总数=%s",
        len(all_candidates)
    )
    logging.info("=" * 60)


if __name__ == "__main__":
    try:
        main()

    except KeyboardInterrupt:
        print("\n用户中断采集。已写入的数据会保留。")

    except Exception as exc:
        logging.exception("采集程序发生异常：%s", exc)
        raise
