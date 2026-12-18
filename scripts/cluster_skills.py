
# scripts/cluster_skills.py
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "SimSun",
]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data/processed/jobs_clean.jsonl"
DICT_FILE = ROOT / "config/skill_dictionary.json"

OUT_DIR = ROOT / "results/clustering"
FIG_DIR = ROOT / "results/figures"

RANDOM_STATE = 42

def load_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl(DATA_FILE)
    dictionary = json.loads(DICT_FILE.read_text(encoding="utf-8-sig"))

    # 聚类分析只使用明确相关岗位，避免 review 样本干扰。
    rows = [
        r for r in rows
        if r.get("relevance_status") == "relevant"
    ]

    skill_aliases = {}

    for category, skills in dictionary["categories"].items():
        for skill, aliases in skills.items():
            skill_aliases[skill] = aliases

    skill_names = list(skill_aliases)
    matrix = []

    for row in rows:
        text = str(row.get("jd_text", "")).lower()
        vector = []

        for skill in skill_names:
            found = any(
                alias.lower() in text
                for alias in skill_aliases[skill]
            )
            vector.append(int(found))

        matrix.append(vector)

    if len(rows) < 3:
        raise ValueError("明确相关岗位少于 3 条，暂时无法进行聚类")

    X = np.asarray(matrix, dtype=int)

    # 删除完全没有出现的技能列。
    nonzero = X.sum(axis=0) > 0
    X = X[:, nonzero]
    used_skills = [
        skill for skill, keep in zip(skill_names, nonzero)
        if keep
    ]

    if X.shape[1] == 0:
        raise ValueError("技能矩阵为空，请检查技能词典与 JD 正文")

    if np.unique(X, axis=0).shape[0] < 2:
        raise ValueError("岗位技能组合完全相同，无法进行有效聚类")

    scores = []
    max_k = min(8, len(rows) - 1)

    for k in range(2, max_k + 1):
        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=20
        )
        labels = model.fit_predict(X)

        if len(set(labels)) < 2 or len(set(labels)) >= len(rows):
            continue

        score = silhouette_score(X, labels)
        scores.append({
            "k": k,
            "silhouette": float(score)
        })

    if not scores:
        raise ValueError("无法计算有效轮廓系数，请增加样本或检查数据")

    best = max(scores, key=lambda x: x["silhouette"])
    best_k = best["k"]

    final_model = KMeans(
        n_clusters=best_k,
        random_state=RANDOM_STATE,
        n_init=20
    )
    labels = final_model.fit_predict(X)

    result_rows = []

    for row, label in zip(rows, labels):
        result_rows.append({
            "job_id": row.get("job_id"),
            "company": row.get("company"),
            "title": row.get("title"),
            "cluster": int(label)
        })

    pd.DataFrame(result_rows).to_csv(
        OUT_DIR / "cluster_assignments.csv",
        index=False,
        encoding="utf-8-sig"
    )

    cluster_profiles = {}

    for cluster_id in sorted(set(labels)):
        indices = np.where(labels == cluster_id)[0]
        counts = X[indices].sum(axis=0)

        ranked = sorted(
            zip(used_skills, counts),
            key=lambda x: x[1],
            reverse=True
        )

        cluster_profiles[str(int(cluster_id))] = {
            "job_count": int(len(indices)),
            "top_skills": [
                {
                    "skill": skill,
                    "count": int(count),
                    "rate": round(float(count / len(indices)), 4)
                }
                for skill, count in ranked[:15]
                if count > 0
            ]
        }

    report = {
        "input_jobs": len(rows),
        "skill_dimensions": len(used_skills),
        "selected_k": best_k,
        "silhouette_scores": scores,
        "cluster_profiles": cluster_profiles,
        "interpretation_warning": (
            "聚类编号只是算法标签，不代表岗位名称。"
            "应结合各簇高频技能、岗位标题和 JD 内容进行人工解释。"
        )
    }

    (OUT_DIR / "clustering_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    score_df = pd.DataFrame(scores)
    plt.figure(figsize=(8, 5))
    plt.plot(
        score_df["k"],
        score_df["silhouette"],
        marker="o"
    )
    plt.xlabel("K")
    plt.ylabel("Silhouette Score")
    plt.title("KMeans 聚类轮廓系数")
    plt.xticks(score_df["k"])
    plt.tight_layout()
    plt.savefig(FIG_DIR / "clustering_silhouette.png", dpi=180)
    plt.close()

    print("技能聚类完成")
    print(f"岗位数量：{len(rows)}")
    print(f"技能维度：{len(used_skills)}")
    print(f"最佳 K：{best_k}")
    print(f"轮廓系数：{best['silhouette']:.4f}")
    print(f"报告：{OUT_DIR / 'clustering_report.json'}")

if __name__ == "__main__":
    main()