"""
부록: 실제 공개 온보딩 로그로 같은 질문을 다시 확인한다.

데이터: "Using Process Mining to Reduce Fraud in Digital Onboarding"(MDPI Fintech) 공개 이벤트 로그
        https://github.com/Mcamilo/Onboarding-Fintech-Event-Log  (CC BY 4.0)
        브라질 금융기관 비대면 온보딩 케이스 13,388건 / 이벤트 537,094건 (2020-09 ~ 2022-11)

이 로그는 인증 없이 내려받을 수 있는 실제 데이터지만, 우리 프로젝트의 주 분석(합성 로그)과는
스키마가 다르다. OS·유입 채널·API 지연 필드가 없고, 화면 단계도 8단계가 아니라 "리드 생성 → 약관 →
서류 → 셀피/얼굴 → 승인" 흐름이다. 그래서 여기서는 딱 한 가지 질문만 확인한다.

    "화면 단계별 도달로 퍼널을 그리면 어디가 병목인가? 그리고 그 병목이 서류·얼굴 검증 구간인가?"

실행:
    python src/real_data_check.py            # data/raw/do_eventlog.csv 없으면 자동 다운로드
    python src/real_data_check.py --no-download

출력: results/real_data_summary.json, results/real_data_summary.md
"""

from __future__ import annotations

import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
CACHE = RAW / "do_eventlog.csv"
RES = ROOT / "results"
URL = "https://raw.githubusercontent.com/Mcamilo/Onboarding-Fintech-Event-Log/main/do_eventlog.zip"

# 화면 단계로 볼 활동 (진행 순서)
STAGE_ACTIVITIES = [
    ("NewLeadCreated", "리드 생성(가입 시작)"),
    ("TermsAcceptanceInsertion", "약관 동의"),
    ("PersonalInfoInsertion", "개인정보 입력"),
    ("DocumentPictureReference", "신분증 촬영"),
    ("DocumentOCR", "신분증 OCR"),
    ("DocumentValidation", "신분증 검증"),
    ("SelfieLiveness", "셀피 라이브니스"),
    ("FaceMatchRequest", "얼굴 대조"),
]
APPROVAL_ACTIVITIES = ["LeadApproved", "ManualApproval"]
FAILURE_ACTIVITIES = {
    "DocumentFailure": "서류(신분증) 실패",
    "LeadSelfieFailure": "셀피 실패",
    "SelfieAndDocumentFailure": "서류+셀피 동시 실패",
}


def download() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    print(f"다운로드: {URL}")
    with urllib.request.urlopen(URL, timeout=120) as resp:
        blob = resp.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        with z.open(name) as f:
            CACHE.write_bytes(f.read())
    print(f"저장: {CACHE.relative_to(ROOT)} ({CACHE.stat().st_size / 1e6:.1f} MB)")


def load() -> pd.DataFrame:
    if not CACHE.exists():
        if "--no-download" in sys.argv:
            raise SystemExit("data/raw/do_eventlog.csv 가 없습니다. --no-download 없이 다시 실행하세요.")
        download()
    df = pd.read_csv(CACHE)
    df.columns = ["device_id", "activity", "event_time", "status", "fraud", "case_id"]
    df["event_time"] = pd.to_datetime(df["event_time"])
    return df


def main() -> None:
    df = load()
    cases = df["case_id"].nunique()
    activity_per_case = df.groupby(["case_id", "activity"]).size().unstack(fill_value=0)

    approved_cases = set(df.loc[df.activity.isin(APPROVAL_ACTIVITIES), "case_id"])
    rejected_cases = set(df.loc[df.status.astype(str).str.startswith("rejeitado"), "case_id"])
    unknown = cases - len(approved_cases | rejected_cases)

    outcome = dict(
        approved=int(len(approved_cases)), approved_pct=round(len(approved_cases) / cases * 100, 2),
        rejected=int(len(rejected_cases)), rejected_pct=round(len(rejected_cases) / cases * 100, 2),
        other=int(unknown), other_pct=round(unknown / cases * 100, 2),
    )

    stages = []
    for act, label in STAGE_ACTIVITIES:
        n = int((activity_per_case.get(act, pd.Series(0, index=activity_per_case.index)) > 0).sum())
        stages.append(dict(activity=act, label=label, cases=n, pct=round(n / cases * 100, 2)))
    stages.append(dict(activity="LeadApproved", label="승인", cases=len(approved_cases),
                       pct=round(len(approved_cases) / cases * 100, 2)))

    failures = {}
    for act, label in FAILURE_ACTIVITIES.items():
        col = activity_per_case.get(act, pd.Series(0, index=activity_per_case.index))
        n = int((col > 0).sum())
        failures[label] = dict(cases=n, pct=round(n / cases * 100, 2),
                               among_rejected_pct=round(float((col.reindex(list(rejected_cases)) > 0).mean() * 100), 2))

    retry = {
        "신분증 촬영": round(float(activity_per_case["DocumentPictureReference"].mean()), 2),
        "신분증 OCR": round(float(activity_per_case["DocumentOCR"].mean()), 2),
        "셀피 라이브니스": round(float(activity_per_case["SelfieLiveness"].mean()), 2),
    }

    fraud = df.groupby("case_id")["fraud"].max()
    fraud_stats = dict(
        overall_pct=round(float(fraud.mean()) * 100, 2),
        among_rejected_pct=round(float(fraud.reindex(list(rejected_cases)).mean() * 100), 2),
        among_approved_pct=round(float(fraud.reindex(list(approved_cases)).mean() * 100), 2),
    )

    span = df.groupby("case_id")["event_time"].agg(["min", "max"])
    minutes = (span["max"] - span["min"]).dt.total_seconds() / 60
    duration = dict(
        p50_min=round(float(np.percentile(minutes, 50)), 1),
        p90_hours=round(float(np.percentile(minutes, 90)) / 60, 1),
        p99_days=round(float(np.percentile(minutes, 99)) / 60 / 24, 1),
    )

    summary = dict(
        source=dict(name="Using Process Mining to Reduce Fraud in Digital Onboarding (MDPI Fintech)",
                    url="https://github.com/Mcamilo/Onboarding-Fintech-Event-Log",
                    license="CC BY 4.0",
                    period=f"{df.event_time.min():%Y-%m-%d} ~ {df.event_time.max():%Y-%m-%d}"),
        n_cases=int(cases), n_events=int(len(df)), n_activities=int(df.activity.nunique()),
        outcome=outcome, stages=stages, failures=failures, retry_per_case=retry,
        fraud=fraud_stats, duration=duration,
    )

    RES.mkdir(exist_ok=True)
    (RES / "real_data_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md = ["# 부록: 실제 공개 온보딩 로그 확인 결과 (자동 생성: src/real_data_check.py)", "",
          f"- 데이터: {summary['source']['name']} / {summary['source']['license']}",
          f"- 출처: {summary['source']['url']}",
          f"- 기간: {summary['source']['period']}",
          f"- 케이스 {cases:,}건 / 이벤트 {len(df):,}건 / 활동 {df.activity.nunique()}종", "",
          "## 화면 단계 도달률", "", "| 단계 | 케이스 | 비중 |", "|---|---:|---:|"]
    for s in stages:
        md.append(f"| {s['label']} | {s['cases']:,} | {s['pct']}% |")
    md += ["", "## 최종 결과", "",
           f"- 승인 {outcome['approved']:,}건 ({outcome['approved_pct']}%)",
           f"- 반려 {outcome['rejected']:,}건 ({outcome['rejected_pct']}%)", "",
           "## 검증 실패가 난 케이스", "", "| 실패 유형 | 케이스 | 전체 비중 | 반려 케이스 내 비중 |", "|---|---:|---:|---:|"]
    for k, v in failures.items():
        md.append(f"| {k} | {v['cases']:,} | {v['pct']}% | {v['among_rejected_pct']}% |")
    md += ["", "## 케이스당 평균 시도 횟수", "", "| 단계 | 시도 횟수 |", "|---|---:|"]
    for k, v in retry.items():
        md.append(f"| {k} | {v}회 |")
    md += ["", "## 사기 플래그(참고)", "",
           f"- 전체 {fraud_stats['overall_pct']}% / 반려 케이스 {fraud_stats['among_rejected_pct']}% / 승인 케이스 {fraud_stats['among_approved_pct']}%",
           "", "## 처리 시간", "",
           f"- p50 {duration['p50_min']}분 / p90 {duration['p90_hours']}시간 / p99 {duration['p99_days']}일"]
    (RES / "real_data_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
