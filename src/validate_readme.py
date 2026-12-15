"""
문서 수치 검증

README.md / INTERVIEW_GUIDE.md에 적힌 숫자가 실제 실행 결과(results/)와 같은지 확인한다.
문서를 고친 뒤 실행해서 FAIL이 없으면 "문서와 데이터가 일치한다"고 말할 수 있다.

실행:
    python src/validate_readme.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
DOCS = [ROOT / "README.md", ROOT / "INTERVIEW_GUIDE.md"]


def fmt_p(p: float) -> str:
    return f"{p:.2e}"


def main() -> int:
    stats = json.loads((RES / "stats_summary.json").read_text(encoding="utf-8"))
    real = json.loads((RES / "real_data_summary.json").read_text(encoding="utf-8"))
    funnel = pd.read_csv(RES / "01_stage_funnel.csv")
    drops = pd.read_csv(RES / "01_drop_distribution.csv")
    mix = pd.read_csv(RES / "04_drop_reason_mix.csv")
    abandon = pd.read_csv(RES / "02_session_abandon_after_failure.csv")
    return_rate = pd.read_csv(RES / "01_return_rate.csv")
    os_pass = pd.read_csv(RES / "03_os_stage_pass.csv")

    # ---- 원천 데이터 자체의 정합성 (users.csv ↔ 이벤트 로그 ↔ 통계 요약)
    users = pd.read_csv(ROOT / "data" / "users.csv")
    events = pd.read_csv(ROOT / "data" / "events.csv")
    internal = {
        "users.csv 완료 인원 = 퍼널 8단계 도달": (int(users.is_converted.sum()), int(funnel.users_reached.iloc[-1])),
        "users.csv 완료 인원 = 통계 요약": (int(users.is_converted.sum()), int(stats["converted_users"])),
        "users.csv 인원 = 이벤트 로그 유저 수": (len(users), int(events.user_id.nunique())),
        "이벤트 건수 = 통계 요약": (len(events), int(stats["n_events"])),
        "이탈 인원 합 = 전체 - 완료": (int(drops[drops.last_step_no < 8].users.sum()),
                                 int(len(users) - users.is_converted.sum())),
    }

    # ---- README에 반드시 있어야 하는 문자열 (모두 실행 결과에서 계산)
    two_stage = int(drops.loc[drops.last_step_no.isin([2, 5]), "users"].sum())
    total_drop = int(len(users) - users.is_converted.sum())
    mix2 = mix[mix.last_step_no == 2]
    mix6 = mix[mix.last_step_no == 6]
    step6_err = int(mix6.loc[mix6.drop_reason.str.startswith("1)"), "users"].sum())
    step6_all = int(mix6.users.sum())
    rr = return_rate.set_index("user_type")

    # 신분증 촬영을 통과하지 못한 1,457명의 구성 (시도 후 실패 / 진입 전 이탈)
    ev_sorted = events.sort_values(["user_id", "event_time", "event_id"])
    last_ev = ev_sorted.groupby("user_id").tail(1).set_index("user_id")
    last_succ = ev_sorted[ev_sorted.is_success == 1].groupby("user_id")["step_no"].max().rename("last_succ")
    joined = last_ev[["step_no"]].join(last_succ)
    stuck_at_id = joined[joined.last_succ == 5]
    tried_and_failed = int((stuck_at_id.step_no == 6).sum())
    left_before_try = int((stuck_at_id.step_no == 5).sum())

    checks: list[tuple[str, str]] = [
        ("유저 수", f"{stats['n_users']:,}명"),
        ("이벤트 수", f"{stats['n_events']:,}건"),
        ("완료 유저", f"{stats['converted_users']:,}명"),
        ("유저 기준 전환율", f"{stats['user_conversion_pct']}%"),
        ("세션 기준 전환율", f"{stats['session_conversion_pct']}%"),
        ("2단계 도달", f"{int(funnel.users_reached.iloc[1]):,}"),
        ("3단계 도달", f"{int(funnel.users_reached.iloc[2]):,}"),
        ("6단계 도달", f"{int(funnel.users_reached.iloc[5]):,}"),
        ("약관 이탈 인원", f"{int(drops.loc[drops.last_step_no == 2, 'users'].iloc[0]):,}명"),
        ("신분증 이탈 인원", f"{int(drops.loc[drops.last_step_no == 5, 'users'].iloc[0]):,}명"),
        ("두 구간 이탈 비중", f"{two_stage / total_drop * 100:.1f}%"),
        ("전체 이탈 인원", f"{total_drop:,}명"),
        ("약관 화면 무에러 이탈", f"{int(mix2.loc[mix2.drop_reason.str.startswith('2)'), 'users'].sum()):,}명"),
        ("신분증 촬영 에러 이탈", f"{step6_err:,}명"),
        ("신분증 촬영 에러 비중", f"{step6_err / step6_all * 100:.1f}%"),
        ("재방문 유저 수", f"{int(rr.loc['2) 재방문 있음', 'users']):,}명"),
        ("재방문 유저 전환율", f"{rr.loc['2) 재방문 있음', 'conversion_pct']}%"),
        ("iOS 전환율", f"{stats['os']['ios_pct']}%"),
        ("Android 전환율", f"{stats['os']['android_pct']}%"),
        ("OS 차이", f"{abs(stats['os']['diff_pctp'])}%p"),
        ("OS p값", fmt_p(stats["os"]["p_value"])),
        ("채널 p값", fmt_p(stats["channel"]["overall_p"])),
        ("referral 전환율", f"{stats['channel']['groups']['referral']['rate']}%"),
        ("sns_ad 전환율", f"{stats['channel']['groups']['sns_ad']['rate']}%"),
        ("새벽 전환율", f"{stats['hour_band']['night_pct']}%"),
        ("본인인증 새벽 실패율", f"{stats['auth_night_vs_day']['night_fail_pct']}%"),
        ("본인인증 주간 실패율", f"{stats['auth_night_vs_day']['day_fail_pct']}%"),
        ("지연 4초 이상 완주율", f"{stats['latency_id_capture']['rates']['4s+']}%"),
        ("지연 1초 미만 완주율", f"{stats['latency_id_capture']['rates']['<1s']}%"),
        ("지연 차이", f"{abs(stats['latency_id_capture']['lt1s_vs_4s_diff']):.2f}%p"),
        ("1차 실패 건수", f"{stats['retry']['first_try_fail_units']:,}건"),
        ("재시도 비율", f"{stats['retry']['retry_attempt_pct']}%"),
        ("재시도 성공률", f"{stats['retry']['recovered_pct']}%"),
        ("ID_MISMATCH 회복률", f"{stats['id_mismatch_vs_others']['id_mismatch_pct']}%"),
        ("다른 오류 회복률", f"{stats['id_mismatch_vs_others']['others_pct']}%"),
        ("Android 오즈비", f"{stats['logit']['is_android']['odds_ratio']:.3f}"),
        ("액션1 계좌", f"+{stats['action_channel']['added_half']:,}계좌"),
        ("액션1 전액", f"+{stats['action_channel']['added_full']:,}계좌"),
        ("액션2 계좌", f"+{stats['action_android']['added_accounts']:,}계좌"),
        ("액션2 통과율 iOS", f"{stats['action_android']['ios_pass5_pct']}%"),
        ("액션2 통과율 Android", f"{stats['action_android']['android_pass5_pct']}%"),
        ("액션3 계좌", f"+{stats['action_id_mismatch']['added_accounts']:,}계좌"),
        ("액션4 계좌", f"+{stats['action_night_auth']['added_accounts']:,}계좌"),
        ("A/B 표본(세그먼트)", f"{stats['ab_sample_android_step6']:,}명"),
        ("A/B 표본(+2%p)", f"{stats['ab_sample']['+2%p']:,}명"),
        ("A/B 기간(세그먼트)", f"약 {stats['ab_timeline']['segment_weeks']}주"),
        ("A/B 기간(전체)", f"약 {stats['ab_timeline']['overall_weeks']}주"),
        ("실제 로그 케이스", f"{real['n_cases']:,}건"),
        ("실제 로그 승인율", f"{real['outcome']['approved_pct']}%"),
        ("실제 로그 반려율", f"{real['outcome']['rejected_pct']}%"),
        ("실제 로그 서류 실패", f"{real['failures']['서류(신분증) 실패']['pct']}%"),
        ("실제 로그 서류 재시도", f"{real['retry_per_case']['신분증 촬영']:.2f}회"),
        ("실제 로그 셀피 재시도", f"{real['retry_per_case']['셀피 라이브니스']:.2f}회"),
        ("신분증 시도 후 실패", f"{tried_and_failed}명"),
        ("신분증 진입 전 이탈", f"{left_before_try}명"),
    ]

    fails = 0
    print("== 내부 정합성 (데이터 ↔ 결과) ==")
    for name, (a, b) in internal.items():
        ok = a == b
        fails += (not ok)
        print(f"[{'OK ' if ok else 'FAIL'}] {name}: {a:,} vs {b:,}")

    print("\n== 문서 수치 ==")
    for doc in DOCS:
        if not doc.exists():
            print(f"[SKIP] {doc.name} 없음")
            continue
        text = doc.read_text(encoding="utf-8")
        doc_fail = 0
        for label, needle in checks:
            if needle not in text:
                doc_fail += 1
                print(f"[FAIL] {doc.name} :: {label} → '{needle}' 문자열이 없음")
        fails += doc_fail
        if doc_fail == 0:
            print(f"[OK ] {doc.name}: 검증 항목 {len(checks)}개 모두 일치")

    # 소요시간·재시도 관련 서술 확인
    ab = abandon.set_index("step_no")
    for step, label in [(6, "신분증 촬영"), (7, "신분증 검증"), (4, "본인인증 요청")]:
        needle = f"{ab.loc[step, 'session_end_pct']:.1f}%"
        found = any(needle in d.read_text(encoding="utf-8") for d in DOCS if d.exists())
        print(f"[{'OK ' if found else 'WARN'}] {label} 실패 후 세션 종료율 {needle} 문서 반영")

    print(f"\n결과: {'전체 통과' if fails == 0 else f'{fails}건 불일치'}")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
