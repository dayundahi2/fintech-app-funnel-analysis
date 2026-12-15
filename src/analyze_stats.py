"""
가설 검증 + 개선 액션 기대효과 계산

SQL 결과(results/*.csv)와 원본 로그(data/events.csv)를 함께 쓴다.
- 비율 차이 검정(two-proportion z-test), 카이제곱 검정, 로지스틱 회귀
- 다중 비교 보정(Benjamini-Hochberg)
- 지연 구간별 이탈 추세(경향 검정)
- 액션 아이템별 기대효과와 A/B 테스트 필요 표본수

실행:
    python src/analyze_stats.py

출력:
    results/stats_summary.md    사람이 읽는 결과 요약
    results/stats_summary.json  README 수치 검증용 키-값
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest, proportion_confint
from statsmodels.formula.api import logit

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

ALPHA = 0.05
Z_ALPHA_2 = stats.norm.ppf(1 - ALPHA / 2)
Z_BETA = stats.norm.ppf(0.80)


# ------------------------------------------------------------------ 공통 도구
def wilson_ci(k: int, n: int) -> tuple[float, float]:
    lo, hi = proportion_confint(k, n, alpha=ALPHA, method="wilson")
    return lo * 100, hi * 100


def two_prop(a_succ: int, a_n: int, b_succ: int, b_n: int):
    """(성공, 전체) 두 그룹 비교. p값과 차이의 95% 신뢰구간."""
    p1, p2 = a_succ / a_n, b_succ / b_n
    stat, p = proportions_ztest([a_succ, b_succ], [a_n, b_n])
    se = np.sqrt(p1 * (1 - p1) / a_n + p2 * (1 - p2) / b_n)
    diff = (p2 - p1) * 100
    return dict(
        p_a=p1 * 100, n_a=a_n, p_b=p2 * 100, n_b=b_n,
        diff_pctp=diff, ci_low=diff - Z_ALPHA_2 * se * 100, ci_high=diff + Z_ALPHA_2 * se * 100,
        z=float(stat), p_value=float(p),
    )


def chi2_test(table: pd.DataFrame):
    chi2, p, dof, _ = stats.chi2_contingency(table.values)
    n = table.values.sum()
    cramers_v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
    return dict(chi2=float(chi2), dof=int(dof), p_value=float(p), cramers_v=float(cramers_v), n=int(n))


def bh_adjust(pvals: dict[str, float]) -> dict[str, float]:
    """Benjamini-Hochberg FDR 보정."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted, prev = {}, 1.0
    for rank, (name, p) in reversed(list(enumerate(items, start=1))):
        val = min(prev, p * m / rank)
        adjusted[name] = val
        prev = val
    return adjusted


def required_sample(p1: float, p2: float) -> int:
    """양측 5%, 검정력 80% 기준 그룹당 필요 표본 수."""
    pbar = (p1 + p2) / 2
    return int(np.ceil(((Z_ALPHA_2 * np.sqrt(2 * pbar * (1 - pbar)) + Z_BETA * np.sqrt(
        p1 * (1 - p1) + p2 * (1 - p2))) ** 2) / (p2 - p1) ** 2))


# ------------------------------------------------------------------ 데이터 준비
def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    ev = pd.read_csv(ROOT / "data" / "events.csv")
    us = pd.read_csv(ROOT / "data" / "users.csv")
    ev["hour_band"] = pd.cut(ev["event_time"].str[11:13].astype(int),
                             bins=[-1, 5, 11, 17, 23],
                             labels=["00-06 새벽", "06-12 오전", "12-18 오후", "18-24 저녁"]).astype(str)
    return ev, us


def funnel_counts(ev: pd.DataFrame) -> pd.DataFrame:
    # 단계 도달 = 그 단계에서 성공한 이벤트가 있음 (SQL·users.csv와 같은 정의)
    max_step = ev[ev.is_success == 1].groupby("user_id")["step_no"].max()
    labels = {1: "앱 실행·랜딩", 2: "약관 화면 진입", 3: "약관 동의 완료", 4: "본인인증 요청",
              5: "본인인증 완료", 6: "신분증 촬영·OCR", 7: "신분증 검증 완료", 8: "계좌개설 완료"}
    rows = []
    prev = len(max_step)
    for s in range(1, 9):
        reached = int((max_step >= s).sum())
        rows.append(dict(step_no=s, step_label=labels[s], users=reached,
                         prev=prev, pass_pct=round(reached / prev * 100, 2) if prev else np.nan,
                         drop_pct=round((1 - reached / prev) * 100, 2) if prev else np.nan))
        prev = reached
    return pd.DataFrame(rows)


def main() -> None:
    ev, us = load()
    metrics: dict[str, object] = {}
    md: list[str] = ["# 통계 검증 결과 (자동 생성: src/analyze_stats.py)", ""]

    def w(line: str = "") -> None:
        md.append(line)

    # -------------------------------------------------------------- 기본 규모
    n_users = us.shape[0]
    n_events = ev.shape[0]
    n_sessions = ev["session_id"].nunique()
    conv_users = int(us["is_converted"].sum())
    metrics.update(dict(n_users=n_users, n_events=n_events, n_sessions=n_sessions,
                        converted_users=conv_users,
                        user_conversion_pct=round(conv_users / n_users * 100, 2),
                        session_conversion_pct=round(
                            ev.assign(c=(ev.step_no == 8).astype(int)).groupby("session_id")["c"].max().mean() * 100, 2)))
    w(f"- 이벤트 {n_events:,}건 / 세션 {n_sessions:,}개 / 유저 {n_users:,}명")
    w(f"- 유저 기준 계좌개설 완료율 {metrics['user_conversion_pct']}% / 세션 기준 {metrics['session_conversion_pct']}%")
    w("")

    fn = funnel_counts(ev)
    metrics["funnel"] = fn.to_dict("records")
    w("## 1. 퍼널 단계별 전환")
    w("")
    w("| 단계 | 도달 유저 | 이전 단계 대비 통과율 | 이탈률 |")
    w("|---|---:|---:|---:|")
    for r in fn.itertuples():
        w(f"| {r.step_no}. {r.step_label} | {r.users:,} | {r.pass_pct}% | {r.drop_pct}% |")
    w("")

    # -------------------------------------------------------------- 검정 1: OS
    tab_os = pd.crosstab(us["device_os"], us["is_converted"])
    os_test = chi2_test(tab_os)
    os_diff = two_prop(int(tab_os.loc["iOS", 1]), int(tab_os.loc["iOS"].sum()),
                       int(tab_os.loc["Android", 1]), int(tab_os.loc["Android"].sum()))
    metrics["os"] = dict(ios_pct=round(os_diff["p_a"], 2), android_pct=round(os_diff["p_b"], 2),
                         diff_pctp=round(os_diff["diff_pctp"], 2),
                         ci=(round(os_diff["ci_low"], 2), round(os_diff["ci_high"], 2)),
                         p_value=os_diff["p_value"], cramers_v=os_test["cramers_v"],
                         ios_n=os_diff["n_a"], android_n=os_diff["n_b"])

    # -------------------------------------------------------------- 검정 2: 채널
    tab_ch = pd.crosstab(us["channel"], us["is_converted"])
    ch_test = chi2_test(tab_ch)
    ch_rates = (tab_ch[1] / tab_ch.sum(axis=1) * 100).round(2)
    ch_rows = {}
    for ch in tab_ch.index:
        lo, hi = wilson_ci(int(tab_ch.loc[ch, 1]), int(tab_ch.loc[ch].sum()))
        ch_rows[ch] = dict(n=int(tab_ch.loc[ch].sum()), converted=int(tab_ch.loc[ch, 1]),
                           rate=round(float(ch_rates[ch]), 2), ci=(round(lo, 2), round(hi, 2)))
    metrics["channel"] = dict(overall_p=ch_test["p_value"], cramers_v=ch_test["cramers_v"], groups=ch_rows)

    # -------------------------------------------------------------- 검정 3: 시간대
    hb = us.copy()
    hb["hour"] = pd.to_datetime(hb["first_event_time"]).dt.hour
    hb["band"] = pd.cut(hb["hour"], bins=[-1, 5, 11, 17, 23],
                        labels=["00-06 새벽", "06-12 오전", "12-18 오후", "18-24 저녁"]).astype(str)
    tab_h = pd.crosstab(hb["band"], hb["is_converted"])
    h_test = chi2_test(tab_h)
    night = tab_h.loc["00-06 새벽"]
    day = tab_h.drop(index="00-06 새벽").sum()
    h_diff = two_prop(int(day[1]), int(day.sum()), int(night[1]), int(night.sum()))
    metrics["hour_band"] = dict(night_pct=round(h_diff["p_b"], 2), day_pct=round(h_diff["p_a"], 2),
                                diff_pctp=round(h_diff["diff_pctp"], 2), p_value=h_diff["p_value"],
                                chi2_p=round(h_test["p_value"], 6), night_n=int(night.sum()),
                                groups={k: round(float(v / tab_h.loc[k].sum() * 100), 2) for k, v in tab_h[1].items()})

    # 본인인증 단계 실패율: 새벽 vs 주간
    auth = ev[ev["step_no"].isin([4, 5])]
    auth_tab = pd.crosstab(auth["hour_band"].isin(["00-06 새벽"]), 1 - auth["is_success"])
    a_night = auth[auth["hour_band"] == "00-06 새벽"]
    a_day = auth[auth["hour_band"] != "00-06 새벽"]
    auth_diff = two_prop(int((a_day.is_success == 0).sum()), len(a_day),
                         int((a_night.is_success == 0).sum()), len(a_night))
    metrics["auth_night_vs_day"] = dict(day_fail_pct=round(auth_diff["p_a"], 2), night_fail_pct=round(auth_diff["p_b"], 2),
                                        diff_pctp=round(auth_diff["diff_pctp"], 2), p_value=auth_diff["p_value"])

    # -------------------------------------------------------------- 검정 4: 지연
    idstep = ev[ev["step_no"] == 6]
    sess_conv = ev[(ev.is_success == 1) & (ev.step_no == 8)].groupby("session_id").size().gt(0)
    first_cap = (idstep.sort_values("event_time").groupby("session_id")
                 .first()[["latency_ms"]].join(sess_conv.rename("converted")))
    first_cap["converted"] = first_cap["converted"].fillna(False).astype(bool)
    first_cap["bucket"] = pd.cut(first_cap["latency_ms"], bins=[0, 1000, 2000, 4000, np.inf],
                                 labels=["<1s", "1~2s", "2~4s", "4s+"])
    lat_tab = pd.crosstab(first_cap["bucket"], first_cap["converted"])
    lat_test = chi2_test(lat_tab)
    lat_rates = (lat_tab[True] / lat_tab.sum(axis=1) * 100).round(2)
    # 경향 검정: 구간 순번과 전환 여부의 상관 (Cochran-Armitage 근사)
    codes = first_cap["bucket"].cat.codes.to_numpy()
    r, p_trend = stats.pearsonr(codes, first_cap["converted"].astype(int).to_numpy())
    hi_vs_lo = two_prop(int(lat_tab.loc["<1s", True]), int(lat_tab.loc["<1s"].sum()),
                        int(lat_tab.loc["4s+", True]), int(lat_tab.loc["4s+"].sum()))
    metrics["latency_id_capture"] = dict(
        chi2_p=lat_test["p_value"], trend_p=float(p_trend), trend_r=float(r),
        rates={str(k): round(float(v), 2) for k, v in lat_rates.items()},
        n={str(k): int(v) for k, v in lat_tab.sum(axis=1).items()},
        lt1s_vs_4s_diff=round(hi_vs_lo["diff_pctp"], 2), lt1s_vs_4s_p=hi_vs_lo["p_value"])

    # 지연 구간별 1차 시도 실패율 (이벤트 단위)
    ev["lat_bucket"] = pd.cut(ev["latency_ms"], bins=[0, 500, 1000, 2000, 4000, np.inf],
                              labels=["<0.5s", "0.5~1s", "1~2s", "2~4s", "4s+"])
    lat_fail = ev.groupby("lat_bucket", observed=True)["is_success"].agg(["count", "sum"])
    lat_fail["fail_pct"] = ((lat_fail["count"] - lat_fail["sum"]) / lat_fail["count"] * 100).round(2)
    metrics["latency_fail_by_bucket"] = {str(k): dict(events=int(r["count"]),
                                                     fail_pct=float(r["fail_pct"]) & 0 if False else round(float(r["fail_pct"]), 2))
                                        for k, r in lat_fail.iterrows()}
    fail_tab = pd.crosstab(ev["lat_bucket"], 1 - ev["is_success"])
    metrics["latency_fail_chi2_p"] = chi2_test(fail_tab)["p_value"]

    # -------------------------------------------------------------- 검정 5: 재시도
    att = (ev.assign(attempt_no=ev.groupby(["session_id", "step_no"]).cumcount() + 1)
             .groupby(["session_id", "step_no"])["is_success"].agg(list))
    retry_first_fail = (ev.assign(attempt_no=ev.groupby(["session_id", "step_no"]).cumcount() + 1)
                        .groupby(["session_id", "step_no"])
                        .agg(first=("is_success", "first"), ever=("is_success", "max"),
                             attempts=("is_success", "size")))
    os_retry = retry_first_fail[retry_first_fail.attempts > 1]
    first_fail = retry_first_fail[retry_first_fail["first"] == 0]
    metrics["retry"] = dict(session_step_units=int(len(retry_first_fail)),
                            first_try_fail_units=int(len(first_fail)),
                            first_try_fail_pct=round(float(len(first_fail) / len(retry_first_fail) * 100), 2),
                            retried_units=int(len(os_retry)),
                            retry_attempt_pct=round(float(len(os_retry) / len(first_fail) * 100), 2),
                            recovered_after_retry=int(os_retry["ever"].sum()),
                            recovered_pct=round(float(os_retry["ever"].mean() * 100), 2),
                            recovered_of_first_fail_pct=round(float(os_retry["ever"].sum() / len(first_fail) * 100), 2))
    # ID_MISMATCH만 따로: 다시 찍어도 안 풀리는 오류인지
    fail_by_err = (ev[ev.is_success == 0]
                   .groupby(["session_id", "step_no", "error_code"])
                   .size().reset_index(name="fails"))
    recov = (ev[ev.is_success == 1].groupby(["session_id", "step_no"]).size()
             .rename("successes").reset_index())
    merged = fail_by_err.merge(recov, on=["session_id", "step_no"], how="left").fillna({"successes": 0})
    err_agg = (merged.assign(recovered=(merged.successes > 0).astype(int))
               .groupby("error_code")
               .agg(fails=("fails", "sum"), recovered=("recovered", "sum")))
    err_agg["recovered_pct"] = (err_agg.recovered / err_agg.fails * 100).round(2)
    metrics["error_recovery"] = {k: dict(fails=int(r.fails), recovered_pct=float(r.recovered_pct))
                                 for k, r in err_agg.iterrows()}
    idm = err_agg.loc["ID_MISMATCH"]
    oth = err_agg.drop(index="ID_MISMATCH")
    idm_test = two_prop(int(oth.recovered.sum()), int(oth.fails.sum()),
                        int(idm.recovered), int(idm.fails))
    metrics["id_mismatch_vs_others"] = dict(id_mismatch_pct=round(idm_test["p_b"], 2),
                                            others_pct=round(idm_test["p_a"], 2), p_value=idm_test["p_value"])

    # -------------------------------------------------------------- 로지스틱 회귀 (교란 통제)
    model_df = us.copy()
    model_df["hour"] = pd.to_datetime(model_df["first_event_time"]).dt.hour
    model_df["is_night"] = (model_df["hour"] < 6).astype(int)
    model_df["is_android"] = (model_df["device_os"] == "Android").astype(int)
    model_df["channel"] = pd.Categorical(model_df["channel"],
                                         categories=["organic", "referral", "paid_search", "sns_ad", "affiliate"])
    model_df["network_type"] = pd.Categorical(model_df["network_type"])
    model_df["app_version"] = pd.Categorical(model_df["app_version"])
    fit = logit("is_converted ~ is_android + channel + network_type + app_version + is_night",
                data=model_df).fit(disp=False)
    ci = fit.conf_int()
    keep = [k for k in fit.params.index if k.startswith(("is_android", "channel", "is_night"))]
    metrics["logit"] = {k: dict(coef=float(fit.params[k]), odds_ratio=float(np.exp(fit.params[k])),
                                ci=(float(np.exp(ci.loc[k, 0])), float(np.exp(ci.loc[k, 1]))),
                                p_value=float(fit.pvalues[k])) for k in keep}
    metrics["logit_n"] = int(fit.nobs)

    # -------------------------------------------------------------- 다중 비교 보정
    raw_p = {
        "OS 전환율 차이": os_diff["p_value"],
        "채널별 전환율 차이": ch_test["p_value"],
        "시간대(새벽) 전환율 차이": h_diff["p_value"],
        "본인인증 실패율 새벽 vs 주간": auth_diff["p_value"],
        "신분증 지연 구간별 전환율": lat_test["p_value"],
        "신분증 지연 추세": float(p_trend),
        "ID_MISMATCH 회복률": idm_test["p_value"],
    }
    adj = bh_adjust(raw_p)
    metrics["multiple_comparison"] = {k: dict(raw=float(raw_p[k]), bh=float(adj[k])) for k in raw_p}

    # -------------------------------------------------------------- 액션 기대효과
    # 단계별 도달 수를 실제 세그먼트 단위로 계산해 두고, 통과율을 바꿔 최종 개설 수를 재계산한다.
    max_step = ev[ev.is_success == 1].groupby("user_id")["step_no"].max()
    seg = us.set_index("user_id").join(max_step.rename("max_step"))

    def counterfactual(segment_mask: pd.Series, step_adj: dict[int, float]) -> int:
        """특정 세그먼트의 특정 단계 통과율을 바꿨을 때 최종 개설 유저 수(전체)."""
        base = int(seg["is_converted"].sum())
        gained = 0.0
        sub = seg[segment_mask]
        for step, new_pass in step_adj.items():
            reached = int((sub["max_step"] >= step).sum())
            old_pass = (sub["max_step"] >= step + 1).sum() / reached if reached else 0
            extra = reached * max(0.0, new_pass - old_pass)
            # 이후 단계 통과율은 이 세그먼트의 관측값을 그대로 쓴다
            downstream = 1.0
            for s in range(step + 1, 8):
                r = int((sub["max_step"] >= s).sum())
                if r == 0:
                    downstream = 0.0
                    break
                downstream *= (sub["max_step"] >= s + 1).sum() / r
            gained += extra * downstream
        return base + int(round(gained))

    # (1) Android 신분증 단계를 iOS 수준으로
    # 주의: "신분증 검증까지 간 유저"만 보면 OS 차이가 사라진다(이미 통과한 사람만 남아 선택편향).
    # 그래서 격차가 실제로 생기는 구간 = 신분증 촬영 통과(5→6단계)를 조정 대상으로 삼는다.
    ios = seg[seg.device_os == "iOS"]
    android = seg[seg.device_os == "Android"]

    def pass_rate(df: pd.DataFrame, step: int) -> float:
        reached = int((df.max_step >= step).sum())
        return float((df.max_step >= step + 1).sum() / reached) if reached else 0.0

    ios_pass5, android_pass5 = pass_rate(ios, 5), pass_rate(android, 5)
    ios_pass6 = pass_rate(ios, 6)
    android_pass6 = pass_rate(android, 6)
    new_total_a1 = counterfactual(seg.device_os == "Android", {5: ios_pass5})
    metrics["action_android"] = dict(
        ios_pass5_pct=round(ios_pass5 * 100, 2), android_pass5_pct=round(android_pass5 * 100, 2),
        gap_pctp=round((ios_pass5 - android_pass5) * 100, 2),
        android_users_reaching_step5=int((android.max_step >= 5).sum()),
        ios_pass6_pct=round(ios_pass6 * 100, 2), android_pass6_pct=round(android_pass6 * 100, 2),
        added_accounts=int(new_total_a1 - conv_users),
        new_conversion_pct=round(new_total_a1 / n_users * 100, 2))

    # (2) sns_ad 유입 전환율을 organic 수준으로 (절반/전체 두 가지 시나리오)
    sns = seg[seg.channel == "sns_ad"]
    org = seg[seg.channel == "organic"]
    sns_rate = sns.is_converted.mean()
    org_rate = org.is_converted.mean()
    half_gain = int(round(len(sns) * (org_rate - sns_rate) * 0.5))
    full_gain = int(round(len(sns) * (org_rate - sns_rate)))
    metrics["action_channel"] = dict(
        sns_n=int(len(sns)), sns_pct=round(float(sns_rate) * 100, 2), organic_pct=round(float(org_rate) * 100, 2),
        gap_pctp=round(float(org_rate - sns_rate) * 100, 2),
        added_half=half_gain, added_full=full_gain,
        new_conversion_half_pct=round((conv_users + half_gain) / n_users * 100, 2),
        new_conversion_full_pct=round((conv_users + full_gain) / n_users * 100, 2))

    # (3) 새벽 본인인증 실패율을 주간 수준으로 (문자 지연·발송 실패가 몰리는 구간 = 3→4, 4→5단계)
    night_users = seg[seg.index.isin(hb.loc[hb.band == "00-06 새벽", "user_id"])]
    day_users = seg[~seg.index.isin(night_users.index)]
    night_pass4, day_pass4 = pass_rate(night_users, 4), pass_rate(day_users, 4)
    new_total_a3 = counterfactual(seg.index.isin(night_users.index), {4: day_pass4})
    added_a3 = int(new_total_a3 - conv_users)
    metrics["action_night_auth"] = dict(night_pass4_pct=round(night_pass4 * 100, 2),
                                        day_pass4_pct=round(day_pass4 * 100, 2),
                                        night_users=int(len(night_users)), added_accounts=added_a3,
                                        new_conversion_pct=round((conv_users + added_a3) / n_users * 100, 2))

    # (4) ID_MISMATCH 안내 개선으로 회복률을 다른 오류 수준(50%)까지 올리기
    idm_reach = seg[seg.max_step == 7]   # 신분증 검증 단계에서 막힌 유저
    idm_gap = max(0.0, 0.50 - float(idm.recovered / idm.fails))
    step7_to_8 = (seg.max_step >= 8).sum() / max(1, (seg.max_step >= 7).sum())
    added_a4 = int(round(float(idm.fails) * idm_gap * float(step7_to_8)))
    metrics["action_id_mismatch"] = dict(current_recovery_pct=round(float(idm.recovered / idm.fails * 100), 2),
                                         fail_events=int(idm.fails), added_accounts=added_a4,
                                         step7_to_8_pct=round(float(step7_to_8) * 100, 2))

    # -------------------------------------------------------------- A/B 표본수
    p0 = conv_users / n_users
    mde_list = [0.02, 0.03, 0.05]
    metrics["ab_sample"] = {f"+{int(m * 100)}%p": required_sample(p0, p0 + m) for m in mde_list}
    # 세그먼트 단위 검증(Android 신분증 촬영 통과율) 표본수
    metrics["ab_sample_android_step6"] = required_sample(android_pass5, ios_pass5)

    # 현재 유입 속도로 실험을 끝내려면 얼마나 걸리는지 (3개월 92일 기준 일평균)
    days = 92
    daily_users = n_users / days
    daily_step5 = float((seg.max_step >= 5).sum()) / days
    import math
    metrics["ab_timeline"] = dict(
        segment_weeks=int(math.ceil(metrics["ab_sample_android_step6"] * 2 / daily_step5 / 7)),
        overall_weeks=int(math.ceil(metrics["ab_sample"]["+2%p"] * 2 / daily_users / 7)),
        daily_users=round(daily_users, 1), daily_step5=round(daily_step5, 1))

    # -------------------------------------------------------------- 출력
    w("## 2. 가설 검증")
    w("")
    w("### 가설 1: OS에 따라 최종 전환율이 다르다")
    w(f"- iOS {metrics['os']['ios_pct']}% (n={metrics['os']['ios_n']:,}) vs Android {metrics['os']['android_pct']}% "
      f"(n={metrics['os']['android_n']:,}) → 차이 {metrics['os']['diff_pctp']:+.2f}%p, "
      f"95% CI [{metrics['os']['ci'][0]}, {metrics['os']['ci'][1]}]")
    w(f"- 카이제곱 p={metrics['os']['p_value']:.2e}, Cramér's V={metrics['os']['cramers_v']:.3f} (효과크기는 작음)")
    w("")
    w("### 가설 2: 유입 채널에 따라 전환율이 다르다")
    w(f"- 카이제곱 p={ch_test['p_value']:.2e}, Cramér's V={ch_test['cramers_v']:.3f}")
    w("")
    w("| 채널 | 유저 | 완료 | 전환율 | 95% CI |")
    w("|---|---:|---:|---:|---|")
    for ch, r in sorted(ch_rows.items(), key=lambda kv: -kv[1]["rate"]):
        w(f"| {ch} | {r['n']:,} | {r['converted']:,} | {r['rate']}% | {r['ci'][0]}~{r['ci'][1]}% |")
    w("")
    w("### 가설 3: 새벽 유입은 전환율이 낮다")
    w(f"- 새벽 {metrics['hour_band']['night_pct']}% vs 그 외 시간대 {metrics['hour_band']['day_pct']}% "
      f"({metrics['hour_band']['diff_pctp']:+.2f}%p), p={metrics['hour_band']['p_value']:.2e}")
    w(f"- 본인인증(요청·완료) 단계 실패율: 새벽 {metrics['auth_night_vs_day']['night_fail_pct']}% vs "
      f"주간 {metrics['auth_night_vs_day']['day_fail_pct']}% (p={metrics['auth_night_vs_day']['p_value']:.2e})")
    w("")
    w("### 가설 4: 신분증 촬영 단계의 지연이 클수록 완주율이 낮다")
    w(f"- 지연 구간별 완주율: " + ", ".join(f"{k} {v}%" for k, v in metrics["latency_id_capture"]["rates"].items()))
    w(f"- 카이제곱 p={metrics['latency_id_capture']['chi2_p']:.2e}, 경향 검정 p={metrics['latency_id_capture']['trend_p']:.2e} "
      f"(상관계수 r={metrics['latency_id_capture']['trend_r']:.3f})")
    w(f"- 1초 미만 vs 4초 이상 차이 {metrics['latency_id_capture']['lt1s_vs_4s_diff']:+.2f}%p "
      f"(p={metrics['latency_id_capture']['lt1s_vs_4s_p']:.2e})")
    w("")
    w("### 가설 5: 재시도하면 대부분 해결된다 (그리고 예외가 있다)")
    w(f"- 1차 시도 실패 {metrics['retry']['first_try_fail_pct']}% (단계·세션 단위 {metrics['retry']['session_step_units']:,}건 중 "
      f"{metrics['retry']['first_try_fail_units']:,}건)")
    w(f"- 1차 실패 {metrics['retry']['first_try_fail_units']:,}건 중 재시도까지 간 건 {metrics['retry']['retried_units']:,}건"
      f"({metrics['retry']['retry_attempt_pct']}%), 그중 {metrics['retry']['recovered_pct']}%가 성공"
      f" → 전체 1차 실패 대비 회복률 {metrics['retry']['recovered_of_first_fail_pct']}%")
    w(f"- 다만 ID_MISMATCH는 회복률 {metrics['id_mismatch_vs_others']['id_mismatch_pct']}%로 다른 오류"
      f"({metrics['id_mismatch_vs_others']['others_pct']}%)보다 낮다 (p={metrics['id_mismatch_vs_others']['p_value']:.2e})")
    w("")
    w("### 로지스틱 회귀: 채널·네트워크·앱버전을 통제한 뒤에도 OS 효과가 남는가")
    w("")
    w("| 변수 | 오즈비 | 95% CI | p |")
    w("|---|---:|---|---:|")
    for k, v in metrics["logit"].items():
        w(f"| {k} | {v['odds_ratio']:.3f} | {v['ci'][0]:.3f}~{v['ci'][1]:.3f} | {v['p_value']:.2e} |")
    w("")
    w(f"- 표본 {metrics['logit_n']:,}명, 기준 범주: iOS / organic / wifi / 앱 3.2.0 / 주간")
    w("")
    w("## 3. 다중 비교 보정 (Benjamini-Hochberg)")
    w("")
    w("| 검정 | 원 p값 | 보정 p값 |")
    w("|---|---:|---:|")
    for k, v in metrics["multiple_comparison"].items():
        w(f"| {k} | {v['raw']:.2e} | {v['bh']:.2e} |")
    w("")
    w("## 4. 액션 아이템 기대효과")
    w("")
    a1, a2, a3, a4 = (metrics["action_android"], metrics["action_channel"],
                      metrics["action_night_auth"], metrics["action_id_mismatch"])
    w(f"- **신분증 촬영 단계 OS 격차 해소**: Android 5→6단계 통과율 {a1['android_pass5_pct']}% → iOS 수준 "
      f"{a1['ios_pass5_pct']}% 가정. 신분증 단계에 온 Android 유저 {a1['android_users_reaching_step5']:,}명 기준 "
      f"+{a1['added_accounts']:,}계좌 (전환율 {metrics['user_conversion_pct']}% → {a1['new_conversion_pct']}%)")
    w(f"- **sns_ad 유입 온보딩 개선**: {a2['sns_pct']}% → organic {a2['organic_pct']}% 기준 "
      f"+{a2['added_full']:,}계좌(전액 회복) / +{a2['added_half']:,}계좌(절반 회복)")
    w(f"- **새벽 본인인증 지연·실패 완화**: 새벽 유저 4→5단계 통과율 {a3['night_pass4_pct']}% → 주간 수준 "
      f"{a3['day_pass4_pct']}% 가정, +{a3['added_accounts']:,}계좌 (새벽 유입 {a3['night_users']:,}명)")
    w(f"- **ID_MISMATCH 안내 개선**: 회복률 {a4['current_recovery_pct']}% → 50% 가정 "
      f"(실패 {a4['fail_events']:,}건 × 신분증 검증→개설 통과율 {a4['step7_to_8_pct']}%), +{a4['added_accounts']:,}계좌")
    w("")
    w("## 5. A/B 테스트 필요 표본 수 (양측 5%, 검정력 80%)")
    w("")
    w("| 목표 개선폭 | 그룹당 필요 표본 |")
    w("|---|---:|")
    for k, v in metrics["ab_sample"].items():
        w(f"| {k} | {v:,} |")
    w("")
    w(f"- Android 신분증 촬영 통과율을 iOS 수준으로 올리는 실험: 그룹당 {metrics['ab_sample_android_step6']:,}명 필요 "
      f"(5단계 도달 유저 기준)")
    w(f"- 현재 유입(일평균 유저 {metrics['ab_timeline']['daily_users']}명, 5단계 도달 {metrics['ab_timeline']['daily_step5']}명)으로는 "
      f"세그먼트 실험 약 {metrics['ab_timeline']['segment_weeks']}주, 전체 전환율 +2%p 실험 약 {metrics['ab_timeline']['overall_weeks']}주")
    w("")

    (RES / "stats_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (RES / "stats_summary.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
