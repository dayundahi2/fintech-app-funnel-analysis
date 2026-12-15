"""
차트 생성

results/ 의 SQL 결과와 stats_summary.json 만 읽어서 그린다.
(문서에 적힌 숫자와 차트의 숫자가 같은 출처를 쓰도록 하기 위한 것)

실행:
    python src/make_charts.py

출력: outputs/fig1_funnel.png ~ fig5_real_data.png (200dpi)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "outputs"

C_MAIN = "#3182F6"      # 기본 파랑
C_SUB = "#8B95A1"       # 회색
C_WARN = "#F04452"      # 경고 빨강
C_MID = "#FFB020"       # 주황
C_LIGHT = "#E8F3FF"     # 옅은 파랑
GRID = "#E5E8EB"

FONT_CANDIDATES = [
    "/usr/share/fonts/pickle-hwp/NotoSansCJKkr-Regular.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "C:/Windows/Fonts/malgun.ttf",
]


def setup_style() -> None:
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            fm.fontManager.addfont(path)
            font_name = fm.FontProperties(fname=path).get_name()
            plt.rcParams["font.family"] = font_name
            break
    else:
        raise RuntimeError("한글 폰트를 찾지 못했습니다. FONT_CANDIDATES에 폰트 경로를 추가하세요.")
    plt.rcParams.update({
        "axes.unicode_minus": False,
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#D1D6DB",
        "axes.labelcolor": "#333D4B",
        "text.color": "#191F28",
        "xtick.color": "#4E5968",
        "ytick.color": "#4E5968",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "font.size": 11,
    })


def save(fig, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    path = OUT / name
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {path.relative_to(ROOT)}")


def fig1_funnel() -> None:
    """퍼널: (왼쪽) 단계 도달 유저와 누적 전환율, (오른쪽) 단계별 이탈률."""
    df = pd.read_csv(RES / "01_stage_funnel.csv")
    labels = [f"{int(r.step_no)}. {r.step_label}" for r in df.itertuples()]
    high_drop = [bool(pd.notna(r.step_drop_rate) and r.step_drop_rate >= 0.10) for r in df.itertuples()]

    fig, (ax, ax3) = plt.subplots(1, 2, figsize=(13.2, 6.0), gridspec_kw={"width_ratios": [2.0, 1.0]})

    ax.bar(range(len(df)), df.users_reached, width=0.62, zorder=3,
           color=[C_WARN if h else C_MAIN for h in high_drop])
    for i, r in enumerate(df.itertuples()):
        ax.text(i, r.users_reached + 190, f"{r.users_reached:,}", ha="center", va="bottom",
                fontsize=10, fontweight="bold", color="#191F28")
        ax.text(i, 17650, f"{r.cumulative_conversion * 100:.1f}%", ha="center", va="center",
                fontsize=9, color=C_SUB)


    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9.5)
    ax.set_ylabel("도달 유저 (명)")
    ax.set_ylim(0, 18200)
    ax.set_yticks([0, 4000, 8000, 12000, 16000])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.set_title("단계별 도달 유저와 누적 전환율", fontsize=13, fontweight="bold", pad=28)
    ax.text(0, 1.015, "막대 위 검은 숫자 = 도달 유저(명), 맨 위 회색 숫자 = 1단계 대비 누적 전환율",
            transform=ax.transAxes, fontsize=9.3, color=C_SUB, va="bottom")

    # 오른쪽: 단계별 이탈률
    d = df.iloc[1:]
    y = np.arange(len(d))
    colors = [C_WARN if v >= 0.10 else C_SUB for v in d.step_drop_rate]
    ax3.barh(y, d.step_drop_rate * 100, color=colors, height=0.6, zorder=3)
    for i, r in enumerate(d.itertuples()):
        ax3.text(r.step_drop_rate * 100 + 0.3, i, f"{r.step_drop_rate * 100:.1f}%\n-{int(r.dropped_users):,}명",
                 va="center", fontsize=9)
    ax3.set_yticks(y)
    ax3.set_yticklabels([f"{int(r.step_no) - 1}→{int(r.step_no)} {r.step_label}" for r in d.itertuples()], fontsize=9)
    ax3.invert_yaxis()
    ax3.set_xlim(0, 20)
    ax3.set_xlabel("이탈률 (%)")
    ax3.set_title("단계별 이탈률", fontsize=13, fontweight="bold", pad=28)
    ax3.text(0, 1.015, "빨간 막대 = 이탈률 10% 이상", transform=ax3.transAxes, fontsize=9.3, color=C_SUB, va="bottom")
    ax3.grid(axis="y", visible=False)

    fig.tight_layout()
    save(fig, "fig1_funnel.png")


def fig2_segments() -> None:
    stats = json.loads((RES / "stats_summary.json").read_text(encoding="utf-8"))
    seg = pd.read_csv(RES / "03_segment_conversion.csv")
    os_df = seg[seg.segment_type == "device_os"].copy()
    ch_df = seg[seg.segment_type == "channel"].copy().sort_values("conversion_pct")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw={"width_ratios": [1, 2.1]})

    # OS
    os_stats = stats["os"]
    vals = [os_stats["ios_pct"], os_stats["android_pct"]]
    errs = [[vals[0] - os_stats["ci"][0], vals[1] - os_stats["ci"][0]],
            [os_stats["ci"][1] - vals[0], os_stats["ci"][1] - vals[1]]]
    # CI는 차이의 구간만 있으므로 그룹별 CI는 Wilson으로 다시 계산
    from statsmodels.stats.proportion import proportion_confint
    for i, (pct, n) in enumerate([(os_stats["ios_pct"], os_stats["ios_n"]),
                                  (os_stats["android_pct"], os_stats["android_n"])]):
        lo, hi = proportion_confint(int(round(pct / 100 * n)), n, method="wilson")
        errs[0][i] = pct - lo * 100
        errs[1][i] = hi * 100 - pct

    b = ax1.bar(["iOS", "Android"], vals, color=[C_MAIN, C_SUB], width=0.55, zorder=3,
                yerr=errs, capsize=6, error_kw=dict(ecolor="#4E5968", lw=1))
    for rect, v in zip(b, vals):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 3.2, f"{v:.1f}%", ha="center",
                 fontsize=12, fontweight="bold")
    ax1.set_ylim(0, 72)
    ax1.set_ylabel("계좌개설 완료율 (%)")
    ax1.set_title("OS별 완료율", fontsize=12.5, fontweight="bold", pad=34)
    ax1.text(0, 1.005, f"차이 {os_stats['diff_pctp']:+.1f}%p (p={os_stats['p_value']:.1e})",
             transform=ax1.transAxes, fontsize=9.5, color=C_SUB, va="bottom")
    ax1.grid(axis="x", visible=False)

    # 채널
    colors = [C_MAIN] * len(ch_df)
    colors[0] = C_WARN
    bars = ax2.barh(ch_df.segment_value, ch_df.conversion_pct, color=colors, height=0.6, zorder=3)
    ch_groups = stats["channel"]["groups"]
    for rect, (_, r) in zip(bars, ch_df.iterrows()):
        g = ch_groups[r.segment_value]
        ax2.errorbar(r.conversion_pct, rect.get_y() + rect.get_height() / 2,
                     xerr=[[r.conversion_pct - g["ci"][0]], [g["ci"][1] - r.conversion_pct]],
                     fmt="none", ecolor="#4E5968", capsize=4, lw=1)
        ax2.text(g["ci"][1] + 1.2, rect.get_y() + rect.get_height() / 2,
                 f"{r.conversion_pct:.1f}%  (n={r.users:,})", va="center", fontsize=10)
    ax2.set_xlim(0, 84)
    ax2.set_xlabel("계좌개설 완료율 (%)")
    ax2.set_title("유입 채널별 완료율 (95% 신뢰구간)", fontsize=12.5, fontweight="bold", pad=34)
    ax2.text(0, 1.005, f"채널 간 차이 카이제곱 p={stats['channel']['overall_p']:.1e}, Cramér's V={stats['channel']['cramers_v']:.2f}",
             transform=ax2.transAxes, fontsize=9.5, color=C_SUB, va="bottom")
    ax2.grid(axis="y", visible=False)

    fig.suptitle("세그먼트별 계좌개설 완료율", fontsize=14.5, fontweight="bold", y=1.06)
    fig.tight_layout()
    save(fig, "fig2_segments.png")


def fig3_drop_reason() -> None:
    mix = pd.read_csv(RES / "04_drop_reason_mix.csv")
    lat = pd.read_csv(RES / "04_latency_bucket_failure.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.4), gridspec_kw={"width_ratios": [1.35, 1]})

    # 단계별 이탈 사유 (에러 후 이탈 vs 화면 이탈)
    order = [8, 7, 6, 5, 4, 3, 2, 1]  # 뒤 단계부터 위로
    labels = {1: "앱 실행", 2: "약관 화면", 3: "약관 동의", 4: "본인인증 요청",
              5: "본인인증 완료", 6: "신분증 촬영", 7: "신분증 검증", 8: "계좌개설(실패)"}
    err = mix[mix.drop_reason.str.startswith("1)")].set_index("last_step_no")["users"]
    noconv = mix[mix.drop_reason.str.startswith("2)")].set_index("last_step_no")["users"]
    steps = [s for s in order if s in labels]
    labels[8] = "계좌개설 실패"
    y = np.arange(len(steps))
    err_v = [err.get(s, 0) for s in steps]
    noc_v = [noconv.get(s, 0) for s in steps]

    ax1.barh(y, noc_v, color=C_SUB, label="에러 없이 화면 이탈", zorder=3)
    ax1.barh(y, err_v, left=noc_v, color=C_WARN, label="에러 발생 후 이탈", zorder=3)
    for i, s in enumerate(steps):
        total = err_v[i] + noc_v[i]
        ax1.text(total + 55, i, f"{total:,}", va="center", fontsize=9.5, color="#191F28")
    ax1.set_yticks(y)
    ax1.set_yticklabels([labels[s] for s in steps])
    ax1.set_xlabel("이탈 유저 수 (명)")
    ax1.set_xlim(0, 2650)
    ax1.legend(frameon=False, loc="lower right", fontsize=9.5)
    ax1.set_title("어느 단계에서, 왜 멈췄는가", fontsize=12.5, fontweight="bold")
    ax1.grid(axis="y", visible=False)

    # 지연 구간별 1차 시도 실패율
    lat["bucket"] = lat.latency_bucket.str.replace(r"^\d\) ", "", regex=True)
    bars = ax2.bar(lat.bucket, lat.fail_pct, color=[C_LIGHT, "#BCD7FB", "#7EB0F7", C_MAIN, "#1B64DA"],
                   zorder=3, width=0.62)
    for rect, (_, r) in zip(bars, lat.iterrows()):
        ax2.text(rect.get_x() + rect.get_width() / 2, r.fail_pct + 0.5, f"{r.fail_pct:.1f}%",
                 ha="center", fontsize=10.5, fontweight="bold")
        ax2.text(rect.get_x() + rect.get_width() / 2, 0.6, f"{r.events / 1000:.1f}k건",
                 ha="center", fontsize=8.5, color="#333D4B")
    ax2.set_ylabel("1차 시도 실패율 (%)")
    ax2.set_xlabel("API 응답 지연 구간")
    ax2.set_ylim(0, 29)
    ax2.set_title("지연이 길수록 실패가 늘어난다", fontsize=12.5, fontweight="bold")
    ax2.grid(axis="x", visible=False)

    fig.tight_layout()
    save(fig, "fig3_drop_reason.png")


def fig4_retry_latency() -> None:
    att = pd.read_csv(RES / "02_attempt_success_curve.csv")
    att = att[att.attempts >= 30]          # 표본이 너무 적은 시도 순번은 제외
    lat = pd.read_csv(RES / "04_latency_session_drop.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.bar(att.attempt_no.astype(str), att.success_pct, color=[C_MAIN, "#7EB0F7", "#BCD7FB", C_LIGHT][:len(att)],
            zorder=3, width=0.55)
    for rect, (_, r) in zip(ax1.patches, att.iterrows()):
        ax1.text(rect.get_x() + rect.get_width() / 2, r.success_pct + 1.0, f"{r.success_pct:.1f}%",
                 ha="center", fontsize=11, fontweight="bold")
        ax1.text(rect.get_x() + rect.get_width() / 2, 3, f"n={int(r.attempts):,}", ha="center",
                 fontsize=8.5, color="white")
    ax1.set_xlabel("같은 단계에서의 시도 순번")
    ax1.text(0, -0.235, "시도 4회 이상은 표본이 2건뿐이라 제외", transform=ax1.transAxes,
             fontsize=8.5, color=C_SUB)
    ax1.set_ylabel("시도 성공률 (%)")
    ax1.set_ylim(0, 112)
    ax1.set_title("재시도할수록 성공률은 떨어진다", fontsize=12.5, fontweight="bold")
    ax1.grid(axis="x", visible=False)

    lat["bucket"] = lat.id_capture_latency_bucket.str.replace(r"^\d\) ", "", regex=True)
    ax2.plot(lat.bucket, lat.conversion_pct, marker="o", markersize=9, color=C_MAIN, linewidth=2.2, zorder=3)
    for i, (_, r) in enumerate(lat.iterrows()):
        off = (0, 16) if i == 0 else (0, -34)
        ax2.annotate(f"{r.conversion_pct:.1f}%\n(n={int(r.sessions_reaching_id):,})",
                     (r.bucket, r.conversion_pct), textcoords="offset points", xytext=off,
                     ha="center", fontsize=9)
    ax2.set_ylim(60, 84)
    ax2.set_xlabel("신분증 촬영 단계의 API 지연 구간")
    ax2.set_ylabel("이후 계좌개설 도달률 (%)")
    ax2.set_title("신분증 단계에 온 세션만 비교 (교란 제거)", fontsize=12.5, fontweight="bold")
    ax2.grid(axis="x", visible=False)

    fig.tight_layout()
    save(fig, "fig4_retry_latency.png")


def fig5_real_data() -> None:
    """부록: 실제 공개 온보딩 로그로 같은 병목이 보이는지 확인한 결과."""
    path = RES / "real_data_summary.json"
    if not path.exists():
        print("real_data_summary.json 없음 - 부록 차트 생략 (src/real_data_check.py 먼저 실행)")
        return
    d = json.loads(path.read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9), gridspec_kw={"width_ratios": [1.5, 1]})

    # (왼쪽) 화면 단계 도달률: 거의 다 통과하고 승인에서 갈린다
    stages = d["stages"]
    labels = [s["label"] for s in stages]
    vals = [s["pct"] for s in stages]
    xs = np.arange(len(stages))
    ax1.plot(xs, vals, marker="o", markersize=7, color=C_MAIN, linewidth=2.0, zorder=3)
    ax1.fill_between(xs, vals, 60, color=C_LIGHT, alpha=0.55, zorder=2)
    for i, v in enumerate(vals):
        off = (-26, -2) if i == len(vals) - 1 else (0, 12)
        ax1.annotate(f"{v:.1f}%", (i, v), textcoords="offset points", xytext=off,
                     ha="center", fontsize=9.5)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(labels, rotation=22, ha="right", fontsize=9)
    ax1.set_ylim(60, 104)
    ax1.set_ylabel("케이스 도달률 (%)")
    ax1.set_title("화면 도달은 거의 다 한다, 승인에서 갈린다", fontsize=12.5, fontweight="bold", pad=34)
    ax1.annotate(f"실제 온보딩 로그 {d['n_cases']:,}건 (CC BY 4.0)", xy=(0, 1), xycoords="axes fraction",
                 xytext=(0, 5), textcoords="offset points", fontsize=9, color=C_SUB, va="bottom")

    # (오른쪽) 서류·얼굴 인증 단계의 재시도
    retry = d["retry_per_case"]
    items = sorted(retry.items(), key=lambda kv: kv[1])
    keys = [k for k, _ in items]
    vals2 = [v for _, v in items]
    colors = [C_WARN if v >= 1.5 else C_MID if v >= 1.3 else C_SUB for v in vals2]
    bars = ax2.barh(keys, vals2, color=colors, height=0.5, zorder=3)
    for rect, v in zip(bars, vals2):
        ax2.text(v + 0.03, rect.get_y() + rect.get_height() / 2, f"{v:.2f}회", va="center", fontsize=11)
    ax2.set_xlim(0, 2.3)
    ax2.set_xlabel("케이스당 평균 시도 횟수")
    ax2.set_title("서류·얼굴 인증에 재시도가 몰린다", fontsize=12.5, fontweight="bold", pad=34)
    ax2.annotate("같은 활동이 한 케이스에서 몇 번 찍혔는지의 평균", xy=(0, 1), xycoords="axes fraction",
                 xytext=(0, 5), textcoords="offset points", fontsize=9, color=C_SUB, va="bottom")
    ax2.grid(axis="y", visible=False)

    save(fig, "fig5_real_data.png")


if __name__ == "__main__":
    setup_style()
    fig1_funnel()
    fig2_segments()
    fig3_drop_reason()
    fig4_retry_latency()
    fig5_real_data()
