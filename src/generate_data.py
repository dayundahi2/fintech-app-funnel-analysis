"""
비대면 계좌개설 앱 이벤트 로그 생성기 (합성 데이터)

이 스크립트가 만드는 데이터는 실제 서비스 로그가 아니라, 실제 핀테크 앱이 남기는
이벤트 로그 스키마와 그간 공개된 온보딩 이탈 관련 수치를 참고해 분포를 설계한 합성 데이터다.
(생성 근거는 README 3장 '데이터' 참고)

실행:
    python src/generate_data.py

출력:
    data/events.csv   이벤트 단위 로그 (사실 테이블)
    data/users.csv    사용자 단위 속성 (차원 테이블)

난수 시드는 고정이라 같은 조건에서 항상 같은 파일이 만들어진다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

SEED = 20261215
N_USERS = 15_000
PERIOD_START = pd.Timestamp("2026-08-01 00:00:00")
PERIOD_END = pd.Timestamp("2026-10-31 23:59:59")

# ---------------------------------------------------------------- 퍼널 단계 정의
# (event_name, 화면/행위 이름, 기본 기술실패율, API 응답 지연 중앙값(ms),
#  성공 직후 다음 단계로 안 넘어가고 나가는 비율, 실패 시 재시도 확률)
STEPS = [
    # 앱 실행 단계는 실패하면 로그 자체가 남지 않으므로 퍼널 시작점은 "앱 실행 성공"으로 둔다.
    dict(name="app_launch",     label="앱 실행·랜딩",          fail=0.000, lat=420,  abandon=0.020, retry=0.60,
         errors=("NETWORK_DROP", "SERVER_5XX")),
    dict(name="terms_view",   label="약관 화면 진입",        fail=0.008, lat=380,  abandon=0.150, retry=0.50,
         errors=("SERVER_5XX", "NETWORK_DROP")),
    dict(name="terms_agree",    label="약관 동의 완료",        fail=0.006, lat=260,  abandon=0.070, retry=0.50,
         errors=("SERVER_5XX", "NETWORK_DROP")),
    dict(name="auth_request",   label="본인인증 요청(문자 발송)", fail=0.025, lat=700,  abandon=0.045, retry=0.70,
         errors=("AUTH_TIMEOUT", "SERVER_5XX")),
    dict(name="auth_verified",  label="본인인증 완료",         fail=0.080, lat=520,  abandon=0.095, retry=0.62,
         errors=("SMS_CODE_MISMATCH", "AUTH_TIMEOUT")),
    dict(name="id_capture",     label="신분증 촬영·OCR",       fail=0.100, lat=1200, abandon=0.040, retry=0.55,
         errors=("OCR_LOW_QUALITY", "NETWORK_DROP")),
    dict(name="id_verified",    label="신분증 검증 완료",      fail=0.060, lat=1500, abandon=0.055, retry=0.50,
         errors=("ID_MISMATCH", "OCR_LOW_QUALITY")),
    dict(name="account_opened", label="계좌개설 완료",         fail=0.018, lat=900,  abandon=0.000, retry=0.85,
         errors=("SERVER_5XX", "AUTH_TIMEOUT")),
]

# 이전 단계 성공 후 다음 단계 이벤트까지 걸리는 사용자 조작 시간(초, 중앙값)
THINK_SECONDS = [0, 4, 22, 6, 40, 55, 8, 15]

CHANNELS = ["organic", "referral", "paid_search", "sns_ad", "affiliate"]
CHANNEL_P = [0.32, 0.18, 0.20, 0.20, 0.10]

# 채널별 이탈 성향 (의도가 낮은 유입일수록 화면만 보고 나가는 비율이 높다)
CHANNEL_ABANDON_MULT = {
    "organic": 0.85,
    "referral": 0.55,
    "paid_search": 1.45,
    "sns_ad": 1.75,
    "affiliate": 1.25,
}

# 시간대별 유입 가중치 (08~10시, 20~22시 피크, 새벽 6% 수준)
HOUR_WEIGHTS = np.array(
    [1.2, 0.8, 0.5, 0.4, 0.4, 0.6, 1.4, 2.6, 3.4, 3.2, 3.0, 3.2,
     3.6, 3.4, 3.0, 2.8, 2.8, 2.9, 3.1, 3.4, 3.8, 4.2, 3.6, 2.2]
)
HOUR_WEIGHTS = HOUR_WEIGHTS / HOUR_WEIGHTS.sum()

WEEKDAY_MULT = np.array([0.95] * 5 + [1.10, 1.15])  # 월~일


def sample_first_event_time(rng: np.random.Generator, n: int) -> pd.DatetimeIndex:
    """가입 시도 시각을 주중/주말·시간대 가중치에 따라 뽑는다."""
    days = pd.date_range(PERIOD_START.normalize(), PERIOD_END.normalize(), freq="D")
    day_w = WEEKDAY_MULT[days.day_of_week]
    day_w = day_w / day_w.sum()

    out = []
    for d, h in zip(rng.choice(days, size=n, p=day_w), rng.choice(24, size=n, p=HOUR_WEIGHTS)):
        base = pd.Timestamp(d) + pd.Timedelta(hours=int(h), minutes=int(rng.integers(0, 60)),
                                              seconds=int(rng.integers(0, 60)))
        out.append(base)
    return pd.DatetimeIndex(out)


def build_users(rng: np.random.Generator) -> pd.DataFrame:
    user_id = [f"u{ i:06d}" for i in range(1, N_USERS + 1)]
    device_os = rng.choice(["iOS", "Android"], size=N_USERS, p=[0.46, 0.54])

    # 기기 성능 등급: iOS는 상위 기기 비중이 높고 Android는 저가 기기가 섞인다
    tier = np.where(
        device_os == "iOS",
        rng.choice(["high", "mid", "low"], size=N_USERS, p=[0.55, 0.40, 0.05]),
        rng.choice(["high", "mid", "low"], size=N_USERS, p=[0.30, 0.45, 0.25]),
    )
    # 구버전 앱은 카메라/OCR 처리 로직이 낡아 신분증 단계 실패가 많다는 설정
    app_version = rng.choice(["3.2.0", "3.1.4", "3.0.9"], size=N_USERS, p=[0.62, 0.28, 0.10])
    channel = rng.choice(CHANNELS, size=N_USERS, p=CHANNEL_P)
    network_type = rng.choice(["wifi", "5g", "lte"], size=N_USERS, p=[0.60, 0.25, 0.15])
    first_event_time = sample_first_event_time(rng, N_USERS)

    return pd.DataFrame({
        "user_id": user_id,
        "device_os": device_os,
        "device_tier": tier,
        "app_version": app_version,
        "channel": channel,
        "network_type": network_type,
        "first_event_time": first_event_time,
    })


def fail_multiplier(step_name: str, u: dict, hour: int) -> float:
    """단계 실패 확률에 곱해지는 조건 배수."""
    m = 1.0
    if u["device_os"] == "Android":
        m *= {"id_capture": 1.90, "id_verified": 1.30, "app_launch": 1.15}.get(step_name, 1.0)
    if u["device_tier"] == "low":
        m *= {"id_capture": 1.40, "app_launch": 1.30, "terms_view": 1.15}.get(step_name, 1.0)
    if u["app_version"] == "3.0.9":
        m *= {"id_capture": 1.45, "terms_view": 1.30}.get(step_name, 1.0)
    elif u["app_version"] == "3.1.4":
        m *= {"id_capture": 1.18}.get(step_name, 1.0)

    m *= {"wifi": 1.0, "5g": 1.08, "lte": 1.30}[u["network_type"]]

    if 0 <= hour < 6:  # 새벽: 문자 지연·발송 실패가 늘고 집중도도 떨어진다
        m *= {"auth_request": 2.20, "auth_verified": 1.80, "id_verified": 1.20}.get(step_name, 1.10)
    return m


def draw_latency(step: dict, u: dict, rng: np.random.Generator) -> float:
    """API 응답 지연(ms). 로그노멀 + 네트워크·기기·서버 스파이크."""
    base = step["lat"] * np.exp(rng.normal(0, 0.45))
    base *= {"wifi": 1.0, "5g": 1.12, "lte": 1.70}[u["network_type"]]
    base *= {"high": 1.0, "mid": 1.15, "low": 1.50}[u["device_tier"]]
    if rng.random() < 0.03:  # 서버 순간 부하
        base *= rng.uniform(2.0, 4.0)
    return float(np.round(base, 1))


def simulate_user(u: dict, uid: str, rng: np.random.Generator):
    """사용자 한 명의 세션·이벤트·재시도·재방문을 시뮬레이션한다."""
    rows = []
    t = u["first_event_time"]
    session_seq = 1
    next_step = 0          # 다음에 수행할 단계 index
    converted = False
    opened_at = pd.NaT
    drop_step = None       # 마지막으로 도달한 단계 index

    eid = 0
    while True:
        session_id = f"{uid}-s{session_seq}"
        step_i = next_step
        session_ended = False
        retries_in_step = 0

        while step_i < len(STEPS):
            step = STEPS[step_i]
            hour = t.hour
            attempt = 1
            step_done = False

            while True:
                latency = draw_latency(step, u, rng)
                p_fail = 1 - (1 - min(0.60, step["fail"] * fail_multiplier(step["name"], u, hour))) * (
                    1 - (0.0 if latency < 3000 else min(0.15, (latency - 3000) / 15000))
                )
                failed = rng.random() < p_fail

                if failed:
                    err = rng.choice(step["errors"])
                    rows.append(dict(
                        event_id=f"e{eid + 1:08d}", user_id=uid, session_id=session_id,
                        session_seq=session_seq, event_time=t, event_name=step["name"],
                        step_no=step_i + 1, step_label=step["label"], attempt_no=attempt,
                        is_success=0, error_code=err, latency_ms=latency,
                    ))
                    eid += 1
                    t += pd.Timedelta(seconds=int(max(1, rng.exponential(8))))

                    # 재시도 확률: 시도가 반복될수록 포기 확률이 올라간다.
                    # 신분증 정보 불일치(ID_MISMATCH)는 다시 찍어도 풀리지 않는 경우가 많다.
                    p_retry = step["retry"] * (0.55 ** (attempt - 1))
                    if err == "ID_MISMATCH":
                        p_retry *= 0.40
                    if attempt < 4 and rng.random() < p_retry:
                        attempt += 1
                        retries_in_step += 1
                        t += pd.Timedelta(seconds=int(max(2, rng.exponential(12))))
                        continue
                    drop_step = step_i
                    session_ended = True
                    break

                # --- 단계 성공
                rows.append(dict(
                    event_id=f"e{eid + 1:08d}", user_id=uid, session_id=session_id,
                    session_seq=session_seq, event_time=t, event_name=step["name"],
                    step_no=step_i + 1, step_label=step["label"], attempt_no=attempt,
                    is_success=1, error_code=None, latency_ms=latency,
                ))
                eid += 1
                drop_step = step_i

                if step["name"] == "account_opened":
                    converted = True
                    opened_at = t
                    break

                # 다음 화면으로 안 넘어가고 나가는 경우 (에러 없이도 발생)
                p_ab = step["abandon"] * CHANNEL_ABANDON_MULT[u["channel"]]
                p_ab *= 1 + 0.25 * retries_in_step
                if 0 <= hour < 6:
                    p_ab *= 1.25
                if rng.random() < p_ab:
                    session_ended = True
                    break

                step_i += 1
                t += pd.Timedelta(seconds=int(max(1, np.exp(rng.normal(np.log(THINK_SECONDS[step_i]), 0.5)))))
                step_done = True
                break

            if converted:
                break
            if session_ended:
                break

        if converted or drop_step is None:
            break

        # --- 세션 종료 후 재방문 여부
        # 뒤 단계까지 온 사용자일수록 다시 돌아올 확률이 높다.
        p_return = 0.45 if drop_step >= 5 else (0.30 if drop_step >= 3 else 0.20)
        if session_seq >= 3 or rng.random() > p_return:
            break

        delay_h = min(168.0, rng.exponential(20.0))
        t = t + pd.Timedelta(hours=float(delay_h))
        if t > PERIOD_END:
            break
        session_seq += 1
        next_step = drop_step if rng.random() < 0.85 else max(0, drop_step - 1)

    if not rows:  # 방어적 처리 (발생하지 않아야 함)
        rows.append(dict(
            event_id=f"e{eid + 1:08d}", user_id=uid, session_id=f"{uid}-s1", session_seq=1,
            event_time=t, event_name="app_launch", step_no=1, step_label=STEPS[0]["label"],
            attempt_no=1, is_success=0, error_code="NETWORK_DROP", latency_ms=3000.0,
        ))

    return rows, converted, opened_at, session_seq


def main() -> None:
    rng = np.random.default_rng(SEED)
    users = build_users(rng)

    all_rows = []
    meta = []
    for u in users.to_dict("records"):
        rows, converted, opened_at, n_sessions = simulate_user(u, u["user_id"], rng)
        all_rows.extend(rows)
        meta.append(dict(user_id=u["user_id"], converted=int(converted), opened_at=opened_at,
                         session_count=n_sessions))

    events = pd.DataFrame(all_rows)
    events = events.sort_values(["user_id", "event_time", "event_id"]).reset_index(drop=True)

    # 사용자 속성을 이벤트에 붙여 단일 로그로도 바로 쓸 수 있게 한다 (분석가가 흔히 쓰는 형태)
    dim = users.merge(pd.DataFrame(meta), on="user_id", how="left")
    events = events.merge(dim[["user_id", "device_os", "device_tier", "app_version", "channel", "network_type"]],
                          on="user_id", how="left")

    # 사용자 테이블: 최초 이벤트 시각, 실제 도달 단계(성공 기준), 개설 여부
    reach = events.groupby("user_id").agg(
        last_event_time=("event_time", "max"),
        event_count=("event_id", "count"),
    ).reset_index()
    # 단계 도달 = 그 단계에서 성공한 이벤트가 있음(실패만 남긴 단계는 도달로 보지 않는다)
    reached = (events[events["is_success"] == 1]
               .groupby("user_id")["step_no"].max().rename("last_step_no").reset_index())
    reach = reach.merge(reached, on="user_id", how="left")
    users_out = dim.merge(reach, on="user_id", how="left")
    users_out["last_step_no"] = users_out["last_step_no"].fillna(0).astype(int)
    users_out["is_converted"] = users_out["converted"]
    users_out = users_out[["user_id", "device_os", "device_tier", "app_version", "channel", "network_type",
                           "first_event_time", "last_event_time", "session_count", "event_count",
                           "last_step_no", "is_converted", "opened_at"]]
    users_out = users_out.sort_values("user_id").reset_index(drop=True)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    events.to_csv(DATA_DIR / "events.csv", index=False, encoding="utf-8")
    users_out.to_csv(DATA_DIR / "users.csv", index=False, encoding="utf-8")

    print(f"users: {len(users_out):,}  events: {len(events):,}  sessions: {events['session_id'].nunique():,}")
    print(f"계좌개설 완료율(유저 기준): {users_out['is_converted'].mean() * 100:.2f}%")


if __name__ == "__main__":
    main()
