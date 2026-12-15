-- 04_latency_impact.sql
--
-- 목적: API 지연(latency_ms)과 에러가 단계 이탈에 어떻게 연결되는지 본다.
--       -> "이탈 원인" 차트와 통계 검정(로지스틱 회귀)의 입력이 되는 쿼리.
-- 문법: DuckDB 기준.

-- @name: latency_bucket_failure
-- 지연 구간별 1차 시도 실패율. 같은 단계 안에서 비교해야 지연의 효과가 드러난다.
WITH ev AS (
    SELECT * FROM read_csv_auto('data/events.csv')
),
bucketed AS (
    SELECT step_no,
           step_label,
           CASE WHEN latency_ms < 500   THEN '1) <0.5s'
                WHEN latency_ms < 1000  THEN '2) 0.5~1s'
                WHEN latency_ms < 2000  THEN '3) 1~2s'
                WHEN latency_ms < 4000  THEN '4) 2~4s'
                ELSE '5) 4s+' END AS latency_bucket,
           is_success
    FROM ev
)
SELECT latency_bucket,
       COUNT(*)                                AS events,
       SUM(1 - is_success)                     AS failures,
       ROUND(AVG(1 - is_success) * 100, 2)     AS fail_pct
FROM bucketed
GROUP BY latency_bucket
ORDER BY latency_bucket;

-- @name: latency_bucket_by_step
-- 신분증 단계(6·7)만 따로: 지연이 긴 구간에서 실패가 얼마나 더 나는지.
WITH ev AS (
    SELECT * FROM read_csv_auto('data/events.csv')
)
SELECT step_no,
       step_label,
       CASE WHEN latency_ms < 2000 THEN '1) <2s'
            WHEN latency_ms < 4000 THEN '2) 2~4s'
            WHEN latency_ms < 8000 THEN '3) 4~8s'
            ELSE '4) 8s+' END                           AS latency_bucket,
       COUNT(*)                                        AS events,
       ROUND(AVG(1 - is_success) * 100, 2)              AS fail_pct
FROM ev
WHERE step_no IN (6, 7)
GROUP BY step_no, step_label, latency_bucket
ORDER BY step_no, latency_bucket;

-- @name: latency_session_drop
-- 신분증 촬영 단계까지 온 세션만 골라, 그 단계의 지연 구간별로 계좌개설 도달률을 비교한다.
-- 전체 세션으로 비교하면 빨리 이탈한 세션은 6단계까지 가지도 못해 지연이 낮게 잠혀서 해석이 뒤집힌다(교란).
WITH ev AS (
    SELECT * FROM read_csv_auto('data/events.csv')
),
id_step AS (
    SELECT session_id,
           MIN(latency_ms) AS id_capture_latency,
           MAX(CASE WHEN step_no = 8 AND is_success = 1 THEN 1 ELSE 0 END) AS converted
    FROM ev
    WHERE step_no = 6
    GROUP BY session_id
),
session_conv AS (
    SELECT s.session_id,
           i.id_capture_latency,
           MAX(CASE WHEN s.step_no = 8 AND s.is_success = 1 THEN 1 ELSE 0 END) AS converted
    FROM ev s
    JOIN id_step i USING (session_id)
    GROUP BY s.session_id, i.id_capture_latency
)
SELECT CASE WHEN id_capture_latency < 1000 THEN '1) <1s'
            WHEN id_capture_latency < 2000 THEN '2) 1~2s'
            WHEN id_capture_latency < 4000 THEN '3) 2~4s'
            ELSE '4) 4s+' END                                                   AS id_capture_latency_bucket,
       COUNT(*)                                                                 AS sessions_reaching_id,
       SUM(converted)                                                           AS converted_sessions,
       ROUND(AVG(converted) * 100, 2)                                           AS conversion_pct
FROM session_conv
GROUP BY id_capture_latency_bucket
ORDER BY id_capture_latency_bucket;

-- @name: drop_reason_mix
-- 이탈이 일어난 지점의 사유 구성: (a) 에러로 실패 (b) 에러 없이 다음 화면에서 나감.
-- 유저별 마지막 이벤트를 기준으로 나눈다.
WITH ev AS (
    SELECT * FROM read_csv_auto('data/events.csv')
),
last_event AS (
    SELECT user_id,
           event_time,
           event_id,
           step_no,
           step_label,
           is_success,
           error_code,
           ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY event_time DESC, event_id DESC) AS rn
    FROM ev
),
conv AS (
    SELECT user_id, MAX(CASE WHEN step_no = 8 AND is_success = 1 THEN 1 ELSE 0 END) AS converted
    FROM ev GROUP BY user_id
)
SELECT CASE WHEN l.is_success = 0                  THEN '1) 에러 발생 후 이탈'
            WHEN l.error_code IS NULL AND l.is_success = 1 THEN '2) 에러 없이 화면 이탈'
            ELSE '3) 기타' END                                                AS drop_reason,
       l.step_no                                                             AS last_step_no,
       l.step_label                                                          AS last_step_label,
       COUNT(*)                                                              AS users
FROM last_event l
JOIN conv c USING (user_id)
WHERE l.rn = 1 AND c.converted = 0
GROUP BY drop_reason, l.step_no, l.step_label
ORDER BY drop_reason, users DESC;

-- @name: drop_reason_summary
-- 위 결과를 사유별로 합친 요약 (문서에 쓰는 숫자).
WITH ev AS (
    SELECT * FROM read_csv_auto('data/events.csv')
),
last_event AS (
    SELECT user_id,
           step_no,
           is_success,
           error_code,
           ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY event_time DESC, event_id DESC) AS rn
    FROM ev
),
conv AS (
    SELECT user_id, MAX(CASE WHEN step_no = 8 AND is_success = 1 THEN 1 ELSE 0 END) AS converted
    FROM ev GROUP BY user_id
)
SELECT CASE WHEN l.is_success = 0                  THEN '1) 에러 발생 후 이탈'
            WHEN l.error_code IS NULL AND l.is_success = 1 THEN '2) 에러 없이 화면 이탈'
            ELSE '3) 기타' END                     AS drop_reason,
       COUNT(*)                                    AS users,
       ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS share_pct
FROM last_event l
JOIN conv c USING (user_id)
WHERE l.rn = 1 AND c.converted = 0
GROUP BY drop_reason
ORDER BY drop_reason;
