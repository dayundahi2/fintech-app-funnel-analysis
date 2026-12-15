-- 03_segment_conversion.sql
--
-- 목적: OS / 유입 채널 / 시간대 / 신규·재방문 세션별로 전환율과 병목 위치를 비교한다.
--       -> 조건부 집계(FILTER)로 세그먼트를 가로로 펼쳐 비교 가능한 형태로 만든다.
-- 문법: DuckDB 기준.

-- @name: segment_conversion
-- 네 가지 기준을 한 표로 합쳐 세그먼트별 최종 전환율을 비교한다.
WITH ev AS (
    SELECT * FROM read_csv_auto('data/events.csv')
),
users AS (
    SELECT user_id,
           MAX(device_os)                                                  AS device_os,
           MAX(channel)                                                    AS channel,
           MAX(CASE WHEN step_no = 8 AND is_success = 1 THEN 1 ELSE 0 END)  AS converted,
           MIN(event_time)                                                 AS first_event_time
    FROM ev
    GROUP BY user_id
),
with_band AS (
    SELECT *,
           CASE WHEN EXTRACT(hour FROM first_event_time) < 6  THEN '00-06 새벽'
                WHEN EXTRACT(hour FROM first_event_time) < 12 THEN '06-12 오전'
                WHEN EXTRACT(hour FROM first_event_time) < 18 THEN '12-18 오후'
                ELSE '18-24 저녁' END AS hour_band
    FROM users
),
unioned AS (
    SELECT 'device_os' AS segment_type, device_os AS segment_value, converted FROM with_band
    UNION ALL
    SELECT 'channel', channel, converted FROM with_band
    UNION ALL
    SELECT 'hour_band', hour_band, converted FROM with_band
)
SELECT segment_type,
       segment_value,
       COUNT(*)                                    AS users,
       SUM(converted)                              AS converted_users,
       ROUND(AVG(converted) * 100, 2)              AS conversion_pct
FROM unioned
GROUP BY segment_type, segment_value
ORDER BY segment_type, conversion_pct DESC;

-- @name: os_stage_pass
-- 단계별 통과율을 OS로 갈라 본다. OS 격차가 어느 단계에서 생기는지 확인하는 쿼리.
WITH ev AS (
    SELECT * FROM read_csv_auto('data/events.csv')
),
users AS (
    SELECT user_id,
           MAX(device_os) AS device_os,
           MAX(CASE WHEN is_success = 1 THEN step_no END) AS max_step
    FROM ev
    GROUP BY user_id
),
steps AS (
    SELECT * FROM (VALUES
        (1, '앱 실행·랜딩'), (2, '약관 화면 진입'), (3, '약관 동의 완료'), (4, '본인인증 요청'),
        (5, '본인인증 완료'), (6, '신분증 촬영·OCR'), (7, '신분증 검증 완료')
    ) AS t(step_no, step_label)
)
SELECT s.step_no,
       s.step_label,
       COUNT(*) FILTER (WHERE u.max_step >= s.step_no AND u.device_os = 'iOS')      AS ios_reached,
       ROUND(COUNT(*) FILTER (WHERE u.max_step >= s.step_no + 1 AND u.device_os = 'iOS') * 100.0
             / NULLIF(COUNT(*) FILTER (WHERE u.max_step >= s.step_no AND u.device_os = 'iOS'), 0), 2)
                                                                                    AS ios_pass_pct,
       COUNT(*) FILTER (WHERE u.max_step >= s.step_no AND u.device_os = 'Android')  AS android_reached,
       ROUND(COUNT(*) FILTER (WHERE u.max_step >= s.step_no + 1 AND u.device_os = 'Android') * 100.0
             / NULLIF(COUNT(*) FILTER (WHERE u.max_step >= s.step_no AND u.device_os = 'Android'), 0), 2)
                                                                                    AS android_pass_pct,
       ROUND(COUNT(*) FILTER (WHERE u.max_step >= s.step_no + 1 AND u.device_os = 'Android') * 100.0
             / NULLIF(COUNT(*) FILTER (WHERE u.max_step >= s.step_no AND u.device_os = 'Android'), 0)
           - COUNT(*) FILTER (WHERE u.max_step >= s.step_no + 1 AND u.device_os = 'iOS') * 100.0
             / NULLIF(COUNT(*) FILTER (WHERE u.max_step >= s.step_no AND u.device_os = 'iOS'), 0), 2)
                                                                                    AS gap_android_minus_ios
FROM steps s
CROSS JOIN users u
GROUP BY s.step_no, s.step_label
ORDER BY s.step_no;

-- @name: channel_stage_reach
-- 채널별로 총 유저 대비 각 단계 도달률. 채널마다 어느 구간에서 새는지 보기 위한 쿼리.
WITH ev AS (
    SELECT * FROM read_csv_auto('data/events.csv')
),
users AS (
    SELECT user_id,
           MAX(channel) AS channel,
           MAX(CASE WHEN is_success = 1 THEN step_no END) AS max_step
    FROM ev
    GROUP BY user_id
),
channel_tot AS (
    SELECT channel, COUNT(*) AS users FROM users GROUP BY channel
)
SELECT ct.channel,
       ct.users,
       ROUND(SUM(CASE WHEN u.max_step >= 2 THEN 1 ELSE 0 END) * 100.0 / ct.users, 1) AS reached_terms,
       ROUND(SUM(CASE WHEN u.max_step >= 3 THEN 1 ELSE 0 END) * 100.0 / ct.users, 1) AS reached_terms_agreed,
       ROUND(SUM(CASE WHEN u.max_step >= 5 THEN 1 ELSE 0 END) * 100.0 / ct.users, 1) AS reached_auth_done,
       ROUND(SUM(CASE WHEN u.max_step >= 6 THEN 1 ELSE 0 END) * 100.0 / ct.users, 1) AS reached_id_capture,
       ROUND(SUM(CASE WHEN u.max_step >= 8 THEN 1 ELSE 0 END) * 100.0 / ct.users, 1) AS reached_opened
FROM users u
JOIN channel_tot ct USING (channel)
GROUP BY ct.channel, ct.users
ORDER BY reached_opened DESC;

-- @name: session_type_conversion
-- 첫 세션과 재방문 세션의 전환율 차이. 유저 기준 전환율과 세션 기준 전환율이 왜 다른지 설명하는 근거.
WITH ev AS (
    SELECT * FROM read_csv_auto('data/events.csv')
),
sessions AS (
    SELECT session_id,
           MAX(session_seq)                                                AS session_seq,
           COUNT(*)                                                        AS events,
           MAX(CASE WHEN step_no = 8 AND is_success = 1 THEN 1 ELSE 0 END)  AS converted_in_session
    FROM ev
    GROUP BY session_id
)
SELECT CASE WHEN session_seq = 1 THEN '1 신규 세션' ELSE '2 재방문 세션' END AS session_type,
       COUNT(*)                                                              AS sessions,
       SUM(converted_in_session)                                             AS converted_sessions,
       ROUND(AVG(converted_in_session) * 100, 2)                             AS conversion_pct,
       ROUND(AVG(events), 1)                                                 AS avg_events
FROM sessions
GROUP BY session_type
ORDER BY session_type;

-- @name: hour_error_rate
-- 시간대별 본인인증 단계 실패율. 문자 발송이 몰리는 시간대에 실패가 늘어나는지 확인한다.
WITH ev AS (
    SELECT * FROM read_csv_auto('data/events.csv')
)
SELECT CASE WHEN EXTRACT(hour FROM event_time) < 6  THEN '00-06 새벽'
            WHEN EXTRACT(hour FROM event_time) < 12 THEN '06-12 오전'
            WHEN EXTRACT(hour FROM event_time) < 18 THEN '12-18 오후'
            ELSE '18-24 저녁' END                                            AS hour_band,
       COUNT(*)                                                              AS auth_events,
       SUM(1 - is_success)                                                   AS failures,
       ROUND(AVG(1 - is_success) * 100, 2)                                   AS fail_pct,
       ROUND(quantile_cont(latency_ms, 0.5), 0)                              AS latency_p50_ms
FROM ev
WHERE step_no IN (4, 5)   -- 본인인증 요청·완료
GROUP BY hour_band
ORDER BY hour_band;
