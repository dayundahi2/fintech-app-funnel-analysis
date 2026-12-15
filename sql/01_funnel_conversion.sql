-- 01_funnel_conversion.sql
--
-- 목적: 비대면 계좌개설 퍼널의 단계별 도달 규모와 전환율·이탈률을 계산한다.
--       한 번이라도 해당 단계 이벤트를 남긴 유저를 "도달"로 본다(재시도·재방문 포함).
-- 문법: DuckDB 기준. 다른 엔진에서 쓸 때는 read_csv_auto(...)를 실제 테이블로 바꾸면 된다.

-- @name: stage_funnel
WITH stages AS (
    SELECT * FROM (VALUES
        (1, 'app_launch',     '앱 실행·랜딩'),
        (2, 'terms_view',     '약관 화면 진입'),
        (3, 'terms_agree',    '약관 동의 완료'),
        (4, 'auth_request',   '본인인증 요청'),
        (5, 'auth_verified',  '본인인증 완료'),
        (6, 'id_capture',     '신분증 촬영·OCR'),
        (7, 'id_verified',    '신분증 검증 완료'),
        (8, 'account_opened', '계좌개설 완료')
    ) AS t(step_no, event_name, step_label)
),
-- 유저별로 각 단계를 처음 통과한 시각 (그 단계에서 성공한 이벤트 기준)
-- 실패만 남긴 단계는 "도달"로 보지 않는다. 단계 도달 = 그 단계를 통과했다는 뜻으로 통일한다.
user_reach AS (
    SELECT user_id, step_no, MIN(event_time) AS reached_at
    FROM read_csv_auto('data/events.csv')
    WHERE is_success = 1
    GROUP BY user_id, step_no
),
stage_counts AS (
    SELECT s.step_no,
           s.step_label,
           COUNT(DISTINCT r.user_id) AS users_reached
    FROM stages s
    LEFT JOIN user_reach r ON r.step_no = s.step_no
    GROUP BY s.step_no, s.step_label
),
with_window AS (
    SELECT step_no,
           step_label,
           users_reached,
           LAG(users_reached) OVER (ORDER BY step_no)                        AS prev_users,
           FIRST_VALUE(users_reached) OVER (ORDER BY step_no)                AS first_users
    FROM stage_counts
)
SELECT step_no,
       step_label,
       users_reached,
       COALESCE(prev_users, users_reached)                                   AS prev_users,
       COALESCE(prev_users, users_reached) - users_reached                    AS dropped_users,
       ROUND(users_reached * 1.0 / NULLIF(prev_users, 0), 4)                 AS step_conversion,
       ROUND(1 - users_reached * 1.0 / NULLIF(prev_users, 0), 4)             AS step_drop_rate,
       ROUND(users_reached * 1.0 / NULLIF(first_users, 0), 4)                AS cumulative_conversion
FROM with_window
ORDER BY step_no;

-- @name: session_vs_user_conversion
-- 세션 단위 퍼널과 유저 단위 퍼널의 차이.
-- 같은 유저가 재방문해서 끝까지 가면 유저 기준으로는 전환인데, 세션 기준으로는 두 세션 모두 미전환이 된다.
WITH ev AS (
    SELECT * FROM read_csv_auto('data/events.csv')
),
sessions AS (
    SELECT session_id,
           MIN(user_id)                                   AS user_id,
           MAX(CASE WHEN step_no = 1 THEN 1 ELSE 0 END)   AS reached_launch,
           MAX(CASE WHEN step_no = 8 AND is_success = 1 THEN 1 ELSE 0 END) AS reached_opened
    FROM ev
    GROUP BY session_id
),
users AS (
    SELECT user_id, MAX(CASE WHEN step_no = 8 AND is_success = 1 THEN 1 ELSE 0 END) AS converted
    FROM ev
    GROUP BY user_id
)
SELECT (SELECT COUNT(*) FROM sessions)                                                  AS sessions,
       (SELECT SUM(reached_opened) FROM sessions)                                       AS sessions_converted,
       ROUND((SELECT AVG(reached_opened) FROM sessions) * 100, 2)                       AS session_conversion_pct,
       (SELECT COUNT(*) FROM users)                                                     AS users,
       (SELECT SUM(converted) FROM users)                                               AS users_converted,
       ROUND((SELECT AVG(converted) FROM users) * 100, 2)                               AS user_conversion_pct;

-- @name: return_rate
-- 첫 세션에서 끝내지 않고 다시 들어온 유저 비율, 그리고 그중 개설까지 간 비율.
-- 세션 단위 퍼널만 보면 과소집계되는 규모를 확인하는 쿼리.
WITH ev AS (
    SELECT * FROM read_csv_auto('data/events.csv')
),
users AS (
    SELECT user_id,
           MAX(session_seq)                                             AS sessions,
           MAX(CASE WHEN step_no = 8 AND is_success = 1 THEN 1 ELSE 0 END) AS converted
    FROM ev
    GROUP BY user_id
)
SELECT CASE WHEN sessions = 1 THEN '1) 첫 세션만' ELSE '2) 재방문 있음' END AS user_type,
       COUNT(*)                                                             AS users,
       SUM(converted)                                                       AS converted_users,
       ROUND(AVG(converted) * 100, 2)                                       AS conversion_pct
FROM users
GROUP BY user_type
ORDER BY user_type;

-- @name: drop_distribution
-- 어느 단계에서 멈췄는가 (유저의 마지막 도달 단계 기준).
WITH ev AS (
    SELECT * FROM read_csv_auto('data/events.csv')
),
last_step AS (
    SELECT user_id,
           MAX(CASE WHEN is_success = 1 THEN step_no END)                    AS last_step_no,
           MAX(CASE WHEN step_no = 8 AND is_success = 1 THEN 1 ELSE 0 END)   AS converted
    FROM ev
    GROUP BY user_id
)
SELECT last_step_no,
       CASE last_step_no
            WHEN 1 THEN '앱 실행·랜딩' WHEN 2 THEN '약관 화면 진입' WHEN 3 THEN '약관 동의 완료'
            WHEN 4 THEN '본인인증 요청' WHEN 5 THEN '본인인증 완료' WHEN 6 THEN '신분증 촬영·OCR'
            WHEN 7 THEN '신분증 검증 완료' WHEN 8 THEN '계좌개설 완료' END AS last_step_label,
       COUNT(*)                                              AS users,
       ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2)    AS share_pct,
       SUM(converted)                                        AS converted_users
FROM last_step
GROUP BY last_step_no
ORDER BY last_step_no;
