-- 02_step_duration_retry.sql
--
-- 목적: 세션 안에서 단계 간 전환에 얼마나 걸렸는지, 실패 후 재시도가 실제로 성과를 내는지 계산한다.
--       -> 윈도우 함수 LEAD/LAG/ROW_NUMBER 사용 구간
-- 문법: DuckDB 기준.

-- @name: step_transition_seconds
-- 정상 전환(성공한 단계 -> 바로 다음 단계)만 골라 단계별 소요시간 분포를 낸다.
-- 재시도로 같은 단계에 머문 구간은 제외해야 "단계 통과에 걸린 시간"이 왜곡되지 않는다.
-- step_label은 출발 단계, next_step_label은 도달한 다음 단계다.
WITH ev AS (
    SELECT * FROM read_csv_auto('data/events.csv')
),
ordered AS (
    SELECT user_id,
           session_id,
           event_time,
           event_id,
           step_no,
           step_label,
           is_success,
           LEAD(event_time)  OVER (PARTITION BY session_id ORDER BY event_time, event_id) AS next_event_time,
           LEAD(step_no)     OVER (PARTITION BY session_id ORDER BY event_time, event_id) AS next_step_no,
           LEAD(step_label)  OVER (PARTITION BY session_id ORDER BY event_time, event_id) AS next_step_label
    FROM ev
),
transitions AS (
    SELECT step_no,
           step_label,
           next_step_label,
           date_diff('second', event_time, next_event_time) AS seconds_to_next_step
    FROM ordered
    WHERE is_success = 1
      AND next_step_no = step_no + 1
)
SELECT step_no,
       step_label,
       next_step_label,
       COUNT(*)                                            AS transitions,
       ROUND(AVG(seconds_to_next_step), 1)                 AS avg_sec,
       ROUND(quantile_cont(seconds_to_next_step, 0.5), 1)  AS p50_sec,
       ROUND(quantile_cont(seconds_to_next_step, 0.9), 1)  AS p90_sec,
       ROUND(MAX(seconds_to_next_step), 1)                 AS max_sec
FROM transitions
GROUP BY step_no, step_label, next_step_label
ORDER BY step_no;

-- @name: session_duration
-- 계좌개설까지 걸린 세션 길이(첫 이벤트~마지막 이벤트) 분포.
WITH ev AS (
    SELECT * FROM read_csv_auto('data/events.csv')
),
sessions AS (
    SELECT session_id,
           MIN(event_time) AS started_at,
           MAX(event_time) AS ended_at,
           MAX(CASE WHEN step_no = 8 THEN 1 ELSE 0 END) AS converted
    FROM ev
    GROUP BY session_id
)
SELECT CASE WHEN converted = 1 THEN '개설 완료 세션' ELSE '미완료 세션' END AS session_type,
       COUNT(*)                                                               AS sessions,
       ROUND(quantile_cont(date_diff('second', started_at, ended_at) / 60.0, 0.5), 1) AS p50_min,
       ROUND(quantile_cont(date_diff('second', started_at, ended_at) / 60.0, 0.9), 1) AS p90_min
FROM sessions
GROUP BY session_type
ORDER BY session_type;

-- @name: retry_outcome_by_step
-- 단계별로 1차 시도에서 몇 %가 실패하고, 재시도 끝에 몇 %가 살아남는지.
-- ROW_NUMBER로 시도 순번을 매기고, 사용자·세션·단계 단위로 집계한다.
WITH ev AS (
    SELECT * FROM read_csv_auto('data/events.csv')
),
attempts AS (
    SELECT user_id,
           session_id,
           step_no,
           step_label,
           event_time,
           is_success,
           ROW_NUMBER() OVER (PARTITION BY session_id, step_no ORDER BY event_time, event_id) AS attempt_no
    FROM ev
),
per_session_step AS (
    SELECT session_id,
           step_no,
           step_label,
           MAX(attempt_no)                                                    AS attempts_used,
           MAX(CASE WHEN attempt_no = 1 THEN 1 - is_success ELSE 0 END)       AS first_try_failed,
           MAX(is_success)                                                    AS ever_succeeded
    FROM attempts
    GROUP BY session_id, step_no, step_label
)
SELECT step_no,
       step_label,
       COUNT(*)                                                             AS session_steps,
       SUM(first_try_failed)                                                AS first_try_failed,
       ROUND(AVG(first_try_failed) * 100, 2)                                AS first_try_fail_pct,
       ROUND(AVG(attempts_used), 2)                                         AS avg_attempts,
       ROUND(AVG(ever_succeeded) * 100, 2)                                  AS pass_after_retry_pct,
       -- 1차 실패 후 재시도로 회복한 비율
       ROUND((SUM(ever_succeeded) - (COUNT(*) - SUM(first_try_failed))) * 100.0
             / NULLIF(SUM(first_try_failed), 0), 2)                         AS recovered_by_retry_pct
FROM per_session_step
GROUP BY step_no, step_label
ORDER BY step_no;

-- @name: attempt_success_curve
-- 시도 순번별 성공률. 재시도를 거듭할수록 성공 가능성이 떨어지는지 확인한다.
WITH ev AS (
    SELECT * FROM read_csv_auto('data/events.csv')
),
attempts AS (
    SELECT step_no,
           event_time,
           event_id,
           is_success,
           ROW_NUMBER() OVER (PARTITION BY session_id, step_no ORDER BY event_time, event_id) AS attempt_no
    FROM ev
)
SELECT attempt_no,
       COUNT(*)                        AS attempts,
       SUM(is_success)                 AS successes,
       ROUND(AVG(is_success) * 100, 2) AS success_pct
FROM attempts
GROUP BY attempt_no
ORDER BY attempt_no;

-- @name: error_code_outcome
-- 에러코드별로 재시도 후 살아난 비율. 다시 찍으면 풀리는 오류와 안 풀리는 오류를 구분하기 위한 것.
-- 실패 이벤트 1건마다 "같은 세션·같은 단계에서 이후에 성공한 이벤트가 있었는가"를 본다.
WITH ev AS (
    SELECT * FROM read_csv_auto('data/events.csv')
),
failed AS (
    SELECT session_id, step_no, event_time, error_code
    FROM ev
    WHERE is_success = 0
),
outcomes AS (
    SELECT f.session_id,
           f.step_no,
           f.event_time,
           f.error_code,
           MAX(CASE WHEN e.is_success = 1 THEN 1 ELSE 0 END) AS recovered
    FROM failed f
    LEFT JOIN ev e
           ON e.session_id = f.session_id
          AND e.step_no = f.step_no
          AND e.event_time > f.event_time
    GROUP BY f.session_id, f.step_no, f.event_time, f.error_code
)
SELECT error_code,
       COUNT(*)                                  AS fail_events,
       SUM(recovered)                            AS recovered_events,
       ROUND(AVG(recovered) * 100, 2)            AS recovered_pct
FROM outcomes
GROUP BY error_code
ORDER BY fail_events DESC;

-- @name: session_abandon_after_failure
-- 실패 직후 세션이 그대로 끝난 비율(재시도도, 재방문도 하지 않은 사용자)을 단계별로 본다.
WITH ev AS (
    SELECT * FROM read_csv_auto('data/events.csv')
),
session_last AS (
    SELECT session_id,
           MAX(event_time) AS session_end
    FROM ev
    GROUP BY session_id
),
fail_tail AS (
    SELECT e.session_id,
           e.step_no,
           e.step_label,
           e.error_code,
           CASE WHEN e.event_time = s.session_end THEN 1 ELSE 0 END AS ends_session
    FROM ev e
    JOIN session_last s USING (session_id)
    WHERE e.is_success = 0
)
SELECT step_no,
       step_label,
       COUNT(*)                                               AS failure_events,
       SUM(ends_session)                                      AS session_ended_here,
       ROUND(AVG(ends_session) * 100, 2)                       AS session_end_pct
FROM fail_tail
GROUP BY step_no, step_label
ORDER BY step_no;
