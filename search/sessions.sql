-- Each search session contributes once, even after many clicks and check-ins.
WITH first_result AS (
    SELECT session_id, grp, ts, n_results,
           ROW_NUMBER() OVER (PARTITION BY session_id ORDER BY ts, uuid) AS seq,
           LEAD(ts) OVER (PARTITION BY session_id ORDER BY ts, uuid) AS next_ts,
           COUNT(*) OVER (PARTITION BY session_id) AS searches,
           SUM(n_results = 0) OVER (PARTITION BY session_id) AS zeros
    FROM logs WHERE action = 'searchResultPage'
), pages AS (
    SELECT session_id, page_id, MAX(checkin) AS seconds_open
    FROM logs WHERE action = 'checkin'
    GROUP BY session_id, page_id
), visits AS (
    SELECT e.session_id, e.ts, e.result_position, p.seconds_open
    FROM logs e
    LEFT JOIN pages p ON e.session_id = p.session_id AND e.page_id = p.page_id
    WHERE e.action = 'visitPage'
)
SELECT s.session_id, s.grp, s.ts, s.n_results, s.searches, s.zeros,
       COUNT(v.ts) > 0 AS clicked,
       MAX(CASE WHEN v.ts IS NOT NULL AND (s.next_ts IS NULL OR v.ts < s.next_ts) THEN 1 ELSE 0 END) AS first_window,
       COUNT(v.result_position) > 0 AS ranked,
       MAX(CASE WHEN v.ts - s.ts <= 600 THEN 1 ELSE 0 END) AS within10,
       MAX(CASE WHEN v.seconds_open >= 30 THEN 1 ELSE 0 END) AS engaged,
       MAX(CASE WHEN v.ts > s.ts THEN 1 ELSE 0 END) AS strict_later
FROM first_result s
LEFT JOIN visits v ON s.session_id = v.session_id AND v.ts >= s.ts
WHERE s.seq = 1
GROUP BY s.session_id, s.grp, s.ts, s.n_results, s.searches, s.zeros
