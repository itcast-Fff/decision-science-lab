-- One playback per experimental condition. The released first row is not startup time.
CREATE VIEW sessions AS
WITH ordered AS (
  SELECT *, lag(level) OVER (PARTITION BY streaming_log ORDER BY pos) AS prev
  FROM chunks
), agg AS (
  SELECT streaming_log, SUM(seconds) AS play_s, SUM(nbytes)/1e6 AS mb,
         SUM(stall_s) AS wait_s, MAX(stall_s > 0) AS stalled,
         SUM(stall_s > 0) AS stalled_chunks, SUM(level <> prev) AS switches,
         1.0*SUM(vmaf * seconds)/SUM(seconds) AS quality,
         SUM(CASE WHEN pos = 2 THEN nbytes ELSE 0 END)/1e6 AS second_mb
  FROM ordered GROUP BY streaming_log
)
SELECT m.*, a.play_s, a.mb, a.wait_s, a.stalled, a.stalled_chunks, a.switches,
       a.quality, a.second_mb, 1.0*a.wait_s/(a.play_s+a.wait_s) AS wait_share
FROM meta m JOIN agg a USING(streaming_log);

-- Compare within each shared phone, network, source and codec condition.
CREATE VIEW paired AS
SELECT v.abr, v.trace, v.content, v.encoding_profile,
       v.mos-b.mos AS d_mos, v.mb-b.mb AS d_mb,
       v.wait_s-b.wait_s AS d_wait, 100*(v.stalled-b.stalled) AS d_stall_pp,
       v.quality-b.quality AS d_vmaf
FROM sessions v JOIN sessions b
  USING (device,trace,content,encoding_profile)
WHERE b.abr='RateBased' AND v.device='phone';

-- Additive shares of total phone waiting time. Every trace has equal sample size.
CREATE VIEW hotspots AS
WITH t AS (
 SELECT trace, COUNT(*) AS n, SUM(wait_s) AS wait_s,
        AVG(stalled) AS stall_rate, AVG(mos) AS mos
 FROM sessions WHERE device='phone' GROUP BY trace
)
SELECT *, 1.0*wait_s/SUM(wait_s) OVER () AS share,
       1.0*SUM(wait_s) OVER (ORDER BY wait_s DESC,trace ROWS UNBOUNDED PRECEDING)
       /SUM(wait_s) OVER () AS cumulative
FROM t ORDER BY wait_s DESC,trace;
