-- Google Borg ClusterData2019, cell a: one row per task instance submitted on trace days 1-7
-- (5% sample of collections).  Times in the trace are microseconds; the trace starts at 600 s.
-- Event types: 0 SUBMIT, 3 SCHEDULE, 4 EVICT, 5 FAIL, 6 FINISH, 7 KILL, 8 LOST.
-- Run in the BigQuery console (processes about 90 GB, inside the free monthly quota), save the result as
-- CSV, then run:  python tools/prepare_borg.py bq-results.csv data/borg2019
WITH ev AS (
  SELECT collection_id, instance_index, type, time, scheduling_class,
         resource_request.cpus AS cpus, resource_request.memory AS memory
  FROM `google.com:google-cluster-data.clusterdata_2019_a.instance_events`
  WHERE time BETWEEN 86400000000 + 600000000 AND 9 * 86400000000 + 600000000
    AND MOD(ABS(FARM_FINGERPRINT(CAST(collection_id AS STRING))), 100) < 5
),
inst AS (
  SELECT collection_id, instance_index,
         MIN(IF(type = 0, time, NULL)) AS submit_us,
         MIN(IF(type = 3, time, NULL)) AS start_us,
         MIN(IF(type IN (4, 5, 6, 7, 8), time, NULL)) AS end_us,
         MAX(scheduling_class) AS sclass, MAX(cpus) AS cpus, MAX(memory) AS memory
  FROM ev
  GROUP BY collection_id, instance_index
)
SELECT DIV(submit_us - 600000000, 86400000000) AS day,
       ROUND(MOD(submit_us - 600000000, 86400000000) / 1e6, 1) AS submit_s,
       ROUND((end_us - start_us) / 1e6, 1) AS duration_s,
       cpus, memory, sclass
FROM inst
WHERE submit_us IS NOT NULL AND start_us IS NOT NULL AND end_us > start_us AND cpus > 0
  AND DIV(submit_us - 600000000, 86400000000) BETWEEN 1 AND 7
