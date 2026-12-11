-- BigQuery sample export for Google ClusterData2019 (VERIFY project/dataset/table names in the official docs first:
-- https://github.com/google/cluster-data/blob/master/ClusterData2019.md ).  Export the result as parquet/CSV.
SELECT time, type, collection_id, instance_index, priority, scheduling_class,
       resource_request.cpus AS `resource_request.cpus`, resource_request.memory AS `resource_request.memory`
FROM `google.com:google-cluster-data.clusterdata_2019_a.instance_events`
WHERE type IN ('SUBMIT','FINISH','FAIL','KILL','EVICT','LOST')
  AND time BETWEEN 600000000 AND 600000000 + 86400000000      -- first 24 h after the trace offset
  AND MOD(ABS(FARM_FINGERPRINT(CAST(collection_id AS STRING))), 100) < 2   -- ~2% sample of collections
