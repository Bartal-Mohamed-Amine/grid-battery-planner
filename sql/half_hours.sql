-- One clean row per half hour, in megawatts and in UTC.
-- The source clock is one hour ahead of UTC all year: see planner/clock.py.
WITH readings AS (
    SELECT
        strptime("DateTime", '%-m/%-d/%Y %-H:%M') - INTERVAL 1 HOUR AS utc,
        ("Zone 1 Power Consumption" + "Zone 2  Power Consumption" + "Zone 3  Power Consumption") / 1000 AS load_mw,
        "Temperature" AS temperature
    FROM read_csv(?, header = true)
)
SELECT
    time_bucket(INTERVAL 30 MINUTE, utc) AS utc,
    avg(load_mw) AS load_mw,
    avg(temperature) AS temperature
FROM readings
WHERE utc >= '2017-01-01' -- the first hour falls in 2016 once in UTC
GROUP BY ALL
HAVING count(*) = 3 -- a half hour with a missing reading would look like a drop in demand
ORDER BY 1
