attach 'db.duckdb' as db;
create or replace table db.metrics as (select *, split(split(filename, '/')[2], ':')[1] as id from read_parquet("artifacts/*/*.parquet", union_by_name=True, filename=True));
create or replace table db.configs as (select *, split(split(filename, '/')[2], ':')[1] as id from read_json("artifacts/*/*.json", filename=True));
create or replace table db.n_params as select id, "model/num_parameters" as n_params from db.metrics where isfinite(n_params);

