-- Clean parquet from the pipeline, with unknown members for missing dimension values.
select
    * exclude (cabin, route),
    coalesce(cabin, 'unknown') as cabin,
    coalesce(route, 'unknown') as route
from read_parquet('{{ env_var("AIRLINE_DATA_DIR", "data") }}/clean/reviews.parquet')
