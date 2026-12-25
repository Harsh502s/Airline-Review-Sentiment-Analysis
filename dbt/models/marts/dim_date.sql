select distinct
    cast(strftime(review_date, '%Y%m%d') as integer) as date_key,
    cast(review_date as date) as date_day,
    year(review_date) as year,
    quarter(review_date) as quarter,
    month(review_date) as month,
    dayofweek(review_date) as day_of_week
from {{ ref('stg_reviews') }}
