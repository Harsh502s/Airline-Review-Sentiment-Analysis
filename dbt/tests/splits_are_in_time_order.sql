with bounds as (
    select split, min(date_key) as first_day, max(date_key) as last_day
    from {{ ref('fact_review') }}
    where source = 'A'
    group by split
)
select *
from bounds as earlier, bounds as later
where ((earlier.split = 'train' and later.split in ('val', 'test'))
    or (earlier.split = 'val' and later.split = 'test'))
  and earlier.last_day >= later.first_day
