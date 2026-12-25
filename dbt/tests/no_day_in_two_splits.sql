select date_key
from {{ ref('fact_review') }}
where source = 'A'
group by date_key
having count(distinct split) > 1
