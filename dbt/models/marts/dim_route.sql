select md5(route) as route_key, route
from {{ ref('stg_reviews') }}
group by route
