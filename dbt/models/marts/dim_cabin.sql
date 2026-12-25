select md5(cabin) as cabin_key, cabin
from {{ ref('stg_reviews') }}
group by cabin
