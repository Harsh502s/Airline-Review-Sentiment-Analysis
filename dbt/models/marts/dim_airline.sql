select md5(airline) as airline_key, airline
from {{ ref('stg_reviews') }}
group by airline
