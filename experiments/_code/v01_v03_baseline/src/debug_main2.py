import pandas as pd
import numpy as np

# Load test_df directly from the parquet that we saved if we had it, but we only have df_sub.
# Where do duplicates come from?
full_df = pd.DataFrame({'MVT_ID_mvt': [1, 2, 3], 'TAXITIME_SEC_mvt': [10, 20, 30]})
print("Dummy test")
