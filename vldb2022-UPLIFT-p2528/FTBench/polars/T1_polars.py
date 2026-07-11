import os
import polars as pl
import numpy as np
import warnings

from transformUtils import transform

# Make numpy values easier to read.
np.set_printoptions(precision=3, suppress=True)
warnings.filterwarnings('ignore') #cleaner, but not recommended

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def readNprep():
    adult = pl.scan_csv(os.path.join(SCRIPT_DIR, "../../datasets/adult.data"), decimal_comma=True, has_header=False)
    print(adult.head())
    
    # mirrors sklearn conversion to str for fair comparison with SystemDS
    adult = adult.with_columns(
        pl.nth(range(0,15)).cast(pl.String)
    )
    
    return adult
    
X = readNprep()
X_prep = transform(X, "adult_spec2.json", "adult_pl.dat")
