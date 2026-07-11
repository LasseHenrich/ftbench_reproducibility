import time
import polars as pl
import numpy as np
import warnings

# Make numpy values easier to read.
np.set_printoptions(precision=3, suppress=True)
warnings.filterwarnings('ignore') #cleaner, but not recommended

def readNprep():
    X = pl.scan_csv("data.csv", has_header=False)
    print(X.head().collect())
    return X.collect()

def transformOrdinal(X: pl.DataFrame, resultfile):
    # ref. transformUtils.py
    # mirrors sklearn.OrdinalEncoder: dense-rank gives 0-based codes in sorted order
    expr_list = [(pl.col(c).rank("dense").cast(pl.Int64) - 1).alias(c)
                 for c in X.columns]
    print(expr_list)

    # Run the transformation 3 times and record time
    timeres = np.zeros(3)
    for i in range(3):
        transformed = None
        t1 = time.time()
        transformed = X.lazy().select(expr_list).collect()
        timeres[i] = timeres[i] + ((time.time() - t1) * 1000) #millisec
    print(transformed.shape)

    print(timeres)
    np.savetxt(resultfile, timeres, delimiter="\t", fmt='%f')

    # Return the transformed data
    return transformed


X = readNprep()
X_prep = transformOrdinal(X, "numdistinct_pl.dat")
