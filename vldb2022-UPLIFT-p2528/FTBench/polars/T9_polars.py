import os
import time
import polars as pl
import numpy as np
import scipy.sparse as sp
import warnings

# Make numpy values easier to read.
np.set_printoptions(precision=3, suppress=True)
warnings.filterwarnings('ignore') #cleaner, but not recommended

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def readNprep(scaleFactor=10):
    catindat = pl.scan_csv(os.path.join(SCRIPT_DIR, "../../datasets/catindattrain.csv"), has_header=False)

    # mirrors iloc: remove header
    catindat = catindat.slice(1)

    # mirrors train.drop: remove target
    train_cols = catindat.collect_schema().names()
    train = catindat.drop(train_cols[24])

    # mirrors pd.concat([train]*scaleFactor): Augment by repeating
    catindat = pl.concat([train for _ in range(scaleFactor)])

    print(catindat.head().collect())
    
    return catindat


def featureHashing(X: pl.DataFrame, ncol, resultfile):
    timeres = np.zeros(3)
    print("FeatureHasher(n_features=%d, input_type='string') [polars-native hash]" % ncol)

    # mirrors X_str = X.astype(str)
    X_str = X.with_columns(pl.all().cast(pl.String))
    nrow, ntok = X_str.height, X_str.width

    def run_once():
        # hash every token with polars' native hash, analogue of FeatureHasher's murmurhash
        hashed = X_str.select(pl.all().hash(seed=42)).to_numpy()
        
        # mirrors alternate_sign=True: low bits -> column index, bit 32 -> sign
        indices = (hashed % np.uint64(ncol)).astype(np.int32).ravel()
        data = np.where((hashed >> np.uint64(32)) & np.uint64(1) > 0, 1.0, -1.0).ravel()
        
        # mirrors sparse CSR layout as sklearn.FeatureHasher's output (ntok tokens per row)
        indptr = np.arange(0, (nrow + 1) * ntok, ntok, dtype=np.int64)
        transformed = sp.csr_matrix((data, indices, indptr), shape=(nrow, ncol))
        
        # sklearn.FeatureHasher automatically sums duplicates
        transformed.sum_duplicates()
        
        return transformed

    for i in range(3):
        transformed = None
        t1 = time.time()
        transformed = run_once()
        timeres[i] = timeres[i] + ((time.time() - t1) * 1000) #millisec

    print(np.shape(transformed))
    print("Elapsed time for transformations using feature hashing in millsec")
    print(timeres)
    np.savetxt(resultfile, timeres, delimiter="\t", fmt='%f')
    return transformed


X = readNprep(scaleFactor=10)
X = X.collect()
X_prep = featureHashing(X, 24000, "catindat_pl.dat")
