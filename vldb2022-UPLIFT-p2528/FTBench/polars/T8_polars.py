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
    train = pl.scan_csv(os.path.join(SCRIPT_DIR, "../../datasets/homeCreditTrain.csv"), has_header=False)
    test = pl.scan_csv(os.path.join(SCRIPT_DIR, "../../datasets/homeCreditTest.csv"), has_header=False)

    # mirrors iloc: remove header
    train = train.slice(1)
    
    # mirrors train.drop: remove target
    train_cols = train.collect_schema().names()
    train = train.drop(train_cols[1])
    
    # mirrors .columns: rename header from 0 to 120
    train = train.rename({old: str(i) for i, old in enumerate(train.collect_schema().names())})
    
    # also rename test columns to match train columns
    test = test.rename({old: str(i) for i, old in enumerate(test.collect_schema().names())})

    # mirrors iloc
    test = test.slice(1)

    # mirrors pd.concat([train, test])
    home = pl.concat([train, test])

    # mirrors fillna
    home = home.with_columns(
        pl.all().fill_null(strategy="forward").fill_null(strategy="backward")
    )

    print(home.head().collect())

    return home

X = readNprep()
X_prep = transform(X, "homecredit_spec1.json", "homecredit_pl.dat")
