import os
import sys
import polars as pl
import numpy as np
import warnings

from transformUtils import transform

# Make numpy values easier to read.
np.set_printoptions(precision=3, suppress=True)
warnings.filterwarnings('ignore') #cleaner, but not recommended

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def readNprep(scaleFactor=2):
    crypto = pl.scan_csv(os.path.join(SCRIPT_DIR, "../../datasets/crypto.csv"), has_header=False)

    # mirrors iloc
    crypto = crypto.slice(1)

    # mirrors replace and fillna:
    # Replace infinites and NaNs with before/after entries
    crypto = crypto.with_columns(
        pl.all().fill_null(strategy="forward").fill_null(strategy="backward")
    )

    # Augment by repeating
    crypto = pl.concat([crypto for _ in range(scaleFactor)])

    print(crypto.head().collect())
    return crypto

X = readNprep(scaleFactor=2)
specId = int(sys.argv[1])

if specId == 1:
  # spec1: Binning, equi-width, large #numbins
  specfile = "crypto_spec1.json"
  resfile = "crypto_s1_sk.dat"
if specId == 2:
  # spec2: Binning, equi-height, large #numbins
  specfile = "crypto_spec2.json"
  resfile = "crypto_s2_sk.dat"

X_prep = transform(X, specfile, resfile)
