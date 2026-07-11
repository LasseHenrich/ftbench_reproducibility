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

# ASCII ranges that string.punctuation uses in T10_sk.py
PUNCT_RE = r"[!-/:-@\[-`{-~]"

# sklearn.CountVectorizer's default token_pattern
TOKEN_RE = r"\b\w\w+\b"

def readNprep():
    lines = pl.scan_csv(os.path.join(SCRIPT_DIR, "../../datasets/AminerCitation_small.txt"),
                        has_header=False, separator="\x1f", quote_char=None,
                        new_columns=["line"])

    abstracts = (
        lines
        .with_columns(pl.col("line").str.strip_chars())
        .filter(pl.col("line").str.starts_with("#!")) # Filter out the non-abstract fields
        .select(abstract=pl.col("line").str.replace_all(PUNCT_RE, "")) # Remove punctuation (also separates abstract)
        .collect()
    )
    return abstracts

def getBagOfWords(abstracts: pl.DataFrame):
    ndocs = abstracts.height

    # mirrors CountVectorizer's lowercase=True + tokenization
    tokens = (
        abstracts.lazy()
        .with_row_index("doc")
        .select("doc", tok=pl.col("abstract").str.to_lowercase().str.extract_all(TOKEN_RE))
        .explode("tok")
        .drop_nulls("tok")
        .collect()
    )

    # mirrors CountVectorizer's ngram_range=(1, 3), aka uni-, bi- and trigrams joined by spaces
    ngram_terms = {
        1: pl.col("tok"),
        2: pl.col("tok") + " " + pl.col("tok").shift(-1),
        3: pl.col("tok") + " " + pl.col("tok").shift(-1) + " " + pl.col("tok").shift(-2),
    }
    coo_parts = []
    nterms = 0
    
    for n, term in ngram_terms.items():
        # gram shouldn't span into the next document
        in_doc = pl.col("doc").shift(-(n - 1)) == pl.col("doc")
        
        # build vocabulary and count each term per document
        coo = ( # coordinate format
            tokens.lazy()
            .select("doc", term=term, in_doc=in_doc)
            .filter("in_doc")
            .select("doc", tid=pl.col("term").cast(pl.Categorical).to_physical())
            .group_by("doc", "tid")
            .len()
            .collect()
        )
        coo_parts.append(coo.with_columns(pl.col("tid") + nterms))
        nterms += int(coo["tid"].max()) + 1
        
    coo = pl.concat(coo_parts)

    # same sparse representation that sklearn.CountVectorizer produces
    # ... could be argued whether this is needed for a fair comparison.
    bagfwords = sp.csr_matrix(
        (coo["len"].to_numpy().astype(np.int64), (coo["doc"].to_numpy(), coo["tid"].to_numpy())),
        shape=(ndocs, nterms),
    )
    
    return bagfwords

t1 = time.time()
abstracts = readNprep()
prep_time = time.time() - t1
print("Elapsed time for preparation = %s sec" % prep_time)
timeres = np.zeros(3)
for i in range(3):
    t2 = time.time()
    bfw = getBagOfWords(abstracts)
    timeres[i] = timeres[i] + ((time.time() - t2) * 1000) #millisec
print("Elapsed time for transformations using bag of words in millsec")
print(timeres)
print(bfw.shape)
resfile = "bagfwords_pl.dat"
np.savetxt(resfile, timeres, delimiter="\t", fmt='%f')
