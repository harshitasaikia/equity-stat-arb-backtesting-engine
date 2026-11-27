# SYNTHETIC sample data (not real market data)

Every file in this folder is **synthetic**: random numbers produced with fixed seeds by
`scripts/make_sample_data.py` using `src/synthetic.py`. They are not prices of any real
security. They exist so the tests and the dashboard can run offline.

Regenerate with:

```bash
python scripts/make_sample_data.py
```

| File | What it is |
|---|---|
| `synthetic_SYN_COINT_A.csv`, `synthetic_SYN_COINT_B.csv` | Cointegrated by construction: A = 10 + 1.5·B + AR(1) noise |
| `synthetic_SYN_INDEP_A.csv`, `synthetic_SYN_INDEP_B.csv` | Two independent random walks (not cointegrated) |
| `synthetic_SYN_MOM1.csv` … `synthetic_SYN_MOM5.csv` | Independent random walks (momentum universe stand-in) |
| `synthetic_SYN_BENCH.csv` | Independent random walk (benchmark stand-in) |

Columns: `Date, Open, Close`. Dates are business days from 2015-01-02 to 2024-12-31
(exchange holidays are ignored).
