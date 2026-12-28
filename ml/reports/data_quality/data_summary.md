# Choices13K Data Quality Summary

- **Validated UTC**: 2026-12-28T11:47:20.908548+00:00
- **Rows**: 14568
- **Columns**: 16
- **JSON Entries**: 14568
- **Valid CSV-JSON Alignments**: 14568
- **Rejected Rows**: 0
- **Exact Duplicate Rows**: 0
- **Duplicate `problem` IDs**: 3124 (expected when problems appear in multiple conditions like Feedback=0 vs Feedback=1)
- **Constant Columns**: []
- **Infinite Numeric Values**: {}
- **Missing Expected Columns**: []
- **Extra Columns**: []
- **Negative Payoffs Retained (legitimate losses)**: {'Ha': 2180, 'La': 5496, 'Hb': 876, 'Lb': 8126}

## Target (`bRate`) Summary
- Min: 0.000000
- Max: 1.000000
- Mean: 0.518563
- Std: 0.221819
- Median: 0.528961

## Actual Columns
`Problem`, `Feedback`, `n`, `Block`, `Ha`, `pHa`, `La`, `Hb`, `pHb`, `Lb`, `LotShapeB`, `LotNumB`, `Amb`, `Corr`, `bRate`, `bRate_std`
