# D2C Churn Intelligence - Part 2

RFM segmentation and targeted retention strategy.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python rfm_segmentation.py
```

Or open `rfm_segmentation.ipynb` and run the single notebook cell.

## Outputs

- `outputs/segments.csv`
- `outputs/segment_summary.csv`
- `outputs/campaign_priority_list.csv`
- `outputs/retention_strategy.md`
- `outputs/manual_review_cases.md`

The segmentation combines RFM with support, return, activity, campaign-click, category, rating, and discount signals.
