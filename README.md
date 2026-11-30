# Global Retail Demand and Price Forecasting

A forecasting backend built stage by stage on the UCI Online Retail II dataset, with a single-page report (`index.html`) that presents the result. The project started as a plan to forecast quantity and price for every product in every country. It ended as a reliable **monthly demand total**, because the product-level forecasts did not meet the accuracy bar we set in advance.

## Result at a glance

Forecast cutoff: November 2011 (last complete month). Planning totals cover active product-country pairs, which made up **95.0%** of November 2011 demand.

| Month | Planning total (units) | Plausible actual range |
|---|---|---|
| December 2011 | 374,244 | about 369,400 to 387,700 |
| January 2012 | 300,074 | about 296,200 to 310,900 |
| February 2012 | 249,496 | about 246,300 to 258,500 |

- **Total bias in backtesting:** -3.5%, -3.1% and +1.3% at 1, 2 and 3 months ahead (three chronological folds, active pairs).
- **The range** applies the full spread of that historical bias to each month. It describes past behaviour. It is not a confidence interval.
- **Not published:** product-level quantities and prices. See "How it ended".

## Where we started

The brief asked for an evidence-based machine learning backend with these rules:

- **Goal:** forecast monthly quantity sold and monthly weighted average price, per product (StockCode), country and month.
- **Data:** about 1.07 million transaction lines, two sheets, December 2009 to December 2011.
- **Constraints:** Python 3.13, modular code, chronological splits only, no leakage, no invented results, and no charts or dashboards in the Python project. The frontend would be built separately in HTML, CSS and JavaScript.
- **Method:** one stage at a time. Every stage was run on a real machine and its output reviewed before the next began.

## The journey, step by step

| Stage | What we did | Key result |
|---|---|---|
| 1. Inspection | Checked schema, dates, missing values, duplicates, cancellations, prices and product codes. | 1,067,371 rows. 34,335 exact duplicates. 22.8% of rows have no Customer ID. 6,093 rows use non-product codes. 1,214 codes carry several descriptions. |
| 2. Cleaning | Removed duplicates. Flagged everything else rather than deleting. Matched reversed orders. | 1,033,036 rows after deduplication. 1,637 orders reversed within an hour. 4,112 later cancellations (60 days, same customer, product and quantity). 997,465 demand sale rows. |
| 3. EDA | Numerical summaries of 24 complete months. | 10.57M units, £18.6M revenue. UK is 85% of revenue. 293 products make up half. 46% of product-country pairs sold in one month only. |
| 4. Monthly panel | One row per product, country and month, from a pair's first to last sale. | 204,855 rows, 27,815 pairs. 40.8% are genuine zeros inside a selling period. Quantity and revenue reconcile exactly to Stage 3. |
| 5. Features | Lags, rolling statistics, sales history, price, returns, product-wide demand, calendar. | 27 model inputs. A leakage check on 2,000 random rows found zero mismatches. |
| 6-7. Models | Random Forest, XGBoost and LightGBM against simple baselines, on three chronological folds. | No model beat repeating last month (about 75% error). Price models were worse than the last observed price. |
| 7b. Refinement | L1 and Tweedie objectives for quantity. Price modelled as a change from the last price. | L1 quantity model: 65.8% error against 74.8% for the baseline. Price change model: 3.8% better MAE on average. |
| 8. Direct forecasts | One model per horizon (1, 2, 3 months). Only active pairs forecast. | 11,326 active pairs, 16,489 excluded. First total for December 2011 was 284,859 units, which looked too low. |
| 8b. Bias check | Compared totals with actuals on active pairs. | The training cap on very large orders caused a bias of about -35%. An uncapped Tweedie model brought it to -3.5%. |
| 8c, 8d. Reconciliation | Combined the precise model (product shares) with the unbiased model (totals), by scaling and by adding. | Both kept the totals and failed the product-level test by 5.8 to 13.2 points, against a limit of 3. |
| 9. Outputs | Wrote the frontend JSON and the progress log. | Totals only. Scope check: 95.0% coverage. |
| Frontend | Single-file `index.html`. | Presents the total, its range, the accuracy trade-off and the method. |

## How it ended

- **Published:** monthly planning totals from the uncapped Tweedie model, with the bias range and the 95% scope.
- **Not published, product-level quantities:** the most precise model (capped L1) is 12% better than repeating last month, but it is 32 to 36% too low in total. Both reconciliation attempts missed the product-level criterion. They stay internal and are useful for ranking products, not for quoting quantities.
- **Not published, prices:** the routed price model beat the last observed price by about 5% on MAE in backtests. The gain is small, and the three-sold-months routing rule was chosen on the same folds it was tested on.
- **Fallback used:** the criteria were agreed before the reconciliation runs, and the last attempt did not pass, so the fallback in the report was applied as planned.

## Corrections made along the way

These are kept in the open because they shaped the result.

- **Return rate:** first reported as 8.8% of units. After removing zero-price reversals, same-hour entry errors and delayed cancellations it was 0.8%.
- **Leakage check:** the first run failed on `cumulative_sold_months` (the first data month was blank instead of 0). The independent check caught it, and it was fixed.
- **Model selection:** the Stage 7 selection compared models only and left out the baselines. Stage 7b put baselines into the selection.
- **The cap:** the Stage 8 totals were about 35% low. The cause was found in Stage 8b. The selection rule was then changed to require near-zero total bias, and that change was made after seeing the results.
- **Retracted estimates:** an early December estimate of about 440k units (the model total is 374k), and early year-on-year growth figures computed before the order exclusions. Neither is used in the outputs.

## Repository layout

```
.
├── index.html                  single-page report (open in a browser)
├── README.md
├── requirements.txt
├── .gitignore
├── reports/PROJECT_PROGRESS.md full decision log and open items
├── scripts/                    one runner per stage, plus two read-only checks
├── src/
│   ├── data/loader.py
│   ├── analysis/               data_quality.py (Stage 1), eda.py (Stage 3)
│   ├── preprocessing/          cleaning.py (Stage 2), aggregation.py (Stage 4)
│   ├── features/engineering.py (Stage 5)
│   ├── models/                 forecasting.py (6-7), refinement.py (7b)
│   └── forecasting/            direct.py, pipeline.py (Stage 8)
└── data/outputs/               stage reports, metrics and the Stage 9 JSON
```

Not in the repository (see `.gitignore`): the raw workbook, `data/processed/` (the cleaned file is about 181 MB), trained models, and pair-level forecast files.

## Setup and running

Requires Python 3.13.

```
py -3.13 -m pip install -r requirements.txt
```

1. Download **Online Retail II** from the UCI Machine Learning Repository (`online_retail_II.xlsx`). Check the repository page for the licence and citation.
2. Stages 1 and 2 read the workbook. Their default path is hard-coded for the original machine, so pass your own:

```
py -3.13 scripts\run_stage1_inspection.py --input "C:\path\to\online_retail_II.xlsx"
py -3.13 scripts\run_stage2_cleaning.py   --input "C:\path\to\online_retail_II.xlsx"
```

3. Run the remaining stages from the repository root, in order. Each reads the previous stage output:

```
py -3.13 scripts\run_stage3_eda.py
py -3.13 scripts\run_stage4_aggregation.py
py -3.13 scripts\run_stage5_features.py
py -3.13 scripts\run_stage6_7_modelling.py
py -3.13 scripts\run_stage7b_refinement.py
py -3.13 scripts\run_stage8_forecast.py
py -3.13 scripts\run_stage8b_bias_check.py
py -3.13 scripts\run_stage8c_reconciled.py
py -3.13 scripts\run_stage8d_additive.py
py -3.13 scripts\run_stage9_outputs.py
```

Stages 6 to 8d take from a few minutes to about 40 minutes each. Random seeds are fixed, but results can differ slightly across machines and library versions.

## The frontend

Open `index.html` in a browser. It has no dependencies. The numbers in the page are embedded copies of the Stage 9 results. If you re-run the pipeline and the totals change, update the figures at the top of the script in `index.html` (and the bias values if they change). Python produces no charts, as the brief required.

## Limitations

- The backtest has three folds. The bias range is not a confidence interval for future months.
- The data ends in December 2011, and forecasts assume recent patterns continue.
- Seasonal patterns rest on two years of data.
- The forecast adds zero months for active pairs after their last sale. Training data never contained that exact situation, so the backtest cannot fully test it.
- The 60-day window for delayed cancellations and the three-month price rule are judgement calls. Excluding delayed matches changed forecast difficulty very little (63.1% against 63.0% error), so that decision was not critical.
- The planning total covers active pairs only. The remaining 5% of demand comes from products that stopped selling.

See `reports/PROJECT_PROGRESS.md` for the full decision log.
