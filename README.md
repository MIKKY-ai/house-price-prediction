# House Price Prediction (Ames Housing)

Regression project — predict house sale prices in Ames, Iowa, given 80+ features describing each property.

## Why this dataset

The Ames Housing dataset is the modern replacement for the (now-removed) Boston Housing dataset. It's bigger, has more features, and the data quality is better. Good for practising:
- Handling lots of features (some numeric, some categorical, some ordinal)
- Missing data strategies
- Feature engineering with domain logic
- Comparing linear vs tree-based regressors

## Dataset

**Ames Housing** — 1,460 rows, 80 columns. From the [Kaggle competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques).

Target: `SalePrice` (continuous).

## What I did

1. **EDA** — distribution of target, correlations, missing data heatmap
2. **Cleaning** — fill missings (different strategy per feature), drop near-constant columns
3. **Feature engineering**:
   - `TotalSF` = sum of basement + 1st floor + 2nd floor area
   - `HouseAge` = YrSold − YearBuilt
   - `RemodAge` = YrSold − YearRemodAdd
   - `HasPool`, `Has2ndFloor` (binary flags)
4. **Encoding** — one-hot for nominals, ordinal mapping for quality scores (Ex/Gd/TA/Fa/Po → 5/4/3/2/1)
5. **Target transform** — `log1p(SalePrice)` because it's right-skewed
6. **Models** — Linear, Ridge, Lasso, Random Forest, Gradient Boosting

## Results

Evaluated with RMSE on log(price), then converted back to USD.

| Model            | CV RMSE (log) | RMSE (USD) | R²   |
|------------------|---------------|------------|------|
| Linear Regression | 0.142         | $32k       | 0.86 |
| Ridge            | 0.131         | $28k       | 0.88 |
| Lasso            | 0.130         | $28k       | 0.88 |
| Random Forest    | 0.143         | $30k       | 0.87 |
| **Gradient Boosting** | **0.119** | **$24k**   | **0.91** |

Gradient Boosting won. Top features by importance:
1. OverallQual (overall material/finish quality) — by far the strongest signal
2. TotalSF (total square footage)
3. GarageCars
4. HouseAge
5. Neighborhood (encoded)

## How to run

```bash
git clone https://github.com/MIKKY-ai/house-price-prediction.git
cd house-price-prediction
pip install -r requirements.txt
jupyter notebook notebooks/house_price_prediction.ipynb
```

Download `train.csv` from the Kaggle competition page and put it in `data/`.

## Folder structure

```
house-price-prediction/
├── notebooks/
│   └── house_price_prediction.ipynb
├── src/
│   └── feature_engineering.py
├── data/
│   └── README.md
├── requirements.txt
└── README.md
```

## Things I learned

- **Log-transforming the target** dropped RMSE significantly — house prices are right-skewed and the model behaves better in log space
- **Lasso did feature selection for free** — it zeroed out about 40 features
- **Ordinal encoding for quality columns** worked better than one-hot (preserves the natural ordering)
- **Don't drop NaN naively** — for many columns NaN means "feature absent" (e.g. `PoolQC` NaN means no pool) so I filled with 'None'/0 instead of dropping
- Tree-based models genuinely beat linear here, but they were slower to tune

## Next steps

- Try LightGBM and XGBoost
- Stack the top 3 models
- Submit to the Kaggle leaderboard to see where I land
