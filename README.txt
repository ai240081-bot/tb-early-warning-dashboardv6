TB EARLY WARNING & PREDICTIVE ANALYTICS DASHBOARD
BIT34503 Data Science Project | SDG 3 - Good Health and Well-being

SINGLE-PAGE DASHBOARD
This application is one continuous, scrollable dashboard page. It contains the four required analytics tiers from the BIT34503 project instructions. It does not use separate dashboard pages or tabs. Typography has been increased for desktop readability: clear section headings, readable KPI labels, chart labels and explanatory notes.

FOUR REQUIRED ANALYTICS TIERS
1. Descriptive Analytics: executive KPI cards; five-number summary (minimum, Q1, median, Q3, maximum); mean; standard deviation; IQR; longitudinal TB incidence fever chart; project-defined warning reference line; state comparison.
2. Diagnostic Analytics: Pearson correlation heatmap; multivariate scatter matrix; OLS scatter plots for TB incidence against population density and average household size; one-year and two-year lag feature correlations.
3. Predictive Analytics: held-out Logistic Regression evaluation for 2022-2024; confusion matrix; ROC curve and ROC-AUC; accuracy, precision, recall and F1-score. Metrics update according to the selected state and year filters where the selected test records permit calculation.
4. Prescriptive Analytics: probability-based Green / Amber / Red gauge; alert banner; recommended public-health monitoring response protocol; retrospective risk distribution and assessment table.

INTERACTIVITY
- Geographical area multi-select filter.
- Analysis-year range slider.
Both filters update the relevant dashboard visuals.

CONTENTS
- app.py: Streamlit single-page dashboard application
- requirements.txt: Python dependencies
- TB_Population_Merged_Audited_2016_2025.csv: Historical TB incidence and population-density dataset
- TB_Prescriptive_Risk_Alerts_2022_2024.csv: Retrospective held-out risk predictions and recommended actions
- hh_lq_state.csv: Household counts and living quarters used to derive average household size where matched

RUN LOCALLY
1. Install Python 3.10 or later.
2. Open a terminal in this folder.
3. Run: pip install -r requirements.txt
4. Run: streamlit run app.py

DEPLOYMENT
For Streamlit Community Cloud, set the repository to your GitHub repository, branch to main (if that is the default branch), and main file path to app.py. Keep app.py and all three CSV files in the repository root folder.

DATA INTERPRETATION AND LIMITATIONS
- Historical data contains 143 state-year records across 15 geographical units (2016-2025); coverage is unbalanced. W.P. Kuala Lumpur is available from 2023.
- TB new-case counts are supplied for 2025 only in the included historical file. Earlier years show incidence rates, not case totals.
- Population density for 2016-2020 is a calculated estimate using 2025 land area; 2021-2025 density values are marked as published DOSM density in the dataset.
- Average household size is estimated as population divided by households for matched state-years; it is not a direct measure of overcrowding.
- Risk predictions are retrospective held-out test results for 2022-2024, not live forecasts. The relative high-incidence threshold and Green / Amber / Red probability bands are project-defined, not official KKM thresholds.
- The annual state-level dataset does not support weekly outbreak forecasting. Correlation and regression results are exploratory and do not establish causation.
- This application is an academic decision-support prototype, not a clinical tool or official KKM surveillance system.

RUBRIC ALIGNMENT
- Executive KPI cards: selected geography, reported case count where supplied, historical incidence baseline, retrospective high-risk share.
- Interactivity: geographical-area multi-select and analysis-year range slider.
- Longitudinal fever chart: annual observed incidence with historical mean and project-defined warning reference.
- Early-warning gauge: probability-based Green / Amber / Red project bands.
- Diagnostic/prescriptive panel: correlation heatmap, scatter matrix, OLS trendlines, lag correlations, alert banner and action protocol.
- Predictive evaluation: held-out confusion matrix, ROC-AUC, accuracy, precision, recall and F1-score.
