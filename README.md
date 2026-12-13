# A Day in the Life of an Agentic Data Scientist
### End-to-End Customer Churn & Revenue Modeling with the Gemini Data Science Agent on Google Cloud

<img width="1376" height="768" alt="architecture_diagram" src="https://github.com/user-attachments/assets/96fdf4d8-12a9-4389-a372-176b3523640a" />

This repository documents my hands-on completion of the **AuraRetail** lab from Part 1 of the Google Cloud Data & AI series, *"A Day in the Life of an Agentic Data Scientist: Building End-to-End Churn & Revenue Models with the Gemini Data Science Agent"*.

The lab simulates a full workday for a data scientist at a fictional retailer, **AuraRetail**. Each stage uses a different engine (BigQuery Data Canvas, Python, BigQuery DataFrames, BigQuery ML and PySpark), all driven by the **Gemini Data Science Agent** inside BigQuery Studio.

> **Credits:** The lab design, dataset scripts, notebook and prompt playbook are by **Abirami Sukumaran**. This README is my own step-by-step record of how I ran the lab.
> - Blog: <https://medium.com/google-cloud/a-day-in-the-life-of-an-agentic-data-scientist-building-end-to-end-churn-revenue-models-with-the-949b79c624d8>
> - Source repo: <https://github.com/AbiramiSukumaran/project-01-data-science-agent>

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Architecture and Tools](#2-architecture-and-tools)
3. [Prerequisites](#3-prerequisites)
4. [Step 0: Environment Setup](#step-0-environment-setup)
5. [Stage 1 (9:00 AM): Visual Discovery in BigQuery Data Canvas](#stage-1-900-am-visual-discovery-in-bigquery-data-canvas)
6. [Stage 2 (10:30 AM): Custom Instructions, Python EDA and CSV Merge](#stage-2-1030-am-custom-instructions-python-eda-and-csv-merge)
7. [Stage 3 (12:30 PM): BigQuery DataFrames (Zero-Copy Scale)](#stage-3-1230-pm-bigquery-dataframes-zero-copy-scale)
8. [Stage 4 (2:30 PM): BigQuery ML, Explainability and Forecasting](#stage-4-230-pm-bigquery-ml-explainability-and-forecasting)
9. [Stage 5 (4:00 PM): PySpark Customer Segmentation](#stage-5-400-pm-pyspark-customer-segmentation)
10. [Stage 6 (5:00 PM): The Semantic Gap](#stage-6-500-pm-the-semantic-gap)
11. [Cleanup](#cleanup)
12. [Troubleshooting](#troubleshooting)
13. [Results and Screenshots](#results-and-screenshots)
14. [Key Takeaways](#key-takeaways)

---

## 1. Project Overview

| Item | Detail |
|---|---|
| **Business problem** | Predict which customers will churn, explain why, forecast revenue, and segment customers by behavior |
| **Dataset** | Synthetic AuraRetail data in BigQuery (`auraretail_ds`) plus a local marketing campaigns CSV |
| **AI agent** | Gemini Data Science Agent in BigQuery Studio notebooks (Colab Enterprise) |
| **Outcome** | A churn classifier, a 30-day regional revenue forecast, four behavioral customer segments, and a demonstration of the agent's "semantic gap" |

### The workday at a glance

| Time | Stage | Engine | Keyword that routes the agent |
|---|---|---|---|
| 9:00 AM | Setup and data discovery | BigQuery Data Canvas | none |
| 10:30 AM | Data hygiene and EDA | Python (pandas, seaborn) | none (default engine) |
| 12:30 PM | Feature engineering and XGBoost at scale | BigQuery DataFrames 2.0 | `BigQuery DataFrames` / `BigFrames` |
| 2:30 PM | Churn model, explainability, forecasting | BigQuery ML (SQL) | `BigQuery ML` / `SQL` |
| 4:00 PM | Behavioral segmentation | Managed Service for Apache Spark 4.0 | `PySpark` |
| 5:00 PM | Business-context test | Agent limitation | none |

---

## 2. Architecture and Tools

- **Google Cloud project** with BigQuery, Vertex AI, Dataproc, Dataform and Dataplex APIs enabled
- **BigQuery** dataset `auraretail_ds` with 4 tables and 2 views
- **BigQuery Studio** with Data Canvas and Notebooks (Colab Enterprise)
- **Gemini Data Science Agent** (Gemini panel inside the notebook)
- **Cloud Shell** for setup scripts
- **Libraries and services:** pandas, seaborn, scikit-learn, XGBoost, BigQuery DataFrames (`bigframes`), BigQuery ML (`BOOSTED_TREE_CLASSIFIER`, `ARIMA_PLUS`), PySpark with Spark Connect (`DataprocSparkSession`)

### Dataset contents

| Object | Type | Purpose |
|---|---|---|
| `customers` | Table | Customer attributes, tier, channel, churn label |
| `orders` | Table | Order history, gross and net amounts, revenue adjustment flag |
| `support_tickets` | Table | Support history and CSAT scores |
| `web_events` | Table | Web behavior events |
| `v_customer_churn_features` | View | Pre-built churn features |
| `v_daily_region_revenue` | View | Daily revenue per region for forecasting |
| `sample_marketing_campaigns.csv` | Local file | Campaign data merged in during Stage 2 |

---

## 3. Prerequisites

- A Google account with access to a Google Cloud project
- Owner or Editor permission on that project
- Billing enabled on the project (see the note below)
- A modern browser (Chrome recommended)

> **Note on Sandbox mode:** If BigQuery shows a *"Sandbox: set up billing"* banner, some features (in particular serverless Spark) may be limited. If a stage fails with a billing or permission message, link a billing account to the project, or use a lab-provided account, and try again. Check the cost implications before enabling billing.

---

## Step 0: Environment Setup

All commands in this step run in **Cloud Shell**.

### 0.1 Select your project and open Cloud Shell

1. Go to <https://console.cloud.google.com> and sign in.
2. Use the project dropdown at the top left to select (or create) your project.
3. Note your **Project ID** (it differs from the project name).
4. Click the **`>_` (Activate Cloud Shell)** icon at the top right and click **Authorize** if prompted.
5. Set the active project:

```bash
gcloud config set project YOUR_PROJECT_ID
```

### 0.2 Clone the repository

```bash
git clone https://github.com/AbiramiSukumaran/project-01-data-science-agent
cd project-01-data-science-agent
```

### 0.3 Configure the `.env` file

```bash
cp .env.example .env
nano .env
```

Edit the values (keep the double quotes and do not put spaces around `=`):

```bash
export PROJECT_ID="YOUR_PROJECT_ID"
export REGION="us-central1"
export BQ_DATASET="auraretail_ds"
export BQ_LOCATION="US"
export GCS_STAGING_BUCKET="YOUR_PROJECT_ID-auraretail-staging"
export PRINCIPAL_EMAIL="user:your-email@example.com"
```

Important details:
- Keep the **`user:`** prefix in `PRINCIPAL_EMAIL`. It is the IAM member format.
- Use the same email you are signed in with.
- Never commit `.env` or credentials to Git.

Save in nano with `Ctrl+O`, `Enter`, then exit with `Ctrl+X`. Verify with `cat .env`.

### 0.4 Enable APIs and grant IAM roles

```bash
sed -i 's/--quiet/--condition=None --quiet/' infra/01_enable_apis_and_iam.sh
./infra/01_enable_apis_and_iam.sh
```

If you see `Permission denied`, run `chmod +x infra/*.sh` and retry.

### 0.5 Load the AuraRetail data into BigQuery

```bash
./infra/02_load_bigquery_dataset.sh
```

### 0.6 Verify

1. Open **BigQuery** (**☰ → BigQuery**).
2. In the Explorer, expand your project and confirm `auraretail_ds` contains the 4 tables and 2 views listed above.

### 0.7 Download the files needed later

From the repo (via GitHub's **Download raw file**, or Cloud Shell's download option), save to your computer:

- `data/sample_marketing_campaigns.csv`
- `notebooks/01_day_in_the_life_dsa_walkthrough.ipynb`

You will also need these text files from the repo:

- `config/custom_instructions.md`
- `notebooks/dsa_prompt_playbook.md` (contains Prompts 2 to 6)

---

## Stage 1 (9:00 AM): Visual Discovery in BigQuery Data Canvas

**Goal:** Join tables and chart revenue and churn by region using natural language, without writing SQL by hand.

1. In **BigQuery Studio**, click **+** (new tab) and choose **Data canvas**.
2. Search for `auraretail_ds` and add **`customers`**, **`orders`** and **`support_tickets`** to the canvas.
3. Under the `orders` node, in the **"Branch another node"** area, click **Join** and select `customers`.
4. In the prompt bar of the new query node, enter:

```text
Join customers and orders on customer_id. Calculate total order count, net revenue where net_amount_usd > 0 and rev_adj_flg = 'N', and churn rate grouped by region and cust_tier_cd. Order by net revenue descending.
```

5. Press **Enter**, review the generated SQL, and click **Run**.
6. On the results node click **Visualize** and enter:

```text
Create a grouped bar chart showing net revenue and churn rate by region.
```

7. Click **Save** and name the canvas (for example `auraretail_canvas`).

**Expected result:** A results table grouped by `region` and `cust_tier_cd`, plus a grouped bar chart of net revenue and churn rate.

> If you get an "ambiguous column `region`" error (both tables have `region`), ask Gemini to use `customers.region`.

---

## Stage 2 (10:30 AM): Custom Instructions, Python EDA and CSV Merge

**Goal:** Audit data quality, merge the marketing CSV, and visualize the findings using the default Python engine.

### 2.1 Upload the notebook

1. In BigQuery Studio's Explorer, hover over **Notebooks** under your project and click **⋮ → Upload Notebook**.
2. Select `01_day_in_the_life_dsa_walkthrough.ipynb` and open it.
3. If a **Connect** button appears, connect to the default runtime.
4. Click the **Gemini icon** (*Toggle Gemini in Colab*) to open the agent panel.

> The first use of the Data Science Agent in a project can take **5 to 10 minutes** to provision.

### 2.2 Add the custom instructions

1. Copy the contents of `config/custom_instructions.md` from the repo.
2. In the notebook, click **+ Text** and paste them into a Markdown cell at the **top** of the notebook.

These rules tell the agent to check NULLs, outliers and class imbalance, avoid target leakage, report ROC-AUC, PR-AUC, precision, recall and F1, and flag cryptic columns as unverified assumptions.

### 2.3 Run Prompt 2 (Python EDA and CSV merge)

1. In the Gemini box, click **+ → Upload** and attach `sample_marketing_campaigns.csv`.
2. Type `@customers`, `@orders` and `@support_tickets` and pick each table from the list.
3. Paste **Prompt 2** from `notebooks/dsa_prompt_playbook.md` and send it.
4. Review the execution plan and click **Accept & run**.

**Expected result:** The agent reports data-quality findings (missing `age_band`, NULL `csat_score`, negative amounts, outliers), merges the CSV on `last_campaign_id = campaign_id`, produces diagnostic plots, and writes a summary. All steps show green ticks.

---

## Stage 3 (12:30 PM): BigQuery DataFrames (Zero-Copy Scale)

**Goal:** Build and train an XGBoost churn model while pushing feature engineering into BigQuery, so raw tables are never pulled into notebook memory.

1. Start a **new Gemini chat** and attach `@customers`, `@orders` and `@support_tickets`.
2. Paste **Prompt 3** from the playbook, replacing the project ID placeholder with your own. Keep the keyword **BigQuery DataFrames / BigFrames**.
3. Before accepting, check the generated code for:
   - `import bigframes.pandas as bpd`
   - `allow_large_results = False`
   - a `ColumnTransformer` for preprocessing
   - `XGBClassifier`
4. Click **Accept & run**.

**Expected result:** The pipeline trains successfully, the agent evaluates the model on a holdout set (ROC-AUC, precision, recall, F1) and provides a summary, and all steps show green ticks.

> Training can take several minutes. If the Gemini progress panel lags behind the notebook output, wait a couple of minutes, or ask the agent to continue with the evaluation step.

---

## Stage 4 (2:30 PM): BigQuery ML, Explainability and Forecasting

**Goal:** Train and explain a churn model, and forecast revenue, entirely in SQL inside BigQuery.

1. Start a new Gemini chat and attach the three tables.
2. Paste **Prompt 4** from the playbook (replace the project ID placeholder). Keep the keywords **BigQuery ML** and **SQL**.
3. Review the plan and look for:
   - `CREATE OR REPLACE MODEL ... model_type='BOOSTED_TREE_CLASSIFIER'`
   - `CREATE OR REPLACE MODEL ... model_type='ARIMA_PLUS'`
   - `ML.EVALUATE`, `ML.GLOBAL_EXPLAIN`, `ML.EXPLAIN_PREDICT`, `ML.FORECAST`
4. Click **Accept & run**.

**Expected result:**

| Output | Meaning |
|---|---|
| `churn_boosted_tree_v1` | Boosted tree churn classifier |
| `ML.EVALUATE` | Model quality metrics |
| `ML.GLOBAL_EXPLAIN` | Top churn drivers (for example recency, return rate, escalated tickets, CSAT) |
| `ML.EXPLAIN_PREDICT` | Per-customer Shapley attributions |
| `revenue_arima_plus_v1` | Time-series model per region |
| `ML.FORECAST` | 30-day revenue forecast with 95% confidence intervals |

**Fallback:** If the agent struggles, run the repo SQL manually in a BigQuery SQL tab, after replacing `{{PROJECT_ID}}` and `{{BQ_DATASET}}`:

- `sql/02_bqml_churn_model.sql`
- `sql/03_bqml_revenue_forecast.sql`

---

## Stage 5 (4:00 PM): PySpark Customer Segmentation

**Goal:** Segment customers into four behavioral cohorts using Spark 4.0 on Managed Service for Apache Spark (Spark Connect, `DataprocSparkSession`), with PCA followed by KMeans.

1. Start a new Gemini chat and attach the three tables.
2. Paste **Prompt 5** from the playbook (replace the project ID placeholder). Keep the keyword **PySpark**.
3. Check the generated code for `DataprocSparkSession`, `PCA`, `KMeans` (4 clusters) and `spark.stop()` at the end.
4. Click **Accept & run**.
5. **Authenticate when asked.** The first time, the notebook shows a link to authenticate for Managed Service for Apache Spark. Open it, choose your Google account and click **Allow**.
6. Wait about **60 to 90 seconds** for the serverless session to start.

**Expected result:** A summary table of 4 segments with customer count, average lifetime value, recency and churn rate, and a stopped Spark session at the end.

### Issue I hit in this stage

My first run failed because Spark was **not authenticated with my Google account**. The agent then retried with a **local Spark session** as a workaround, which also failed with a `PySparkRuntimeError`.

**What fixed it:**
1. Stop the agent run.
2. Complete the Google authentication using the link shown in the notebook.
3. **Runtime → Restart session** to clear the failed local Spark state.
4. Start a new Gemini chat, reattach the tables and rerun Prompt 5.
5. If the agent falls back to local mode, tell it: *"Use DataprocSparkSession (Managed Service for Apache Spark), not a local SparkSession. Do not fall back to local mode."*

---

## Stage 6 (5:00 PM): The Semantic Gap

**Goal:** Show what the agent cannot know without business context.

1. Start a new Gemini chat and attach `@customers` and `@orders`.
2. Paste **Prompt 6** from the playbook:

```text
Calculate last quarter's net revenue for Enterprise VIP customers who were eligible for an exception under our refund policy, using @customers and @orders.
```

3. Review the plan and the result.

**What to observe:** The agent has to guess what "Enterprise VIP" means (which `cust_tier_cd`), how "net revenue" is defined, and what the refund policy says. That policy lives in a document outside BigQuery, so the agent cannot know it. The stage demonstrates that agents need governed business context. The series' next part addresses this with Knowledge Catalog.

---

## Cleanup

Do this last, and download your notebook first (**File → Download → Download .ipynb**), because cleanup removes the lab resources.

1. **Stop Spark.** Run in a notebook cell:

```python
try:
    spark.stop()
except Exception as e:
    print(e)
```

2. **Stop runtimes.** In **Colab Enterprise → Runtimes**, stop any running runtime.
3. **Stop Dataproc sessions.** In **Dataproc → Interactive Sessions**, stop any active session.
4. **Run the cleanup script** in Cloud Shell:

```bash
cd project-01-data-science-agent
./infra/99_cleanup.sh
```

5. Optionally delete duplicate uploaded notebooks from the Explorer with **⋮ → Delete**.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Permission denied` running a script | `chmod +x infra/*.sh`, then retry |
| IAM or permission errors | Re-run `./infra/01_enable_apis_and_iam.sh` and confirm `PRINCIPAL_EMAIL` has the `user:` prefix and matches your signed-in account |
| `@customers` not found in Gemini | `@mentions` only search the current project. Confirm the right project is selected, or use **Add to Gemini → BigQuery tables** |
| Agent slow on first use | Wait 5 to 10 minutes for first-time provisioning |
| "Ambiguous column `region`" in Data Canvas | Ask Gemini to qualify the column as `customers.region` |
| Curly quotes break a prompt (`‘N’`) | Retype the quotes manually as straight quotes (`'N'`) |
| "Automatic saving failed, file updated remotely or in another tab" | Close duplicate tabs of the same notebook, download a backup with **File → Download → .ipynb**, and use **Show diff** or **Save a copy** |
| Gemini progress panel not updating although the cell finished | Wait a couple of minutes, or ask the agent to continue with the next step |
| Spark fails or "not authenticated" | Authenticate via the notebook link, restart the session, rerun Prompt 5, and tell the agent not to use local Spark |
| Billing or Sandbox restriction message | Link a billing account to the project (or use a lab account), then retry |
| Same notebook uploaded several times | Work in a single copy and delete the extras |

---

## Results and Screenshots

> Replace the placeholders below with your own screenshots and metrics before submission.

| Stage | Evidence | Screenshot |
|---|---|---|
| Step 0 | `auraretail_ds` with 4 tables and 2 views | `screenshots/00_dataset.png` |
| Stage 1 | Join results and grouped bar chart | `screenshots/01_data_canvas.png` |
| Stage 2 | EDA findings and CSV merge plots | `screenshots/02_python_eda.png` |
| Stage 3 | BigFrames XGBoost metrics | `screenshots/03_bigframes.png` |
| Stage 4 | BQML evaluation, Shapley explanations, forecast chart | `screenshots/04_bqml.png` |
| Stage 5 | Four customer segments summary | `screenshots/05_pyspark.png` |
| Stage 6 | Semantic gap response | `screenshots/06_semantic_gap.png` |

### Metrics summary (fill in from your run)

| Model | Metric | Value |
|---|---|---|
| BigFrames XGBoost | ROC-AUC | _your value_ |
| BigQuery ML boosted tree | ROC-AUC | _your value_ |
| BigQuery ML boosted tree | Precision / Recall / F1 | _your values_ |
| ARIMA_PLUS | 30-day forecast per region | _see chart_ |
| KMeans | Segments and sizes | _see table_ |

---

## Key Takeaways

- **Choose the engine for the job.** Data Canvas for fast exploration, Python for hygiene and EDA, BigQuery DataFrames and BigQuery ML for scale, and Spark for distributed workloads.
- **Keywords steer the agent.** Words such as `BigFrames`, `BigQuery ML`/`SQL` and `PySpark` route the Data Science Agent to a specific engine.
- **Custom instructions act as guardrails.** Rules for leakage, metrics and data checks make results more trustworthy.
- **Push compute to the data.** BigQuery DataFrames and BigQuery ML avoid copying raw tables into notebook memory.
- **Explainability matters.** Shapley attributions turn a churn score into actionable reasons.
- **Agents still need business context.** Stage 6 shows why definitions such as "Enterprise VIP" and policy rules must be provided, not guessed.
- **Review before you run.** Reading the agent's plan and code before accepting caught engine mismatches (such as a fallback to local Spark).

---

## Acknowledgements

- **Abirami Sukumaran**, author of the blog, notebook, prompt playbook and infrastructure scripts.
- Google Cloud, BigQuery Studio and the Gemini Data Science Agent.

## License and Disclaimer

This README is a personal walkthrough for learning purposes. All lab content, datasets and prompts belong to their original author. Running the lab may incur Google Cloud charges, so always complete the cleanup step.
