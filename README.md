# Data Analyst Salary Prediction & Market Deep Dive

**Analyzes 2,000+ Data Analyst job listings to predict salary ranges based on skills and industry. Provides a data-driven guide for job seekers on top-paying sectors and essential skills (SQL, Python).**

---

## Project Motivation and Goal

The Data Analyst job market is highly competitive and often opaque regarding compensation. Job seekers need clear, data-backed insights into what drives salary and which skills offer the highest return on investment.

This project addresses that need by:

1.  **Market Analysis:** Performing **Exploratory Data Analysis (EDA)** to identify trends in required skills, company ratings, and high-growth sectors.
2.  **Feature Engineering:** Extracting quantifiable skills (e.g., Python, SQL, Tableau) from raw job descriptions.
3.  **Predictive Modeling:** Building a **Linear Regression Model** to predict the average salary range ($K) based on key job attributes and extracted skills.

## Data and Methodology

### Dataset

| File Name | Description |
| :--- | :--- |
| `DataAnalyst.csv` | Over 2,000 job listings for Data Analyst positions, including Salary Estimate, Job Description, Company Rating, Sector, and Size. |

### Methodology

* **Data Cleaning:** Handled missing values (`-1` markers) and normalized text fields (like `Salary Estimate`).
* **Feature Engineering:** Used string matching to create boolean columns for in-demand skills: `has_sql`, `has_python`, `has_excel`, etc.
* **Model:** A **Linear Regression** model was implemented to establish a transparent and interpretable baseline for salary prediction.

## Get Started

### Prerequisites

You will need Python 3.x and the following libraries:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
