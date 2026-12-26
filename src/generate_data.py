"""Deterministic dataset generator for Employee Attrition Prediction using Stacking Classifier."""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_attrition_stacking_data(n_samples: int = 2500, seed: int = 110) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.integers(21, 61, size=n_samples)
    department = rng.choice(["Product", "Sales", "Data & Analytics", "Support", "People Ops"], size=n_samples, p=[0.32, 0.25, 0.18, 0.17, 0.08])
    overtime = rng.choice(["Yes", "No"], size=n_samples, p=[0.28, 0.72])
    business_travel = rng.choice(["Non-Travel", "Travel_Rarely", "Travel_Frequently"], size=n_samples, p=[0.16, 0.63, 0.21])
    marital_status = rng.choice(["Single", "Married", "Divorced"], size=n_samples, p=[0.33, 0.47, 0.20])
    commute_minutes = rng.integers(10, 95, size=n_samples)
    manager_support_score = rng.integers(1, 6, size=n_samples)
    job_satisfaction = rng.integers(1, 5, size=n_samples)
    work_life_balance = rng.integers(1, 5, size=n_samples)
    performance_rating = rng.choice([2, 3, 4, 5], size=n_samples, p=[0.08, 0.54, 0.28, 0.10])
    total_working_years = np.clip(age - rng.integers(20, 24, size=n_samples), 0, 38)
    years_at_company = np.clip((total_working_years * rng.uniform(0.22, 0.88, n_samples)).round().astype(int), 0, 30)
    years_since_last_promotion = np.clip((years_at_company * rng.uniform(0.0, 0.75, n_samples)).round().astype(int), 0, 12)
    monthly_income = (3100 + total_working_years * 340 + (department == "Data & Analytics") * 1600 + (department == "Product") * 1400 + rng.normal(0, 880, n_samples)).clip(2400, 22000).round().astype(int)

    logit = (
        -2.05
        + 1.85 * (overtime == "Yes")
        + 0.85 * (business_travel == "Travel_Frequently")
        + 0.65 * (marital_status == "Single")
        + 0.025 * (commute_minutes - 50)
        - 0.60 * (manager_support_score - 3.0)
        - 0.58 * (job_satisfaction - 2.5)
        - 0.52 * (work_life_balance - 2.5)
        - 0.55 * ((monthly_income - 7500) / 3000.0)
        - 0.09 * (years_at_company - 5)
        + 0.16 * (years_since_last_promotion - 2)
        + rng.normal(0, 0.30, n_samples)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    attrition = np.where(rng.uniform(0, 1, n_samples) < prob, "Yes", "No")

    return pd.DataFrame(
        {
            "age": age,
            "department": department,
            "overtime": overtime,
            "business_travel": business_travel,
            "marital_status": marital_status,
            "commute_minutes": commute_minutes,
            "manager_support_score": manager_support_score,
            "job_satisfaction": job_satisfaction,
            "work_life_balance": work_life_balance,
            "performance_rating": performance_rating,
            "total_working_years": total_working_years,
            "years_at_company": years_at_company,
            "years_since_last_promotion": years_since_last_promotion,
            "monthly_income": monthly_income,
            "attrition": attrition,
        }
    )


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "data" / "employee_attrition_stacking.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_attrition_stacking_data()
    df.to_csv(out_path, index=False)
    print(f"Saved dataset {df.shape} (attrition={(df['attrition'] == 'Yes').mean():.2%}) to {out_path}")


if __name__ == "__main__":
    main()
