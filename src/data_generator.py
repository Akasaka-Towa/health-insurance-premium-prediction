"""
Synthetic healthcare dataset generator.
Produces a CSV with 20 features and target: monthly_premium_inr
"""
import numpy as np
import pandas as pd
from pathlib import Path


FEATURE_NAMES = [
    "age_years",
    "bmi",
    "is_smoker",
    "children_count",
    "annual_income_lakh",
    "exercise_hours_per_week",
    "stress_level",
    "existing_medical_conditions",
    "cholesterol_mg_dl",
    "systolic_bp",
    "diastolic_bp",
    "blood_glucose_fasting",
    "family_history_heart_disease",
    "family_history_diabetes",
    "alcohol_units_per_week",
    "diet_quality_score",
    "sleep_hours_per_night",
    "previous_hospitalizations",
    "city_tier",
    "plan_type_encoded",
]

TARGET_COL = "monthly_premium_inr"


def generate_dataset(n_samples: int = 10000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age                          = rng.integers(18, 75, n_samples).astype(float)
    bmi                          = rng.normal(25.5, 5.0, n_samples).clip(15, 50)
    is_smoker                    = rng.binomial(1, 0.22, n_samples).astype(float)
    children_count               = rng.integers(0, 6, n_samples).astype(float)
    annual_income_lakh            = rng.lognormal(2.2, 0.6, n_samples).clip(1.5, 80)
    exercise_hours_per_week      = rng.exponential(3.5, n_samples).clip(0, 20)
    stress_level                 = rng.integers(1, 11, n_samples).astype(float)
    existing_medical_conditions  = rng.integers(0, 5, n_samples).astype(float)
    cholesterol_mg_dl            = rng.normal(190, 35, n_samples).clip(100, 350)
    systolic_bp                  = rng.normal(120, 18, n_samples).clip(80, 200)
    diastolic_bp                 = rng.normal(80, 12, n_samples).clip(50, 130)
    blood_glucose_fasting        = rng.normal(95, 20, n_samples).clip(60, 300)
    family_history_heart_disease = rng.binomial(1, 0.30, n_samples).astype(float)
    family_history_diabetes      = rng.binomial(1, 0.25, n_samples).astype(float)
    alcohol_units_per_week       = rng.exponential(2.5, n_samples).clip(0, 30)
    diet_quality_score           = rng.integers(1, 11, n_samples).astype(float)
    sleep_hours_per_night        = rng.normal(7.0, 1.2, n_samples).clip(3, 12)
    previous_hospitalizations    = rng.integers(0, 8, n_samples).astype(float)
    city_tier                    = rng.integers(1, 4, n_samples).astype(float)
    plan_type_encoded            = rng.integers(0, 4, n_samples).astype(float)

    # Actuarially-motivated premium formula (INR/month)
    base = 2500.0
    premium = (
        base
        + age * 55
        + bmi * 40
        + is_smoker * 4500
        + children_count * 300
        + annual_income_lakh * 25
        - exercise_hours_per_week * 60
        + stress_level * 120
        + existing_medical_conditions * 800
        + (cholesterol_mg_dl - 190) * 8
        + (systolic_bp - 120) * 12
        + (diastolic_bp - 80) * 8
        + (blood_glucose_fasting - 95) * 6
        + family_history_heart_disease * 900
        + family_history_diabetes * 700
        + alcohol_units_per_week * 50
        - diet_quality_score * 80
        - sleep_hours_per_night * 50
        + previous_hospitalizations * 600
        + city_tier * 200
        + plan_type_encoded * 500
        + rng.normal(0, 600, n_samples)          # noise
    ).clip(500, 80000)

    df = pd.DataFrame({
        "age_years":                    age,
        "bmi":                          np.round(bmi, 2),
        "is_smoker":                    is_smoker,
        "children_count":               children_count,
        "annual_income_lakh":           np.round(annual_income_lakh, 2),
        "exercise_hours_per_week":      np.round(exercise_hours_per_week, 2),
        "stress_level":                 stress_level,
        "existing_medical_conditions":  existing_medical_conditions,
        "cholesterol_mg_dl":            np.round(cholesterol_mg_dl, 1),
        "systolic_bp":                  np.round(systolic_bp, 1),
        "diastolic_bp":                 np.round(diastolic_bp, 1),
        "blood_glucose_fasting":        np.round(blood_glucose_fasting, 1),
        "family_history_heart_disease": family_history_heart_disease,
        "family_history_diabetes":      family_history_diabetes,
        "alcohol_units_per_week":       np.round(alcohol_units_per_week, 2),
        "diet_quality_score":           diet_quality_score,
        "sleep_hours_per_night":        np.round(sleep_hours_per_night, 2),
        "previous_hospitalizations":    previous_hospitalizations,
        "city_tier":                    city_tier,
        "plan_type_encoded":            plan_type_encoded,
        TARGET_COL:                     np.round(premium, 2),
    })
    return df


def generate_and_save(output_path: str = "data/insurance.csv",
                      n_samples: int = 10000, seed: int = 42):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataset(n_samples=n_samples, seed=seed)
    df.to_csv(output_path, index=False)
    print(f"Dataset generated → {output_path}  ({len(df)} rows, {df.shape[1]} columns)")
    return df


if __name__ == "__main__":
    generate_and_save()
