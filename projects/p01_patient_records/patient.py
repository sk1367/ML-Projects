"""Patient records with validation and an insurance cost estimate.

The cost formula is Codecademy's illustrative linear formula, not a real pricing
model. The coefficients live in one dictionary so the single-patient method and
the vectorised table version can never disagree.

Run: python -m projects.p01_patient_records.patient
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

COST_COEFFICIENTS = {
    "age": 250.0,
    "sex": -128.0,
    "bmi": 370.0,
    "num_of_children": 425.0,
    "smoker": 24_000.0,
}
COST_INTERCEPT = -12_500.0

# WHO adult BMI bands: (upper bound, label)
BMI_BANDS = [(18.5, "Underweight"), (25.0, "Healthy weight"), (30.0, "Overweight")]


@dataclass
class Patient:
    name: str
    age: int
    sex: int  # 0 = female, 1 = male (the course's encoding)
    bmi: float
    num_of_children: int
    smoker: int  # 0 = non-smoker, 1 = smoker

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        if not 0 <= self.age <= 120:
            raise ValueError("age must be between 0 and 120")
        if self.sex not in (0, 1):
            raise ValueError("sex must be 0 or 1")
        if not 10 <= self.bmi <= 80:
            raise ValueError("bmi must be between 10 and 80")
        if self.num_of_children < 0:
            raise ValueError("num_of_children cannot be negative")
        if self.smoker not in (0, 1):
            raise ValueError("smoker must be 0 or 1")

    def estimated_insurance_cost(self) -> float:
        cost = COST_INTERCEPT + sum(coef * getattr(self, field) for field, coef in COST_COEFFICIENTS.items())
        return round(max(cost, 0.0), 2)

    def bmi_category(self) -> str:
        for upper, label in BMI_BANDS:
            if self.bmi < upper:
                return label
        return "Obese"

    def update(self, **changes: float) -> float:
        """Change one or more fields, re-validate, and return the new cost.

        If the new values are invalid the record is left exactly as it was.
        """
        unknown = set(changes) - set(COST_COEFFICIENTS) - {"name"}
        if unknown:
            raise AttributeError(f"unknown fields: {sorted(unknown)}")
        before = asdict(self)
        for field, value in changes.items():
            setattr(self, field, value)
        try:
            self._validate()
        except ValueError:
            for field, value in before.items():
                setattr(self, field, value)
            raise
        return self.estimated_insurance_cost()

    def to_dict(self) -> dict:
        return {
            **asdict(self),
            "bmi_category": self.bmi_category(),
            "estimated_cost_usd": self.estimated_insurance_cost(),
        }


def estimate_costs(patients: pd.DataFrame) -> pd.Series:
    """Vectorised version for a whole table of patients (one row per patient)."""
    cost = COST_INTERCEPT + sum(coef * patients[field] for field, coef in COST_COEFFICIENTS.items())
    return cost.clip(lower=0).round(2)


def main() -> pd.DataFrame:
    patient = Patient("John Doe", age=25, sex=1, bmi=22.2, num_of_children=0, smoker=0)
    print(f"{patient.name}: ${patient.estimated_insurance_cost():,.2f}")
    print(f"After birthday: ${patient.update(age=26):,.2f}")
    print(f"After first child: ${patient.update(num_of_children=1):,.2f}")

    table = pd.DataFrame(
        [
            patient.to_dict(),
            Patient("Jane Roe", 41, 0, 31.4, 2, 1).to_dict(),
            Patient("Sam Poe", 63, 1, 27.0, 3, 0).to_dict(),
        ]
    )
    assert (estimate_costs(table) == table["estimated_cost_usd"]).all()
    print(table.to_string(index=False))
    return table


if __name__ == "__main__":
    main()
