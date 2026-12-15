"""Tabular tasks with NAMED input features (A1 'tab' suite).

Motivation (Goworek et al., arXiv 2611.21449): reading a network works when its input layer has a meaning the reader can map.
Here every net has the same 8 named inputs and the same shape (8-16-16-1); the four tasks differ only in which features matter
and with which sign. Features are independent standard normals (already standardized), so a first-layer weight is directly
comparable across inputs. Fresh synthetic rules, so there is nothing to memorise.
"""
from __future__ import annotations

import numpy as np

FEATURES = ["age", "income", "debt", "credit_score", "years_employed", "late_payments", "savings", "loan_amount"]
F = {n: i for i, n in enumerate(FEATURES)}
TASKS = ["default_risk", "high_earner", "retirement_ready", "loan_too_large"]

# label 1 iff the linear rule (+ a mild interaction, so the net needs its hidden layers) is > 0
RULES = {
    "default_risk": lambda X: X[:, F["late_payments"]] + X[:, F["debt"]] - X[:, F["credit_score"]],
    "high_earner": lambda X: X[:, F["income"]] + 0.5 * X[:, F["years_employed"]] - 0.5,
    "retirement_ready": lambda X: X[:, F["savings"]] + 0.7 * X[:, F["age"]] - 0.3 * X[:, F["debt"]] * (X[:, F["age"]] > 0),
    "loan_too_large": lambda X: X[:, F["loan_amount"]] - 0.6 * X[:, F["income"]] - 0.6 * X[:, F["savings"]],
}

DESCRIBE = {
    "default_risk": "default risk: will the person miss loan payments (bad payment history, high debt, low credit score)",
    "high_earner": "high earner: is the person's income in the top bracket (income, job seniority)",
    "retirement_ready": "retirement ready: does the person have enough saved for their age to retire soon",
    "loan_too_large": "loan too large: is the requested loan too big relative to income and savings",
}


def label(task: str, X: np.ndarray) -> np.ndarray:
    return (RULES[task](X) > 0).astype(np.float64)


def sample(task: str, n: int, rng: np.random.Generator):
    X = rng.normal(size=(n, len(FEATURES)))
    return X, label(task, X)
