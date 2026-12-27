# Industrial Intelligence Platform

## Project Overview

Industrial Intelligence Platform is a data analysis project focused on understanding industrial machine failures.

The goal is to explore machine operating conditions, identify patterns associated with failures, and investigate how data analysis and machine learning could support industrial maintenance teams.

## Current Status

**Phase 1 – Exploratory Data Analysis (EDA)**

- Dataset loaded and inspected.
- Missing values checked.
- Machine failure distribution analyzed.
- Operating measurements compared between machines with and without failures.
- Tool wear distribution explored and visualized.

## Dataset

The project currently uses the **AI4I 2020 Predictive Maintenance Dataset**.

The dataset contains 10,000 observations and 14 columns, including:

- Air temperature (K)
- Process temperature (K)
- Rotational speed (rpm)
- Torque (Nm)
- Tool wear (min)
- Machine failure indicators

**Important limitation:** The dataset is synthetic. It is useful for learning and experimentation, but findings must be validated on real industrial data before being used in operational decisions.

## Project Goals

1. Understand the factors associated with machine failures.
2. Explore patterns in machine operating conditions.
3. Investigate predictive maintenance techniques.
4. Evaluate model performance, especially its ability to detect failures.
5. Communicate results with clear measurements, units, and limitations.

## Technologies

- Python
- Pandas
- Matplotlib
- Git and GitHub

## Project Structure

```text
industrial-intelligence/
├── data/
│   └── raw/
│       └── ai4i2020.csv
├── src/
│   ├── check_environment.py
│   └── explore_data.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Current Findings

Initial analysis suggests that observations associated with machine failures have higher average and median tool wear than observations without failures.

However, the distributions overlap. Tool wear alone cannot reliably determine whether a machine will fail.

These findings describe associations, not proven causes.

## Next Steps

- Continue exploratory data analysis.
- Investigate relationships between operating variables.
- Prepare the dataset for machine learning.
- Build and evaluate an initial failure-detection model.

---

**Project status:** In development.