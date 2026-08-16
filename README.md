# Food Delivery Time Prediction — C++

This is the C++17 port of the Python implementation of my food-delivery analytics project.

## Translation Path

**Original R/Quarto analysis → Python implementation → C++ implementation**

The C++ source follows the Python workflow. The original R results are used as numerical verification targets.

## Research Question

Which operational and environmental factors most significantly determine food delivery time, and how can companies use this information to reduce delays?

## Workflow

The C++ implementation reproduces the main numerical workflow from `project.py`:

1. Load and clean the original CSV.
2. Fit the simple distance-only regression.
3. Fit the full baseline regression.
4. Compare untransformed, log-transformed, and square-root-transformed responses.
5. Perform a Box-Cox grid search to evaluate the response transformation.
6. Mean-center the continuous predictors.
7. Fit all three advanced models.
8. Compare adjusted R-squared and AIC.
9. Select **Model 2, the interaction model**, as the final model.
10. Report coefficient confidence intervals.
11. Run Breusch-Pagan diagnostics.
12. Evaluate final-model terms with Type II F tests matching the Python/R F statistics.
13. Calculate GVIF-style multicollinearity diagnostics.
14. Calculate studentized residuals, leverage, and Cook's distance.
15. Reproduce the original prediction example and verify it against the Python/R result.

The Python implementation remains the reference for graphical output and the exact Shapiro-Wilk normality test. The C++ Type II F statistics match the Python/R results; displayed F-test and Breusch-Pagan p-values are calculated with lightweight approximations because this version intentionally avoids external numerical libraries.

## Final Model

The selected final model contains:

- Distance × Vehicle Type
- Preparation Time × Time of Day
- Courier experience
- Weather
- Traffic level

```text
sqrt(Delivery Time) ~
    Distance * Vehicle Type
    + Preparation Time * Time of Day
    + Courier Experience
    + Weather
    + Traffic
```

Model 2 was selected because it best addressed the research question and provided useful operational interpretation, even though the polynomial model produced slightly better numerical fit criteria.

## Implementation Details

The C++ version uses only the standard library. It implements the design matrix, categorical encoding, interaction terms, ordinary least squares, matrix inversion, Box-Cox grid search, model-fit statistics, confidence intervals, Breusch-Pagan diagnostics, Type II hypothesis tests, GVIF diagnostics, influence measures, and prediction calculations directly in C++.

## Build

```bash
g++ -std=c++17 -O2 project.cpp -o food_delivery.exe
```

## Run

```bash
./food_delivery.exe Food_Delivery_Times.csv
```

## Verification Target

For the original hypothetical delivery:

```text
Distance = 4 km
Preparation time = 25 minutes
Courier experience = 2 years
Vehicle = Car
Time of day = Evening
Weather = Clear
Traffic = Medium
```

the target prediction is approximately:

```text
45.96152 minutes
95% prediction interval: [30.22943, 64.97740]
```

The C++ program checks its own result against this target when it runs.
