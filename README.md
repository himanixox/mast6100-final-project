# MAST6100 Final Project: Predicting Credit Card Default

This is my individual final project for MAST6100
(Machine Learning and Deep Learning).
I'm doing the analysis in R.

## Research question

Can we predict whether a credit card customer will
default on their next payment and do more flexible models
(trees and a neural network) actually do a better job than logistic regression?

## Data

Default of Credit Card Clients (Yeh and Lien, 2009) from
the UCI Machine Learning Repository.

- Link: https://doi.org/10.24432/C55S3H
- 30,000 customers from a bank in Taiwan (April to September 2005)
- 23 predictors (credit limit, sex, education, marital status,
  age, 6 months of repayment status, bill amounts and payment amounts)
- Response: default next month (1 = yes, 0 = no).
  Around 22% of customers defaulted.

The CSV is saved in `data/credit_default.csv`.

## How to run

Open `mast6100-final-project.Rproj` in RStudio,
then run `R/credit_default_analysis.R` from the top.

## Progress log

### 29th November 2026
- Set up the GitHub repo and RStudio project.
- Downloaded the dataset from UCI and added it to the data folder.

### 30th November 2026
- Started the main script.
- Renamed the columns using the UCI variable names.
- Checked for missing values, odd category codes,
  value ranges and repeated rows.
- Found some education/marriage codes that aren't explained, and that
  one-month-late (code 1) almost never appears in the earlier repayment months.
- Turned sex, education, marriage and repayment status into factors.
- Grouped the unexplained education and marriage codes and the long repayment delays.
- Split the data 80/20 into training (24,000) and test (6,000) sets.
- EDA on the training data: default rates by group, boxplots and correlations.
- Repayment status matters the most and the bill amounts
  are all correlated with each other.
- Fitted the logistic regression (GLM) with all predictors and
  then used stepAIC to simplify it.
- Looked at the odds ratios and confidence intervals and
  checked the residuals with a half-normal plot.
  
- Fitted LDA as an alternative to the logistic regression.
- The LDA coefficients mostly agree with the logistic regression,
  but the score plot shows a lot of overlap between the two groups.
- Fitted a classification tree and pruned it with cross-validation.
- Fitted bagging and a random forest and compared them with OOB error
  (The random forest was slightly better).
- Got keras up and working (had to switch to Python 3.11 because TensorFlow
  doesn't support 3.13).
- Fitted a neural network with two hidden layers and dropout (used 20% of the
  training set for validation).
- Validation loss levelled off after around 10 epochs and didn't go back up.
  NO sign of overfitting.