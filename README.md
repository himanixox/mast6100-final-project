# MAST6100 Final Project: Predicting Credit Card Default

This is my individual final project for MAST6100
(Machine Learning and Deep Learning).
I'm doing the analysis in R.

## Research question

"Can we predict whether a credit card customer will default on their next
payment and do more flexible models (a classification tree, random forest 
and neural network) actually do better than logistic regression and LDA?"

I used AUC to see how well the models ranked customers by default risk.
I also checked how many defaults they caught and how many false positives they 
gave at each cutoff.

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

1. Open `mast6100-final-project.Rproj` in RStudio so the working directory
   is the project folder.
2. Install the packages in section 26 of my script.
3. Run `R/credit_default_analysis.R` from the top.
4. The script saves the figures to `figures/` and the result tables to `results/`.
5. To open the report, open `report.Rmd` and click Knit.

## Files

- `R/credit_default_analysis.R` - the full analysis
- `report.Rmd` - the report (knits to Word)
- `data/credit_default.csv` - original UCI data
- `figures/` - plots used in the report
- `results/` - comparison tables and odds ratios

## Progress log

### 29th November 2026
- Set up the GitHub repo and RStudio project.
- Downloaded the dataset from UCI and added it to the data folder.

### 30th November 2026
- Started the main script.
- Renamed the columns using the UCI variable names.
- Checked for missing values, odd category codes,
  value ranges and repeated rows.
- Found some education/marriage codes that aren't explained and that
  one month late (code 1) almost never appears in the earlier repayment months.
- Turned sex, education, marriage and repayment status into factors.
- Grouped the unexplained education and marriage codes and the long repayment delays.
- Split the data 80/20 into training (24,000) and test (6,000) sets.
- EDA on the training data: default rates by group, boxplots and correlations.
- September repayment status showed the clearest difference in default rates.
  The monthly bill amounts had a strong correlation.
- Fitted the logistic regression (GLM) with all predictors and
  then used stepAIC to simplify it.
- Looked at the odds ratios and confidence intervals and
  checked the residuals with a half-normal plot.
  
- Fitted LDA as an alternative to the logistic regression.
- The LDA score plot showed a lot of overlap between customers who
  defaulted and those who didn’t.
- Fitted a classification tree and pruned it with cross-validation.
- Fitted bagging and a random forest and compared them with OOB error
  (The random forest was only a little bit better).
- Got keras working (had to switch to Python 3.11 because TensorFlow
  doesn't support 3.13).
- Fitted a neural network with two hidden layers and dropout (used 20% of the
  training set for validation).
- Validation loss levelled off after around 10 epochs and didn't go back up.
  NO sign of overfitting.
  
### 1st December 2026
- Compared all the models on the test set
  (accuracy, sensitivity, specificity, AUC) and plotted the ROC curves.
- Tried a lower cutoff (0.22) as well as 0.5 to see the trade-off between
  catching defaults and false positives.
- Logistic regression, LDA, the random forest and the neural network
  all ended up with really similar AUCs (around 0.76).

- Started writing the report in R Markdown.
- Wrote the introduction (motivation, research question and section outline) and the data section.
- Set up a Word template so the report uses Times New Roman font.
- Fixed the tables so they look clear and readable in Word.
- Wrote the EDA section with the repayment status bar chart and the credit limit boxplot.
- Wrote the methods section for each model (logit and likelihood, AIC, 
  LDA discriminant function, tree deviance and pruning, random forest
  and the neural network's ReLU, sigmoid and cross-entropy loss).
- Wrote the results section: odds ratio table with CIs for 
  the GLM, the other models, both comparison tables and the ROC curves.
- Wrote the discussion/limitations and conclusion section, so my draft of the report is done!!

### 2nd December 2026
- Checked for interaction and non-linear effects in the logistic regression 
  after my mini-project feedback (AIC improved, test AUC went from 0.7615 to 0.7654).

### 3rd December 2026
- Went through the whole report to correct wording and made sure it sounds clear.
- Fixed some typos and grammar.
- Cut parts that repeated the tables or earlier sections and made the last 
  two figures slightly smaller, so the report fits on 10 pages.
  
### 4th December 2026
- Added a software info section to the end of my analysis script.
- Updated the README with instructions on how to run everything.

### 5th December 2026
- Made the 5 page presentation slides.

## Extra notes

Lecturer shared a commit message format (Task / Changes / Testing / Issues / Resolution) on 1st 
December, after most of my coding was already done.
The commits I carried out earlier have short messages, so I've written up the testing 
and problems in a table from those days here. Commits from after 1st December use that format.

| Stage | Testing | Issues | Resolution |
|---|---|---|---|
| Data checks | Ran each check and compared my output with the UCI description | Some education, marriage and repayment codes weren't explained | Grouped them when preparing the variables |
| Preparing variables | Checked the new group counts and that `sum(is.na(credit))` was 0 | None |
| Logistic regression | Checked `stepAIC` output, odds ratios and the half-normal plot | Bill amounts had unstable coefficients | Explained it with the EDA correlations and using `stepAIC` removed most of them |
| Classification tree | Ran `cv.tree` and checked the CV errors | Trees with 4 and 2 leaves performed on an equal level and `which.min()` picked 4 | Decided to prune to 2 leaves manually and create a plot, since it was predicting the same |
| Random forest | Compared bagging and random forest OOB error | | | | Ran the tree section first |
| Neural network | Checked the training curves for overfitting | keras failed at first because TensorFlow doesn't support Python 3.13 | Used Python 3.11 instead so it would run |
| Test comparison | Checked both tables and the ROC plot | `predict()` failed for LDA after restarting R | So I reloaded `MASS` with `library(MASS)` |
| Report | Knitted to Word and checked the layout and page count | Found that my tables were not clear, flextable wouldn't install. Also, report was 4 pages too long | Used shorter table names with `kable` and Used a Word template with smaller fonts and margins to get it down to 10 pages |