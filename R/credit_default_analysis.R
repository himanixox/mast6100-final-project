###############################################################################
# MAST6100: MACHINE LEARNING AND DEEP LEARNING
# FINAL PROJECT: PREDICTING CREDIT CARD DEFAULT
###############################################################################

# PURPOSE
# I want to predict whether a credit card customer defaults on their next
# payment. default is the response (0 = no default, 1 = default).
# First I check the data, then explore it and then fit and compare a few
# classification models (logistic regression, LDA, trees and a neural network).
# All the fitting and tuning is done on the training set, and the test set is
# only used at the end to compare them.
#
# THE DATA
# Default of Credit Card Clients (Yeh and Lien, 2009), from the UCI Machine
# Learning Repository: https://doi.org/10.24432/C55S3H
# I got the CSV from https://archive.ics.uci.edu/static/public/350/data.csv
# and saved it as data/credit_default.csv.
# It's 30,000 customers from a bank in Taiwan, from April to September 2005.
#
# HOW TO RUN THE SCRIPT
# Open mast6100-final-project.Rproj in RStudio first, so the working directory
# is the project folder. Then just run the script from the top.


###############################################################################
# 1. IMPORT THE DATA
###############################################################################

# Read in the CSV (the first row has the column names).
# credit_raw is the original data and credit is the copy I work with.
credit_raw <- read.csv("data/credit_default.csv", header = TRUE)

credit <- credit_raw


###############################################################################
# 2. RENAME THE COLUMNS
###############################################################################

# The UCI file calls the columns ID, X1 to X23 and Y, which is really
# confusing to work with. Checking the order first before I rename them.
names(credit)

# Renaming them using the names from the UCI variable description.
# These need to be in the exact same order as the columns above.
# PAY_0 to PAY_6 = repayment status (PAY_0 is September, PAY_6 is April).
# UCI skips PAY_1 for some reason, but I kept their names so it matches.
# BILL_AMT1 to 6 = bill amounts, PAY_AMT1 to 6 = amounts paid.
names(credit) <- c(
  "ID", "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
  "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
  "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
  "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
  "default"
)

names(credit)


###############################################################################
# 3. INITIAL DATA QUALITY CHECK
###############################################################################

# Number of rows and columns. Should be 30,000 customers and 25 columns
# (ID, the 23 predictors and the response).
dim(credit)

# What type of data is in each column
str(credit)

# Missing values overall and then for each column
sum(is.na(credit))
colSums(is.na(credit))

# How many customers defaulted
table(credit$default)
prop.table(table(credit$default))

# 30,000 rows and 25 columns as expected and there are no missing values.
# 23,364 customers didn't default and 6,636 did (22.12%).
# So just guessing "no default" for everyone would already be 77.88% right,
# which means accuracy by itself isn't going to say much about the models.


###############################################################################
# 4. CHECK THE CATEGORY CODES
###############################################################################

# What the UCI description says the codes mean:
# SEX: 1 = male, 2 = female
# EDUCATION: 1 = graduate school, 2 = university, 3 = high school, 4 = other
# MARRIAGE: 1 = married, 2 = single, 3 = other
table(credit$SEX)
table(credit$EDUCATION)
table(credit$MARRIAGE)

# SEX is fine, it only has 1 and 2.
# EDUCATION has some extra codes that aren't in the description:
# 0 (14 people), 5 (280) and 6 (51). MARRIAGE has an unexplained 0 (54 people).
# I'll sort these out later when I prepare the variables.

# Repayment status: -1 = paid on time, 1 to 9 = how many months late.
# There are also -2 and 0 codes which the description doesn't explain.
table(credit$PAY_0)
table(credit$PAY_2)
table(credit$PAY_3)
table(credit$PAY_4)
table(credit$PAY_5)
table(credit$PAY_6)

# Most people are -2, -1 or 0 in every month. Being 4+ months late is quite
# rare (less than 160 people in any month).
# Something weird I found: code 1 (one month late) is really common in PAY_0
# (3,688 people) but almost disappears in the earlier months - 28 in PAY_2,
# 4 in PAY_3, 2 in PAY_4 and none at all in PAY_5 and PAY_6.
# It looks like the earlier months were recorded differently, so I need to
# remember this when I prepare the variables.


###############################################################################
# 5. CHECK THE NUMERICAL VALUES
###############################################################################

# Ranges for credit limit, age, bills and payments
summary(credit[, c("LIMIT_BAL", "AGE",
                   "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
                   "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
                   "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
                   "PAY_AMT4", "PAY_AMT5", "PAY_AMT6")])

# Credit limits go from NT$10,000 to NT$1,000,000 and ages from 21 to 79.
# Some of the bills are negative, but that can happen if someone overpaid,
# so I don't think they're mistakes and I've left them in.
# For the bills and payments the means are extremely bigger than the medians,
# meaning that a few people have huge amounts.


###############################################################################
# 6. CHECK FOR REPEATED RECORDS
###############################################################################

# Check if any customer ID appears more than once.
sum(duplicated(credit$ID))

# Check for rows that are exactly the same after ID is left out.
# ID is the first column so -1 leaves it out.
sum(duplicated(credit[, -1]))

# No repeated IDs, but 35 rows are identical to another row apart from ID.
# However, different people can easily have the same values (e.g. people
# with no bills and no payments), so I've kept them in.


###############################################################################
# 7. PREPARING THE VARIABLES
###############################################################################

# ID's just a row number, not something that predicts default, so get rid of it.
credit$ID <- NULL

# SEX, EDUCATION and MARRIAGE are categories, so I've turned them into factors.
# The first level is the reference group in logistic regression.
credit$SEX <- factor(credit$SEX, levels = c(1, 2), labels = c("Male", "Female"))

# EDUCATION: code 4 ("other") only has 123 people and 0, 5 and 6 aren't
# explained, so I've grouped all of these together as "Other/unknown".
# If I didn't do this, some groups would be too small to estimate properly.
# First change 0 to 4, then change anything above 4 (so 5 and 6) to 4.
credit$EDUCATION <- ifelse(credit$EDUCATION == 0, 4, credit$EDUCATION)
credit$EDUCATION <- ifelse(credit$EDUCATION > 4, 4, credit$EDUCATION)

credit$EDUCATION <- factor(credit$EDUCATION,
                           levels = c(1, 2, 3, 4),
                           labels = c("Graduate school", "University",
                                      "High school", "Other/unknown"))

# MARRIAGE: code 0 isn't explained (54 people), so I've put it in with "Other".
credit$MARRIAGE <- ifelse(credit$MARRIAGE == 0, 3, credit$MARRIAGE)

credit$MARRIAGE <- factor(credit$MARRIAGE,
                          levels = c(1, 2, 3),
                          labels = c("Married", "Single", "Other"))

# The repayment status columns are codes, not numbers. E.g. the gap between
# -2 and -1 isn't the same thing as the gap between 3 and 4 months late.
# So I'm treating them as categories too.
# Being 3+ months late is rare, so I've grouped the long delays together.
#
# PAY_0 (September): kept 1 month late separate from 2+ months late,
# since there are loads of people in both groups.
credit$PAY_0 <- ifelse(credit$PAY_0 >= 2, 2, credit$PAY_0)

credit$PAY_0 <- factor(credit$PAY_0,
                       levels = c(-1, -2, 0, 1, 2),
                       labels = c("Paid on time", "Code -2", "Code 0",
                                  "1 month late", "2+ months late"))

# PAY_2 to PAY_6: code 1 doesn't really show up in these months,
# so I've grouped every delay together as "Late" (coded as 1).
credit$PAY_2 <- ifelse(credit$PAY_2 >= 1, 1, credit$PAY_2)
credit$PAY_3 <- ifelse(credit$PAY_3 >= 1, 1, credit$PAY_3)
credit$PAY_4 <- ifelse(credit$PAY_4 >= 1, 1, credit$PAY_4)
credit$PAY_5 <- ifelse(credit$PAY_5 >= 1, 1, credit$PAY_5)
credit$PAY_6 <- ifelse(credit$PAY_6 >= 1, 1, credit$PAY_6)

# Same levels and labels for all five months
pay_levels <- c(-1, -2, 0, 1)
pay_labels <- c("Paid on time", "Code -2", "Code 0", "Late")

credit$PAY_2 <- factor(credit$PAY_2, levels = pay_levels, labels = pay_labels)
credit$PAY_3 <- factor(credit$PAY_3, levels = pay_levels, labels = pay_labels)
credit$PAY_4 <- factor(credit$PAY_4, levels = pay_levels, labels = pay_labels)
credit$PAY_5 <- factor(credit$PAY_5, levels = pay_levels, labels = pay_labels)
credit$PAY_6 <- factor(credit$PAY_6, levels = pay_levels, labels = pay_labels)

# Check the new groups and make sure nothing has disappeared or turned into NA.
table(credit$EDUCATION)
table(credit$MARRIAGE)
table(credit$PAY_0)
table(credit$PAY_2)
sum(is.na(credit))

# Education is now 10,585 graduate school, 14,030 university, 4,917 high
# school and 468 other/unknown. Marriage is 13,659 married, 15,964 single
# and 377 other.
# PAY_0 has 3,688 people 1 month late and 3,130 people 2+ months late.
# No NAs, so every code ended up in a group.
# I picked these groups just from how many people had each code, not from
# who defaulted.


###############################################################################
# 8. CREATE TRAINING AND TEST SETS
###############################################################################

# Random 80/20 split: 24,000 customers for training and 6,000 for testing.
# set.seed() means I get the same split every time I run this.
# Sampling without replacement so nobody gets picked twice.
# Everything (EDA, fitting, tuning) uses the training set and the test set
# is left alone until I do the final comparison.
set.seed(1)

train_rows <- sample(1:nrow(credit), 24000, replace = FALSE)

# train_rows has the training row numbers and the minus sign chooses
# all the other rows for the test set.
credit_train <- credit[train_rows, ]
credit_test <- credit[-train_rows, ]

# Check the sizes
dim(credit_train)
dim(credit_test)

# Compare how many defaulted in each set
table(credit_train$default)
table(credit_test$default)

prop.table(table(credit_train$default))
prop.table(table(credit_test$default))

# 24,000 training and 6,000 test customers, both with 24 columns
# (23 predictors and the response).
# 21.97% defaulted in the training set and 22.73% in the test set.
# They're a bit different because the split is random, but both are close
# to the 22.12% in the full data.


###############################################################################
# 9. EDA: CATEGORICAL PREDICTORS
###############################################################################

# Using the training data only, so we're not using the test set yet.
# prop.table(..., 1) gives proportions across each row, so the column
# labelled 1 is the default rate for each group.
# These only look at one variable at a time, so they don't account for
# the other predictors.

# Accuracy if I just predicted "no default" for everyone in training
mean(credit_train$default == 0)
# 78.03% of training customers didn't default, so we need to beat this accuracy.

# SEX
table(credit_train$SEX, credit_train$default)
prop.table(table(credit_train$SEX, credit_train$default), 1)

# EDUCATION
table(credit_train$EDUCATION, credit_train$default)
prop.table(table(credit_train$EDUCATION, credit_train$default), 1)

# MARRIAGE
table(credit_train$MARRIAGE, credit_train$default)
prop.table(table(credit_train$MARRIAGE, credit_train$default), 1)

# Repayment status in September (most recent month)
table(credit_train$PAY_0, credit_train$default)
prop.table(table(credit_train$PAY_0, credit_train$default), 1)

# Repayment status in August
table(credit_train$PAY_2, credit_train$default)
prop.table(table(credit_train$PAY_2, credit_train$default), 1)
# Men defaulted a bit more than women (24.04% vs 20.62%).
# Education: 19.34% for graduate school, 23.43% for university and 24.96% for
# high school, so default goes up a bit as education goes down.
# The "Other/unknown" group is a bit weird: only 6.75% defaulted, but it's only
# 385 people and it's mostly the unexplained codes,
# so it might just be how those codes were recorded.
# Married 23.26%, single 20.83%, other 23.41% (only 299 people in other).
#
# Repayment status have the biggest differences. In September, people
# who paid on time or had codes -2 or 0 defaulted 13-17% of the time, but it
# jumps to 33.49% for 1 month late and 69.37% for 2+ months late.
# August shows a similar pattern: 55.53% of people who were late defaulted,
# compared to 16-18% for everyone else.
# So recent repayment history looks like it'll be the most useful predictor.

# Bar chart of September repayment status (split by whether they defaulted)
library(ggplot2)

pay0_plot <- ggplot(credit_train) + theme_minimal() +
  geom_bar(aes(x = PAY_0, fill = factor(default, labels = c("No default", "Default")))) +
  labs(
    title = "September repayment status by default outcome",
    x = "Repayment status in September (PAY_0)",
    y = "Number of customers",
    fill = "Outcome"
  )

pay0_plot
# 2+ months late is the only group where more people defaulted than didn't default.
# Code 0 is the biggest group but most of them didn't default.


###############################################################################
# 10. EDA: NUMERICAL PREDICTORS
###############################################################################

# Summaries for people who didn't default (0) and people who did (1)
summary(credit_train[credit_train$default == 0, c("LIMIT_BAL", "AGE", "BILL_AMT1", "PAY_AMT1")])
summary(credit_train[credit_train$default == 1, c("LIMIT_BAL", "AGE", "BILL_AMT1", "PAY_AMT1")])

# Boxplots to compare the two groups
limit_plot <- ggplot(credit_train) + theme_minimal() +
  geom_boxplot(aes(y = LIMIT_BAL,
                   x = factor(default, labels = c("No default", "Default")))) +
  labs(title = "Credit limit by default outcome",
       x = "Outcome", y = "Credit limit (NT dollars)")

limit_plot

age_plot <- ggplot(credit_train) + theme_minimal() +
  geom_boxplot(aes(y = AGE,
                   x = factor(default, labels = c("No default", "Default")))) +
  labs(title = "Age by default outcome",
       x = "Outcome", y = "Age (years)")

age_plot

# The payments are so skewed that the boxes get squashed at the bottom,
# so I've plotted log(1 + payment) instead. The +1 is so that people who
# paid 0 don't break the log. This is just for the plot, the data hasn't changed.
payment_plot <- ggplot(credit_train) + theme_minimal() +
  geom_boxplot(aes(y = log(1 + PAY_AMT1),
                   x = factor(default, labels = c("No default", "Default")))) +
  labs(title = "September payment by default outcome",
       x = "Outcome", y = "log(1 + payment)")

payment_plot
# Median credit limit is NT$150,000 for people who didn't default and only
# NT$90,000 for people who did, so lower limits go with more defaults.
# Age barely makes a difference as the median is 34 for both groups and the
# boxes are almost the same.
# The September bill is a bit lower for people who defaulted (median 19,881 vs 23,237)
# but there's a lot of overlap.
# Payments show a more obvious difference where people who defaulted paid less
# (median 1,616 vs 2,483) and at least a quarter of them paid nothing at all in September
# (their box goes all the way down to 0).
# The dots past the whiskers are just large values. They're not mistakes, so I've kept them.


###############################################################################
# 11. EDA: CORRELATION BETWEEN PREDICTORS
###############################################################################

# Checking if some predictors carry the same information.
# Correlated predictors make the regression coefficients less stable and
# harder to interpret, so this is important for the logistic regression.
round(cor(credit_train[, c("BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
                           "BILL_AMT4", "BILL_AMT5", "BILL_AMT6")]), 2)

round(cor(credit_train[, c("PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
                           "PAY_AMT4", "PAY_AMT5", "PAY_AMT6")]), 2)

round(cor(credit_train[, c("LIMIT_BAL", "AGE", "BILL_AMT1", "PAY_AMT1")]), 2)
# The bill amounts are strongly correlated with each other (0.80 to
# 0.95), which is not unusual because someone's balance doesn't really change much
# from one month to the next. The payments however, are way less correlated (0.13 to 0.30).
# Credit limit, age, bill and payment aren't strongly related (all under 0.3).
# The bill correlations could make their coefficients in the logistic
# regression unstable and hard to interpret, so I need to keep an eye on that.
#
# EDA SUMMARY
# - About 22% default, so accuracy has to be compared to the 78% baseline.
# - Repayment status (especially September) shows the biggest differences.
# - Credit limit and payment amount look useful, age not really.
# - Demographics only show small differences.
# - None of these separate people who default perfectly on their own, so I will
#   be fitting models with all the predictors together (starting with logistic regression).


###############################################################################
# 12. SAVE THE EDA PLOTS
###############################################################################

# Saving the plots into my figures folder so I can use them in the report.
ggsave("figures/pay0_by_default.png", pay0_plot, width = 7, height = 4.5)
ggsave("figures/limit_by_default.png", limit_plot, width = 6, height = 4.5)
ggsave("figures/age_by_default.png", age_plot, width = 6, height = 4.5)
ggsave("figures/payment_by_default.png", payment_plot, width = 6, height = 4.5)


###############################################################################
# 13. FULL LOGISTIC REGRESSION MODEL
###############################################################################

# Logistic regression is a GLM with a binomial response and a logit link:
# log(p / (1 - p)) = b0 + b1*x1 + ... + bk*xk
# where p is the probability of defaulting. It keeps the predicted
# probabilities between 0 and 1, which is what we want.
# The coefficients are found by maximum likelihood.
# default ~ . means use all 23 predictors (Training data only).
# It assumes the numerical predictors have a linear effect on the log-odds
# and that customers are independent of each other.
logistic_full <- glm(default ~ ., family = binomial, data = credit_train)

summary(logistic_full)
# The deviance drops from 25,271 (null model, no predictors) to 20,787 with
# all the predictors involved, so they definitely help. AIC is 20,867.
# Repayment status in September (PAY_0) has the biggest coefficients.
# Note with the bill amounts: none of them are significant on
# their own and their signs keep flipping (BILL_AMT1 negative, BILL_AMT2
# positive, BILL_AMT4 negative...).But, that's what we'd expect from the EDA,
# because they're so correlated (0.80 to 0.95). The model can't really tell
# which month's bill actually matters, so the individual estimates are unstable
# and have big errors compared to their size.


###############################################################################
# 14. MODEL SELECTION USING AIC
###############################################################################

# Use stepAIC() to see if a simpler model is better.
# AIC = -2*log-likelihood + 2*(number of parameters), (it rewards fit but
# penalises extra parameters). Lower AIC is better.
# direction = "both" lets it remove terms and add them back again.
library(MASS)

logistic_selected <- stepAIC(logistic_full, direction = "both")

summary(logistic_selected)
# stepAIC removed BILL_AMT1, BILL_AMT2, BILL_AMT4, BILL_AMT5, PAY_AMT3,
# PAY_AMT4 and PAY_2. AIC went from 20,867 to 20,856, so it's slightly simpler
# (deviance only went from 20,787 to 20,794).
# Only 2 of the 6 bill amounts are left. BILL_AMT3 is significant now even
# though it wasn't in the full model, which I think is because the other
# bills were all saying the same thing, so now it's just taken over for them.
# PAY_2 was possibly dropped because it's quite similar to PAY_0 and PAY_3.
# Also the p-values don't account for the stepwise selection,
# so they might be a bit smaller than they should be.


###############################################################################
# 15. ODDS RATIOS AND CONFIDENCE INTERVALS
###############################################################################

# Taking exp() of each coefficient gives the odds ratio. Tells you how
# much the odds of defaulting get multiplied by if that variable goes up by 1
# (or compared to the reference group for factors), with everything else the same.
# Above 1 = more likely to default, below 1 = less likely.
# For the confidence intervals I did estimate +/- 1.96 * standard error,
# then exp() of both ends so they're on the odds ratio scale too.
coefs <- summary(logistic_selected)$coefficients

odds_ratios <- data.frame(
  odds_ratio = exp(coefs[, "Estimate"]),
  lower_95 = exp(coefs[, "Estimate"] - 1.96 * coefs[, "Std. Error"]),
  upper_95 = exp(coefs[, "Estimate"] + 1.96 * coefs[, "Std. Error"]),
  p_value = coefs[, "Pr(>|z|)"]
)

round(odds_ratios, 4)

# Credit limit is in NT dollars so a 1 dollar change is basically nothing.
exp(100000 * coefs["LIMIT_BAL", "Estimate"])
# Same thing for the bill and payment amounts, but per NT$10,000 since
# the odds ratios above all just round to 1.
exp(10000 * coefs[c("BILL_AMT3", "BILL_AMT6", "PAY_AMT1",
                    "PAY_AMT2", "PAY_AMT5", "PAY_AMT6"), "Estimate"])
# Comparing customers with the same values for the other predictors
# (reference groups are male, graduate school, married and paid on time):
# - customers who were 2+ months late in September have around 4.99 times
#   the odds of defaulting of customers who paid on time (95% CI 4.31 to 5.78).
# - customers who were 1 month late in September have around 1.48 times
#   the odds (95% CI 1.30 to 1.69).
# - being late in the earlier months also increases the odds, but by less:
#   around 1.70 times for July (PAY_3), 1.29 for June and 1.44 for May.
#   The CI for April (PAY_6) goes down to 0.9994, so it's only just significant.
# - each extra NT$100,000 of credit limit is associated with around 18% lower odds.
# - each extra NT$10,000 paid in September is associated with around 12%
#   lower odds and in August around 9% lower odds.
# - a higher July bill (BILL_AMT3) is associated with slightly higher odds.
# - each extra year of age is associated with around 0.5% higher odds, which
#   is very small.
# - women have around 0.87 times the odds of men (95% CI 0.81 to 0.93) and
#   single customers have around 0.87 times the odds of married customers.
# - codes -2 and 0 in September have lower odds than paying on time (0.69 and
#   0.54). This matches the EDA, but the codes aren't explained so I can't really
#   say why.
# - Other/unknown education has around 0.31 times the odds, but this is the
#   small group from the EDA so I don't think this means much.
# University vs graduate school, high school vs graduate school and "other"
# marriage all have CIs that include 1, so they aren't significant.
# Odds ratios are found by taking exp(coefficient).
# These are changes in odds, not percentage point changes in probability.
# Note: they are only associations. E.g, the bank
# probably gives higher limits to customers it already thinks are safe.


###############################################################################
# 16. RESIDUAL CHECK WITH A HALF-NORMAL PLOT
###############################################################################

###############################################################################
# 16. RESIDUAL CHECK WITH A HALF-NORMAL PLOT
###############################################################################

# Use a half-normal plot with a simulation envelope to check the residuals
# of the selected logistic model.
# I set a seed so we can repeat the simulations.
library(hnp)

set.seed(1)
hnp(logistic_selected)
# Most of the points sit inside the simulated envelope.
# The top 20 points are above the envelope, so there are some
# customers the model doesn't fit well. These are probably customers who
# defaulted when the model gave them a low probability.
# Note: remember that this doesn't prove the model is correct or predicts well.
# Still need to investigate it using the test data.