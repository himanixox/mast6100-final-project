###############################################################################
# MAST6100: MACHINE LEARNING AND DEEP LEARNING
# FINAL PROJECT: PREDICTING CREDIT CARD DEFAULT
###############################################################################

# PURPOSE
# I want to predict whether a credit card customer defaults on their next
# payment.
# How well can we predict whether a credit card customer will default on their
# next payment? Do a classification tree, a random forest or a neural network do
# better than logistic regression and LDA on the same test set?
# I used AUC to see how well the models ranked customers by default risk.
# I also checked how many defaults they caught and how many false positives
# they gave at the cutoffs.
# The outcome is default (0 = no default, 1 = default).
# First I checked the data and investigate it and then fit and compare a few
# classification models (logistic regression, LDA, trees and a neural network).
# I use the training set to fit and tune the models, then compare them on
# the test set at the end.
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
#
# SOFTWARE USED
# R 4.4.2 (2024-10-31 ucrt)
# ggplot2 4.0.3       - plots
# MASS 7.3.65         - stepAIC() and lda()
# hnp 1.2.7           - half-normal plot for the logistic model
# tree 1.0.45         - classification tree and pruning
# randomForest 4.7.1.2 - bagging and random forest
# keras3 1.5.1        - neural network
# reticulate 1.46.0   - lets keras use Python (Python 3.11)
# ROCR 1.0.12         - ROC curves and AUC
# Install these packages before running the script. Section 26 at the end
# shows the versions I used.


###############################################################################
# 1. IMPORT THE DATA
###############################################################################

# Read in the CSV (the first row has the column names).
# credit_raw is the original data and credit is the copy i'm working with.
credit_raw <- read.csv("data/credit_default.csv", header = TRUE)

credit <- credit_raw


###############################################################################
# 2. RENAME THE COLUMNS
###############################################################################

# The UCI file calls the columns ID, X1 to X23 and Y, which is really
# confusing to work with. I'm checking the order first before I rename them.
names(credit)

# Renaming them using the names from the UCI variable description.
# They need to be in the exact same order as the columns above.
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

# Missing values overall and then missing values for each column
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

# The most common codes in each month are -2, -1 and 0. Fewer than 160 people
# were four or more months late in any given month.
# One thing I noticed was how much the count for code 1 changed by month.
# There were 3,688 in September, 28 in August, 4 in July, 2 in June and
# none in May or April.
# It might be that the earlier months were recorded differently, so I'll need to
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
# Some of the bills are negative but that can happen if someone overpaid,
# so I've left them.
# For the bills and payments, the means are extremely larger than the medians,
# so only a few people have huge amounts.


###############################################################################
# 6. CHECK FOR REPEATED RECORDS
###############################################################################

# Checking if any customer ID appears more than once.
sum(duplicated(credit$ID))

# Checking for rows that are exactly the same after ID is removed.
# ID is the first column so -1 leaves it out.
sum(duplicated(credit[, -1]))

# No repeated IDs, but 35 rows are identical to another row apart from ID.
# However, it's easy for different people to have the same values (e.g. people
# with no bills and no payments), so I've kept them in.


###############################################################################
# 7. PREPARING THE VARIABLES
###############################################################################

# I dropped ID because it just identifies each record. It doesn't predict default.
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

# I treated the repayment status codes as categories. For September
# (PAY_0), I kept one month late as its own group and put delays of
# two months or more together.
credit$PAY_0 <- ifelse(credit$PAY_0 >= 2, 2, credit$PAY_0)

credit$PAY_0 <- factor(credit$PAY_0,
                       levels = c(-1, -2, 0, 1, 2),
                       labels = c("Paid on time", "Code -2", "Code 0",
                                  "1 month late", "2+ months late"))

# One-month delays were rare in the earlier months (PAY_2 to PAY_6),
# so I put all delays in one group called "Late".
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
# I checked the category counts before carrying out the split.
# After the split, I used the training set for EDA, fitting and tuning.
# I saved the test set for the final comparison.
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

# 24,000 training and 6,000 test customers. They both have 24 columns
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
# These only look at one variable at a time, so they don't take the other
# predictors into account.

# Accuracy if I just predicted "no default" for everyone in training
mean(credit_train$default == 0)
# Guessing "no default" for everyone gets 78.03% accuracy on the training set.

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
# The default rate was 19.34% for graduate school, 23.43% for university
# and 24.96% for high school. It was 6.75% in "Other/unknown", but that was
# a smaller group of 385 people and most of them had unexplained codes.
# Married customers had a default rate of 23.26%, single customers 20.83%
# and the "Other" group 23.41% (299 people).
#
# Repayment status showed the biggest differences. In September, the
# default rate was 13-17% for people who paid on time or had codes -2 or 0.
# It went up to 33.49% for one month late and 69.37% for two months or more.
# In August, 55.53% of people who were late defaulted, compared with 16-18%
# in the other groups.
# This means that repayment status is worth looking at in the models.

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

# The payment boxplots looked squashed, so I plotted log(1 + payment).
# Adding 1 means zero payments can go on the plot too.
payment_plot <- ggplot(credit_train) + theme_minimal() +
  geom_boxplot(aes(y = log(1 + PAY_AMT1),
                   x = factor(default, labels = c("No default", "Default")))) +
  labs(title = "September payment by default outcome",
       x = "Outcome", y = "log(1 + payment)")

payment_plot
# Median credit limit is NT$150,000 for people who didn't default and only
# NT$90,000 for people who did. So lower limits go with more defaults.
# Age doesn't really make a difference as the median is 34 for both groups and the
# boxes are nearly the same.
# The September bill is a bit lower for people who defaulted (median 19,881 vs 23,237)
# but there's a lot of overlap.
# Payments have a more obvious difference where people who defaulted paid less
# (median 1,616 vs 2,483) and at least a quarter of them paid nothing at all in September
# (their box goes all the way down to 0).
# Note: The dots past the whiskers are just large values.
#       The plot doesn't tell me if those values are errors, so I've kept them.


###############################################################################
# 11. EDA: CORRELATION BETWEEN PREDICTORS
###############################################################################

# Checking if some predictors share the same information.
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
# - Repayment status, especially in September, showed the clearest difference
#   in default rates.
# - Credit limit and payment amount looked useful too.
# - Age doesn't really look useful.
# - However, none of these separate people who default on their own, so I'll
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

# I fitted a binomial GLM with a logit link. If p is the chance of default,
# the model is log(p / (1 - p)) = b0 + b1*x1 + ... + bk*xk.
# The model estimates the coefficients by maximum likelihood.
# default ~ . uses all 23 predictors in the training set.
# The model assumes the log odds change linearly with each numerical predictor
# when the others are held fixed. It also assumes that customers' outcomes
# are independent given their predictors.
logistic_full <- glm(default ~ ., family = binomial, data = credit_train)

summary(logistic_full)
# The deviance fell from 25,271 with just an intercept to 20,787
# with all the predictors. The full model's AIC was 20,867.
# The bill coefficients have a mix of positive and negative signs,
# and none of them were individually significant at the 5% level in the full model.
# The strong correlations between the bills make the individual
# coefficients harder to interpret.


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
# stepAIC dropped BILL_AMT1, BILL_AMT2, BILL_AMT4, BILL_AMT5, PAY_AMT3,
# PAY_AMT4 and PAY_2. The AIC went down from 20,867 to 20,856, while
# the deviance slightly went up from 20,787 to 20,794.
# Only two of the six bills are left. BILL_AMT3 has a smaller p-value
# after the other bills were taken out. Since the bills are so closely
# related, I need to be careful. 
# The p-values also don't account for choosing the model on this data.


###############################################################################
# 15. ODDS RATIOS AND CONFIDENCE INTERVALS
###############################################################################

# I used exp() to turn the predictor coefficients into odds ratios.
# This tells me what happens to the odds of default for a one-unit increase,
# or for a category compared with its reference group, while still keeping the other
# predictors fixed. An odds ratio above 1 means higher odds.
# I worked out the approximate 95% intervals as estimate +/- 1.96 times
# the standard error and then used exp() on both ends.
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
#   The CI for April (PAY_6) goes down to 0.9994, so it just includes 1 and
#   isn't significant at the 5% level.
# - each extra NT$100,000 of credit limit is associated with around 18% lower odds.
# - each extra NT$10,000 paid in September is associated with around 12%
#   lower odds and in August around 9% lower odds.
# - a higher July bill (BILL_AMT3) is associated with slightly higher odds.
# - each extra year of age is associated with around 0.5% higher odds, which
#   is very small.
# - women have around 0.87 times the odds of men (95% CI 0.81 to 0.93) and
#   single customers have around 0.87 times the odds of married customers.
# - codes -2 and 0 in September have lower odds than paying on time (0.69 and
#   0.54). This matches the EDA, BUT the codes aren't explained so I can't really
#   say why.
# - Other/unknown education has around 0.31 times the odds, but this is the
#   small group from the EDA so I don't think this means much.
# University vs graduate school, high school vs graduate school and "other"
# marriage all have CIs that include 1, so they aren't significant.
# These figures compare odds. E.g, 18% lower odds for a higher
# credit limit doesn't necessarily mean that raising someone's limit would make them
# less likely to default.

# Saving the odds ratios so I can put them in the report.
write.csv(round(odds_ratios, 4), "results/odds_ratios.csv")


###############################################################################
# 16. RESIDUAL CHECK WITH A HALF-NORMAL PLOT
###############################################################################

# I used a half-normal plot to check the residuals from the selected model.
# I set a seed so I get the same simulated envelope each time.
library(hnp)

set.seed(1)
hnp(logistic_selected)
# Most of the points were inside the envelope.
# Some of the largest points are above the envelope, so there are some
# customers the model doesn't fit well. These are probably customers who
# defaulted when the model gave them a low probability.
# I'll use the test set later to check how well
# the model predicts for customers outside the training set.


###############################################################################
# 16b. CHECKING FOR INTERACTION AND NON-LINEAR EFFECTS
###############################################################################

# The model I chose only has main effects, so it assumes each predictor works
# the same way whatever the others are. It also assumes that age and 
# credit limit have a linear effect on the log odds.
# I check this by adding:
# - an interaction between September repayment status and credit limit to
#   see if being late matters more for people with lower limits.
# - squared terms for age and credit limit.
# - update() adds these terms to the model I have already chosen.
logistic_check <- update(logistic_selected,
                         . ~ . + PAY_0:LIMIT_BAL + I(AGE^2) + I(LIMIT_BAL^2))

summary(logistic_check)

# Compare the AIC of the two models (remember lower is better)
AIC(logistic_selected)
AIC(logistic_check)
# Adding the interaction and squared terms made the AIC fall from 20,856 to
# 20,755. The deviance also went down from 20,794 to 20,681, so the fit is
# better even after accounting for the 6 extra parameters.
# I(AGE^2) wasn't significant (p = 0.26), so didn't give evidence of a curved 
# relationship.
# I(LIMIT_BAL^2) was significant and positive. However, higher limit is still 
# linked with lower odds of default, but the decrease gets less as the limit goes up.
# The PAY_0:LIMIT_BAL interactions were significant too. 
# For customers who were more than two months late, the log odds ratio
# compared with paying on time was about 4 times those of customers who paid on time
# at a NT$50,000 limit and about 5.8 at NT$200,000.
# However, a con is that the odds ratios for PAY_0 and LIMIT_BAL would not depend
# each other, making the model's results harder to explain.


###############################################################################
# 17. LINEAR DISCRIMINANT ANALYSIS (LDA)
###############################################################################

# I wanted to see how LDA compared with logistic regression.
# Logistic regression estimates the chance of default directly.
# LDA starts by looking at how the predictors are distributed in each
# group and then uses Bayes' theorem to work out the chance of default.

# LDA assumes the predictors are jointly normally distributed within
# each group and that both groups have the same covariance matrix.
# That gives a linear decision boundary just like logistic regression,
# even though the two models are fitted differently. The normality
# assumption is a bit of a stretch here because some predictors are
# categories and the payment amounts are quite skewed.

# I fitted LDA on the training set using all 23 predictors.
library(MASS)
lda_fit <- lda(default ~ ., data = credit_train)

lda_fit
# The probabilities from before are about 0.78 for no default and 0.22 for default,
# which are just proportions in the training set.
#
# The group means show something similar to the EDA. Customers who
# defaulted had a lower average credit limit (NT$130,015 vs NT$178,453)
# and paid less on average in September (NT$3,385 vs NT$6,345).
# Around 33% of them were at least two months late in September,
# compared with about 4% of customers who didn't default.
#
# Being at least two months late in September adds about 2.10 to the
# LD1 score compared with paying on time, keeping the other predictors
# fixed. A higher credit limit moves the score down in this fit.
# The bill coefficients have a mix of positive and negative signs.
# The monthly bills are closely related, so I need to be careful when looking at
# one particular month.

# There are two groups, so LDA gives each customer one score (LD1).
plot(lda_fit)
# A lot of customers in both groups have scores around -1.
# The scores for people who defaulted are more spread out and more
# of them have positive scores. There's still a lot of overlap.

# predict() gives the estimated probability for each group and picks
# the group with the higher probability. Here, a default probability
# above 0.5 gives a prediction of default.
lda_train_pred <- predict(lda_fit, newdata = credit_train)

# Compare the predicted classes with what actually happened.
table(Predicted = lda_train_pred$class, Actual = credit_train$default)

mean(lda_train_pred$class == credit_train$default)
# Training accuracy was 82.12%, compared with 78.03% from guessing
# "no default" for everyone.
# LDA caught 1,974 of the 5,272 defaults (37.44% sensitivity), so it
# still missed 3,298. It correctly found 17,734 of the 18,728
# customers who didn't default (94.69% specificity).
# I'll use the test set later to see how well this holds up.


###############################################################################
# 18. CLASSIFICATION TREE
###############################################################################

# I copied the training data and made default a factor in the copy.
# This tells tree() and randomForest() to treat 0 and 1 as classes.
credit_train_f <- credit_train
credit_train_f$default <- factor(credit_train_f$default, levels = c(0, 1))

# The tree splits customers into two groups at a time, using one
# predictor for each split. This is recursive binary splitting.
# It chooses splits that reduce deviance, so the groups are less mixed.
# Each final group predicts whichever class is most common in it.
library(tree)

tree_fit <- tree(default ~ ., data = credit_train_f)

summary(tree_fit)
# The first tree had 4 terminal nodes and used PAY_0, PAY_2 and PAY_AMT2.
# It got 4,301 of the 24,000 training predictions wrong (17.92%).
# The three leaves on the left all predict 0. Those extra splits make
# the groups less mixed but they still give the same predicted class.

# pretty = 0 puts the full category names on the plot.
plot(tree_fit)
text(tree_fit, pretty = 0)

# I used cost-complexity pruning to try smaller versions of the tree.
# I used 10-fold cross-validation on the training set to see how far
# to prune it. With prune.misclass, dev counts the wrong predictions
# across the folds. Size is the number of terminal nodes.
set.seed(1)
tree_cv <- cv.tree(tree_fit, FUN = prune.misclass)

tree_cv
# The trees with 4 and 2 leaves both made 4,301 CV errors.
# The tree with just one leaf made 5,272.

plot(tree_cv$size, tree_cv$dev, type = "b",
     xlab = "Number of terminal nodes", ylab = "CV errors")

# I went with 2 leaves because it did just as well as 4 leaves on CV error.
tree_pruned <- prune.misclass(tree_fit, best = 2)

summary(tree_pruned)
# The training error stayed at 17.92%. The pruned tree only uses PAY_0.

plot(tree_pruned)
text(tree_pruned, pretty = 0)
# The rule is to predict default if the customer was at least two
# months late in September. Everyone else is predicted as no default.
# About 69% of the customers in that late group did default, which
# matches what I saw in the EDA. It's easy to explain, but it
# only found around a third of the actual defaults in the training set.


###############################################################################
# 19. BAGGING AND RANDOM FOREST
###############################################################################

# One tree can change quite a bit if the training data changes.
# Bagging fits lots of trees on bootstrap samples and takes a majority
# vote. Combining the trees makes the predictions less variable.
#
# With bagging, all 23 predictors can be considered at each split.
# In a random forest, each split gets a fresh random set of predictors
# to choose from. That makes the trees less similar to each other.
# I went with mtry = 5 because it's close to the square root of 23.
#
# I compared the two using out-of-bag (OOB) error. Each bootstrap
# sample leaves out roughly a third of the training customers.
# For each customer, I only count votes from the trees that left them
# out. The OOB error tells me how often those votes get the class wrong.
library(randomForest)

set.seed(1)
bag_fit <- randomForest(default ~ ., data = credit_train_f,
                        mtry = 23, importance = TRUE)

bag_fit

set.seed(1)
rf_fit <- randomForest(default ~ ., data = credit_train_f,
                       mtry = 5, importance = TRUE)

rf_fit
# Bagging had an OOB error of 18.40% and the random forest had 18.16%.
# I went with the forest because its error was lower although the gap
# was only 0.24 percentage points.
# Both models got about 6% of the non-defaults wrong, but missed around
# 63% of the defaults.

# MeanDecreaseAccuracy shows how much OOB accuracy changes when R
# shuffles one predictor at a time. R averages the changes across
# the trees and scales them by default.
# MeanDecreaseGini adds up how much the splits on a predictor reduce
# Gini impurity in each tree, then averages that across the trees.
importance(rf_fit)

varImpPlot(rf_fit, main = "Random forest variable importance")
# September repayment status (PAY_0) came out highest on both.
# When R shuffled the predictors, multiple bill amounts and earlier
# repayment months ranked quite high. Sex, education and marital
# status were the lowest on that same measure.
# Age ranked quite high on the Gini measure, even though the age
# boxplots looked similar for both groups.


###############################################################################
# 20. NEURAL NETWORK: PREPARING THE DATA
###############################################################################

# I used Python 3.11 for my Keras setup. These lines go before
# Keras starts Python.
Sys.setenv(RETICULATE_PYTHON = "managed")
reticulate::py_require(python_version = "3.11")
library(keras3)

# I used model.matrix() to turn the categories into
# dummy columns of 0s and 1s. The -1 leaves out the intercept.
x_nn <- model.matrix(default ~ . - 1, data = credit_train)
y_nn <- credit_train$default

# I held back 20% of the training data to see how the network
# was doing after each epoch.
set.seed(1)
nn_val_rows <- sample(1:nrow(credit_train),
                      size = floor(0.2 * nrow(credit_train)))

# Some of the amounts are in the hundreds of thousands, while the
# dummy columns are just 0 or 1. I used scale() to make sure they were on a
# similar scale, using only the rows I was going to fit the network on.
x_train_nn <- scale(x_nn[-nn_val_rows, ])
y_train_nn <- y_nn[-nn_val_rows]

# scale() saves the means and standard deviations used.
# I took them out with attr() so I could use them again below.
nn_centres <- attr(x_train_nn, "scaled:center")
nn_scales <- attr(x_train_nn, "scaled:scale")

# I used the same means and standard deviations for validation and testing.
x_val_nn <- scale(x_nn[nn_val_rows, ],
                  center = nn_centres, scale = nn_scales)
y_val_nn <- y_nn[nn_val_rows]

x_test_nn <- model.matrix(default ~ . - 1, data = credit_test)
x_test_nn <- scale(x_test_nn, center = nn_centres, scale = nn_scales)
y_test_nn <- credit_test$default

dim(x_train_nn)
dim(x_val_nn)
dim(x_test_nn)


###############################################################################
# 21. NEURAL NETWORK: BUILDING THE MODEL
###############################################################################

# I used two hidden layers with 32 and 16 units. Each unit takes a
# weighted sum of its inputs, adds a bias and applies ReLU, max(0, z).
# ReLU lets the network fit non-linear patterns.
# Dropout sets around 30% of the outputs from each hidden layer to zero
# at random during training. This is supposed to help with overfitting.
#
# The last layer has one unit. It uses sigmoid, 1 / (1 + exp(-z))
# to give a probability of default. With no hidden layers, the model
# would have the same form as logistic regression.

# I set the seed in R and Python to make the fit easier to reproduce.
set_random_seed(1)

nn_model <- keras_model_sequential(input_shape = ncol(x_train_nn)) %>%
  layer_dense(units = 32, activation = "relu") %>%
  layer_dropout(rate = 0.3) %>%
  layer_dense(units = 16, activation = "relu") %>%
  layer_dropout(rate = 0.3) %>%
  layer_dense(units = 1, activation = "sigmoid")

summary(nn_model)
# There are 1,857 weights and biases in total.
# The first layer has (40 + 1) x 32 = 1,312, the second has
# (32 + 1) x 16 = 528, and the output layer has 16 + 1 = 17.
# My logistic model had 31 coefficients. I could turn those
# into odds ratios, BUT it's harder to explain what one weight is
# doing when it works with weights across multiple layers.

# I used binary cross-entropy because default is either 0 or 1.
# Minimising this loss is the same as maximising the Bernoulli likelihood.
# Back-propagation works out the gradients. RMSprop uses them to update
# the weights and biases.
nn_model %>% compile(
  loss = "binary_crossentropy",
  optimizer = optimizer_rmsprop(),
  metrics = c("accuracy")
)


###############################################################################
# 22. NEURAL NETWORK: FITTING
###############################################################################

# I used 30 epochs and batches of 128.
# One epoch is one pass through the rows used to fit the network.
# I checked the loss and accuracy on the validation rows after each pass.
history <- nn_model %>% fit(
  x_train_nn, y_train_nn,
  epochs = 30,
  batch_size = 128,
  validation_data = list(x_val_nn, y_val_nn)
)

plot(history)
# Validation loss dropped from 0.452 to 0.423. It dropped the most in
# the first 10 epochs, then it started levelling off.
# There's no clear increase in validation loss over the 30 epochs.
#
# By the last epoch, validation accuracy was 82.52% and training
# accuracy was 81.78%. Dropout might be the reason as to why training accuracy
# was a bit lower because it's on during training and off during validation.
# There's no clear rise in validation loss over the 30 epochs, so it
# doesn't look like it was overfitting. 30 epochs looks like enough.


###############################################################################
# 23. TEST SET PREDICTIONS
###############################################################################

# I used the same 6,000 test customers for all the models.
test_actual <- credit_test$default

# For logistic regression, type = "response" gives the default probabilities.
logistic_prob <- predict(logistic_selected, newdata = credit_test,
                         type = "response")

# For LDA, I took the posterior probability for group 1 (default).
lda_prob <- predict(lda_fit, newdata = credit_test)$posterior[, "1"]

# The tree uses the default rate in the leaf each customer ends up in.
tree_prob <- predict(tree_pruned, newdata = credit_test,
                     type = "vector")[, "1"]

# The forest score is the proportion of trees that vote for default.
rf_prob <- predict(rf_fit, newdata = credit_test, type = "prob")[, "1"]

# The network gives a sigmoid output for each row of the scaled test matrix.
nn_prob <- as.numeric(predict(nn_model, x_test_nn))

# For the baseline, I gave everyone the default rate from the training set.
threshold_low <- mean(credit_train$default)
baseline_prob <- rep(threshold_low, length(test_actual))


###############################################################################
# 24. COMPARISON TABLE
###############################################################################

library(ROCR)

# Sensitivity is the proportion of actual defaults I caught.
# Specificity is the proportion of customers who didn't default
# that I correctly classified as no default.
test_results <- function(prob, threshold) {
  pred <- ifelse(prob >= threshold, 1, 0)
  
  results_table <- table(
    Predicted = factor(pred, levels = c(0, 1)),
    Actual = factor(test_actual, levels = c(0, 1))
  )
  
  defaults_caught <- results_table["1", "1"]
  defaults_missed <- results_table["0", "1"]
  false_alarms <- results_table["1", "0"]
  
  accuracy <- mean(pred == test_actual)
  sensitivity <- defaults_caught / sum(results_table[, "1"])
  specificity <- results_table["0", "0"] / sum(results_table[, "0"])
  
  # AUC uses the scores before applying a cutoff, so it stays the same
  # in both tables.
  auc_result <- performance(prediction(prob, test_actual), "auc")
  auc <- attributes(auc_result)$y.values[[1]]
  
  c(Accuracy = accuracy, Sensitivity = sensitivity,
    Specificity = specificity, AUC = auc,
    Defaults_caught = defaults_caught, Defaults_missed = defaults_missed,
    False_alarms = false_alarms)
}

# At 0.5, the baseline predicts no default for everyone.
comparison_05 <- rbind(
  "Logistic regression" = test_results(logistic_prob, 0.5),
  "LDA" = test_results(lda_prob, 0.5),
  "Classification tree" = test_results(tree_prob, 0.5),
  "Random forest" = test_results(rf_prob, 0.5),
  "Neural network" = test_results(nn_prob, 0.5),
  "Baseline (no default)" = test_results(baseline_prob, 0.5)
)

round(comparison_05, 4)
# At 0.5, all five models got about 81.5% to 81.9% right. Compared
# with 77.27% from predicting no default for everyone.
# They still missed most of the defaults. Out of 1,364, the models
# caught around 440 to 510. They were definitely better at picking out
# customers who DIDN'T default, with specificity around 95% to 96%.
#
# The neural network had the highest AUC (0.7679), then logistic
# regression (0.7615), LDA (0.7605) and the random forest (0.7591).
# The gap between the network and logistic regression was only 0.0064
# on this split.
# The tree had a lower AUC (0.6406). Using only two leaves, it can only
# give customers one out of the two scores.

# I also tried a lower cutoff of around 0.22 (the training default rate).
# I wanted to see how many more defaults each model picked up
# and how many extra false positives that would mean.
comparison_low <- rbind(
  "Logistic regression" = test_results(logistic_prob, threshold_low),
  "LDA" = test_results(lda_prob, threshold_low),
  "Classification tree" = test_results(tree_prob, threshold_low),
  "Random forest" = test_results(rf_prob, threshold_low),
  "Neural network" = test_results(nn_prob, threshold_low)
)

round(comparison_low, 4)
# At the lower cutoff, logistic regression caught 775 defaults instead
# of 476. It also gave 788 false positives instead of 207.
# The random forest caught the most defaults (890), but it also had the
# most false positives (1,295).
#
# Accuracy fell for the other four models because the extra false
# positives outweighed the extra defaults they caught. The tree gave the
# same predictions at both cutoffs. Its two scores are around 0.16 and
# 0.69.
# So, both cutoffs put the same customers in each class.
#
# Which cutoff I'd choose depends on how costly it is to miss a default
# or wrongly flag someone. Because I don't have those costs in this dataset, I
# can't say for sure.

# Checking if the logistic model with the interaction and squared
# terms (section 16b) predicts better on the test set:
logistic_check_prob <- predict(logistic_check, newdata = credit_test,
                               type = "response")

round(test_results(logistic_check_prob, 0.5), 4)
round(test_results(logistic_check_prob, threshold_low), 4)
# The model with the interaction and squared terms had a test AUC of 0.7654,
# compared with 0.7615 for my main effects model and 0.7679 for the neural network.
# At 0.5 cutoff it caught 486 defaults (vs 476) with 212 false positives (vs 207)
# and at 0.22 cutoff it caught 805 (vs 775) with 855 false positives (vs 788).
# It predicted only a little bit better (the difference is still small).
# I've kept the main effects model in the comparison tables because its 
# odds ratios are easier to explain.

write.csv(round(comparison_05, 4), "results/test_comparison_0.5.csv")
write.csv(round(comparison_low, 4), "results/test_comparison_0.22.csv")


###############################################################################
# 25. ROC CURVES
###############################################################################

# I plotted the true positive rate against the false positive rate
# as the cutoff changes.
rocplot <- function(prob, actual, ...) {
  pred <- prediction(prob, actual)
  roc <- performance(pred, "tpr", "fpr")
  plot(roc, ...)
}

roc_col <- c("grey25", "steelblue4", "grey50", "darkolivegreen4", "sienna4")
roc_lty <- c(1, 2, 3, 4, 5)

rocplot(logistic_prob, test_actual, col = roc_col[1], lty = roc_lty[1],
        lwd = 2, main = "ROC curves on the test set",
        xlab = "False positive rate (1 - specificity)",
        ylab = "True positive rate (sensitivity)")

rocplot(lda_prob, test_actual, col = roc_col[2], lty = roc_lty[2],
        lwd = 2, add = TRUE)
rocplot(tree_prob, test_actual, col = roc_col[3], lty = roc_lty[3],
        lwd = 2, add = TRUE)
rocplot(rf_prob, test_actual, col = roc_col[4], lty = roc_lty[4],
        lwd = 2, add = TRUE)
rocplot(nn_prob, test_actual, col = roc_col[5], lty = roc_lty[5],
        lwd = 2, add = TRUE)

abline(a = 0, b = 1, lty = 2, col = "grey75")

legend("bottomright",
       legend = c("Logistic regression", "LDA", "Classification tree",
                  "Random forest", "Neural network"),
       col = roc_col, lty = roc_lty, lwd = 2, bty = "n")
# The curves for logistic regression, LDA, the forest and the network
# stay close together for most of the plot. The tree's curve has one
# corner because there are only two possible scores.
#
# CONCLUSION
# The neural network had the highest test AUC (0.7679). Logistic
# regression was pretty close (0.7615) and LDA and the random forest
# weren't too far off. The tree with two leaves came last (0.6406).
#
# At 0.5, logistic regression caught 476 defaults and gave 207 false
# positives. The neural network caught 450 and gave 179 false positives.
# All five models still missed most of the defaults at that cutoff.
# At around 0.22, the network caught more defaults than logistic
# regression (833 vs 775) and it gave more false positives aswell
# (983 vs 788).
#
# I think the more flexible models didn't make much of a difference overall,
# so I'd stick with logistic regression. Its AUC
# was close to the neuralnetwork's and I can use odds ratios and confidence
# intervals to explain how the predictors relate to default.
#
# September repayment status was the only split in the pruned tree
# and came out top in the random forest's importance plot. I only used one train/test
# split, so the models might rank differently on another split.


###############################################################################
# 26. SOFTWARE INFO
###############################################################################

# The R and package versions I used.
R.version.string

packageVersion("ggplot2")
packageVersion("MASS")
packageVersion("hnp")
packageVersion("tree")
packageVersion("randomForest")
packageVersion("keras3")
packageVersion("reticulate")
packageVersion("ROCR")

# Python version used by keras
reticulate::py_config()$version