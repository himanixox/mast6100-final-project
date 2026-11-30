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