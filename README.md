# Amazon Fine Food Reviews: Rating and Sentiment Classification

A text classification project on Amazon food reviews. It predicts the 1 to 5 star rating of a review and, in a simpler setting, whether the review is positive or negative. It compares logistic regression and random forest with TF-IDF features, tunes both with grid search, and looks at which words drive the predictions.

## Data

The notebook reads a cleaned file named `review_cleaned.csv` (568,454 reviews, 12 columns) that is not included in this repository. The row count matches the public Amazon Fine Food Reviews dataset. The cleaned file adds two columns, `Cleaned_Text` (preprocessed review text) and `semantic_value` (positive or negative label).

Because the full dataset is large, the notebook works with a random 1% sample (5,684 reviews after dropping rows with missing values, `random_state=42`) and uses an 80/20 train and test split.

## Approach

1. **Exploration.** Distribution of sentiment labels, rating by sentiment, and average rating over time.
2. **Features.** Unigram counts, bigram counts, TF-IDF (up to 8,000 features with unigrams and bigrams for logistic regression, 5,000 for random forest), and a Word2Vec model.
3. **Models.** Logistic regression and random forest, each tuned with `GridSearchCV`.
   - Logistic regression: `C` in {0.001, 0.01, 0.1, 1, 3, 4, 5, 10}, penalty in {l1, l2}.
   - Random forest: `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, with 5 fold cross validation.
4. **Evaluation.** Accuracy, per class precision, recall and F1, and ROC curves (one per rating class, and one for the binary sentiment task).
5. **Interpretation.** Top 10 features by random forest importance.

## Results (5 class rating prediction, 1,137 test reviews)

| Model | Best parameters | Accuracy | Macro recall |
|---|---|---|---|
| Logistic regression | C = 4, L2 | 0.672 | 0.36 |
| Random forest | 200 trees, min_samples_split = 5 | 0.645 | 0.26 |
| Always predict 5 stars (baseline) | none | 0.621 | 0.20 |

The baseline is computed from the class counts in the test set (706 of 1,137 reviews are 5 stars).

Top words for the binary sentiment task include "disappoint", "great", "bad", "love", and "wast" (the stemmed form of "waste").

## What the results show

Accuracy alone is misleading here. 5 star reviews make up about 62% of the test set, so both models only modestly beat a model that always predicts 5 stars. The random forest predicts 5 stars for almost every review (recall 1.00 for class 5, and between 0.02 and 0.18 for the other classes), while logistic regression recovers somewhat more of the minority ratings. Both models do poorly on the middle ratings (2, 3, and 4 stars), which is expected, since these reviews mix positive and negative language.

## Limitations and next steps

- Only 1% of the data is used, so the test set is small (1,137 reviews) and the per class numbers are noisy.
- Models were selected by accuracy. With imbalanced classes, macro F1 or balanced accuracy would be a better selection metric.
- Class weights or resampling were not tried.
- The binary sentiment task (positive vs negative) should be evaluated with precision, recall and F1 on the full dataset.

## Running the notebook

The notebook was written in Google Colab and mounts Google Drive to read the data. To run it elsewhere, replace the Drive path with the location of `review_cleaned.csv`.

```
pip install -r requirements.txt
jupyter notebook notebooks/amazon_food_review_modeling.ipynb
```
