import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
import shap
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.base import TransformerMixin
import re




# Load the dataset
dataset_path = 'sms_spam_collection/SMSSpamCollection'
df = pd.read_csv(dataset_path, sep='\t', names=['label', 'message'])

# Load the stopwords
stopwords_path = 'stopwords.txt'
with open(stopwords_path, 'r') as file:
    sw = file.read().split()

# Split the dataset into training and testing sets
class TextPreprocessor(TransformerMixin):
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        # Ensure X is a pandas Series to use .apply() method.
        if not isinstance(X, pd.Series):
            X = pd.Series(X.flatten())
        
        # Convert to string, handle missing values, lowercase, and remove numbers
        X_processed = X.apply(lambda x: re.sub(r'\d+', '', str(x).lower()) if pd.notnull(x) else x)
        
        return X_processed


# Adjust your pipeline as before
pipeline = Pipeline([
    ('preprocessor', TextPreprocessor()),
    ('vectorizer', TfidfVectorizer(min_df=1, stop_words=sw, ngram_range=(1,5), max_features=500)),
    ('classifier', RandomForestClassifier(n_estimators=100, criterion="gini", max_depth=25, random_state=307)),
])


# Split dataset (assuming 'df' is defined as per your dataset)
X = df['message']
y = df['label'] == 'spam'

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=307)

pipeline.fit(X_train, y_train)

# Predict and compute F1 score on the test set
y_pred_test = pipeline.predict(X_test)
f1_score_test = f1_score(y_test, y_pred_test)

print("F1 Score for Testing Data:", f1_score_test)

# Compute SHAP values on the transformed (vectorized) training data.
# Since the pipeline includes a vectorizer, we need to access the transformed training data directly for SHAP analysis.
# The RandomForestClassifier can handle dense inputs, so we need to ensure we pass dense inputs for SHAP analysis.
X_transformed = pipeline.named_steps['vectorizer'].transform(pipeline.named_steps['preprocessor'].transform(X_train)).toarray()
background_index = np.random.choice(X_transformed.shape[0], 100, replace=False)  # Sample 100 indices
background_data = X_transformed[background_index]
# Ensure predict_proba can be called with the background data format
test_predictions = pipeline.predict_proba(background_data)


explainer = shap.TreeExplainer(pipeline.named_steps['classifier'])
sample_indices = np.random.choice(X_train.shape[0], size=1000, replace=False)  # Adjust size as needed
X_train_sample = X_transformed[sample_indices]

# Compute SHAP values on the sampled data
background_data = shap.sample(X_transformed, 100)  # Sample background data
kernel_explainer = shap.KernelExplainer(pipeline.named_steps['classifier'].predict_proba, background_data)
background_data_subset = shap.sample(X_transformed, 50)  # Further reduce if necessary
kernel_explainer = shap.KernelExplainer(pipeline.named_steps['classifier'].predict_proba, background_data_subset)
shap_values_kernel = kernel_explainer.shap_values(background_data_subset, nsamples=500)  # Adjust `nsamples` as needed
shap_values = explainer.shap_values(X_transformed)

# Since SHAP values[1] corresponds to the positive class ('spam'), we focus on that.
spam_shap_values = shap_values[1]

# Calculate the mean absolute SHAP value for each feature across all samples
mean_abs_shap_values = np.abs(spam_shap_values).mean(axis=0)

# Get feature names from the vectorizer step of the pipeline
feature_names = pipeline.named_steps['vectorizer'].get_feature_names_out()

# Pair feature names with their importance scores and sort
sorted_features = sorted(zip(feature_names, mean_abs_shap_values), key=lambda x: x[1], reverse=True)

# Print the top 5 predictive words for spam
print("Top 5 predictive words for spam:")
for feature, importance in sorted_features[:5]:
    print(f"{feature}: {importance}")







# Generate the SHAP beeswarm plot with an improved color scheme and added features
shap.summary_plot(
    shap_values, 
    X_train_tfidf.toarray(),
    feature_names=tfidf_vectorizer.get_feature_names_out(),
    plot_size=(50, 20)  # This is a (width, height) tuple that scales the size of the plot
)

# Customize the plot here
plt.title('Feature Importance Based on SHAP Values')  # Add a title to the plot
plt.xlabel('SHAP Value (Impact on Model Output)')     # Label for the x-axis
plt.ylabel('Features')                                # Label for the y-axis

# Finally, show the plot
plt.show()



# Step 1: Compute the average absolute SHAP values for each feature
mean_shap_values = np.abs(shap_values[1]).mean(axis=0)
feature_importance = pd.DataFrame(list(zip(tfidf_vectorizer.get_feature_names_out(), mean_shap_values)),
                                  columns=['feature', 'mean_shap_value'])
# Step 2: Sort the features based on the average SHAP values
top_features = feature_importance.sort_values(by='mean_shap_value', ascending=False).head(5)

# Now, compute SHAP values for the test data
test_shap_values = explainer.shap_values(X_test_tfidf.toarray())

# Identify indices of different types of predictions
true_positives = np.where((y_test == 1) & (y_test_pred == 1))[0]
true_negatives = np.where((y_test == 0) & (y_test_pred == 0))[0]
false_positives = np.where((y_test == 0) & (y_test_pred == 1))[0]
false_negatives = np.where((y_test == 1) & (y_test_pred == 0))[0]

# Generate waterfall plots for one example of each case
for idx in [true_positives[0], true_negatives[0], false_positives[0], false_negatives[0]]:
    shap.waterfall_plot(shap.Explanation(
        values=test_shap_values[1][idx],
        base_values=explainer.expected_value[1],
        data=X_test_tfidf.toarray()[idx],
        feature_names=tfidf_vectorizer.get_feature_names_out()
    ))

# True Positive: This plot would show which words increased the probability of the message being classified as spam, which should correspond to features with high SHAP values.
# True Negative: It would highlight words that contributed to the message being correctly classified as non-spam.
# False Positive: This plot would show words that misleadingly led to a non-spam message being classified as spam.
# False Negative: It would reveal words that were not strong enough signals to classify a spam message correctly.



