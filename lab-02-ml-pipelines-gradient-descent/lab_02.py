import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import PolynomialFeatures, StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import RandomizedSearchCV
from sklearn.feature_selection import SelectPercentile, f_regression
from sklearn.compose import ColumnTransformer
import time


###PART 1

# Loading the data from the provided URL
url = 'https://raw.githubusercontent.com/esnt/Data/main/OceanicFisheries/ocean_data.csv'
data = pd.read_csv(url)

numerical_columns = data.select_dtypes(include=['int64', 'float64']).columns.tolist()
data_numerical = data[numerical_columns]

# Define the target variable 'T_deg_C'
X = data_numerical.drop('T_degC', axis=1)
y = data_numerical['T_degC']

# Split the data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=307)

#####Part 2

pipe = Pipeline([
    ('impute', SimpleImputer(strategy='mean')),
    ('poly_features', PolynomialFeatures(degree=2, include_bias=False)),
    ('scaler', StandardScaler()),
    ('model', LinearRegression())
])

# Fit the pipeline on the training data
pipe.fit(X_train, y_train)

##part c
y_train_pred = pipe.predict(X_train)
train_mse = mean_squared_error(y_train, y_train_pred)

# (d) Report the test MSE
y_test_pred = pipe.predict(X_test)
test_mse = mean_squared_error(y_test, y_test_pred)

# (e) Compare test MSE to variance of y_test
y_test_variance = y_test.var()

train_mse, test_mse, y_test_variance


####Part 3

# Extract coefficients
betas = pipe.named_steps['model'].coef_

# Extract feature names from PolynomialFeatures
feature_names = pipe.named_steps['poly_features'].get_feature_names_out(input_features=X_train.columns)

# Combine coefficients with feature names
feature_importance = pd.DataFrame({'Feature': feature_names, 'Coefficient': betas})

# Sort by absolute value of coefficients
feature_importance['abs_Coefficient'] = feature_importance['Coefficient'].abs()
sorted_features = feature_importance.sort_values(by='abs_Coefficient', ascending=False)

# (a) Ordered features by magnitude of their coefficients
ordered_features = sorted_features[['Feature', 'Coefficient']]

# (b) & (c) Top 3 features with largest positive and negative coefficients
top_positive_features = ordered_features[ordered_features['Coefficient'] > 0].head(3)
top_negative_features = ordered_features[ordered_features['Coefficient'] < 0].head(3)

# (d) Estimated y-intercept of the fitted model
y_intercept = pipe.named_steps['model'].intercept_

ordered_features, top_positive_features, top_negative_features, y_intercept


### Part 4
# (a) Build the pipeline
pipeline = Pipeline([
    ('impute', SimpleImputer()),
    ('poly', PolynomialFeatures(include_bias=False)),
    ('knn', KNeighborsRegressor())
])

# (b) Set up GridSearchCV
params = {
    'impute__strategy': ('mean', 'median'),
    'poly__degree': (1, 2, 3),
    'knn__n_neighbors': range(5, 101, 5),
    'knn__weights': ('uniform', 'distance')
}

# Instantiate GridSearchCV
gs = GridSearchCV(pipeline, param_grid=params, scoring='neg_mean_squared_error', cv=10)

# Start the timer
start_time = time.time()

# Fit GridSearchCV
gs.fit(X_train, y_train)

# (d) Time taken
time_taken = time.time() - start_time

# (c) Best parameters and MSE
best_params = gs.best_params_
best_mse = -gs.best_score_

# (e) & (f) Predictions on test data and report test MSE
y_test_pred = gs.predict(X_test)
test_mse = mean_squared_error(y_test, y_test_pred)

best_params, best_mse, time_taken, test_mse

###PART 5
random_search = RandomizedSearchCV(pipeline, param_distributions=params, n_iter=100, scoring='neg_mean_squared_error', cv=10, random_state=307)

# Start the timer
start_time = time.time()

# Fit RandomizedSearchCV
random_search.fit(X_train, y_train)

# Time taken
time_taken_random = time.time() - start_time

# Best parameters and MSE
best_params_random = random_search.best_params_
best_mse_random = -random_search.best_score_

# Predictions on test data and report test MSE
y_test_pred_random = random_search.predict(X_test)
test_mse_random = mean_squared_error(y_test, y_test_pred_random)

best_params_random, best_mse_random, time_taken_random, test_mse_random


####PART 6
y = data['T_degC']
X = data.drop('T_degC', axis=1)

# Split the data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=307)

# Define numeric and categorical features
numeric_features = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_features = ['Wea', 'Cloud_Typ', 'Cloud_Amt', 'Visibility']

# Pipeline for numeric features
numeric_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='mean')),
    ('poly', PolynomialFeatures(degree=2, include_bias=False)),
    ('scaler', StandardScaler())
])

# Pipeline for categorical features
categorical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(sparse_output=False, handle_unknown='ignore')),
    ('select', SelectPercentile(f_regression, percentile=50))
])

# Combine pipelines with ColumnTransformer
preprocessor = ColumnTransformer([
    ('num', numeric_pipeline, numeric_features),
    ('cat', categorical_pipeline, categorical_features)
])

# Full pipeline with KNeighborsRegressor
full_pipeline = Pipeline([
    ('preprocess', preprocessor),
    ('knn', KNeighborsRegressor(n_neighbors=20, weights='distance'))
])

# Fit the pipeline to the training data
full_pipeline.fit(X_train, y_train)

# (b) Report training and test mse
y_train_pred = full_pipeline.predict(X_train)
y_test_pred = full_pipeline.predict(X_test)

train_mse = mean_squared_error(y_train, y_train_pred)
test_mse = mean_squared_error(y_test, y_test_pred)

# Output
train_mse, test_mse




##### PART 8

# Load the new data
url_new_data = 'https://raw.githubusercontent.com/esnt/Data/main/OceanicFisheries/ocean_data_newvalues.csv'
new_data = pd.read_csv(url_new_data)

# Apply the same preprocessing (Note: The model and full_pipeline should already be defined and fitted)
new_predictions = full_pipeline.predict(new_data)

# Save the predictions to a CSV file
np.savetxt('predictions.csv', new_predictions, delimiter=',', fmt='%f')



#############SECTION 2
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, PolynomialFeatures

# Load the data
url = 'https://raw.githubusercontent.com/esnt/Data/main/CleanData/icecreamcone2.csv'
df = pd.read_csv(url)

# Create X and y
X = df.drop(['logBV'], axis=1)
y = df['logBV']

# Standardize the features and add a column for the intercept
sc = StandardScaler()
poly = PolynomialFeatures(degree=1)
X = sc.fit_transform(X)
X = poly.fit_transform(X)

# Reshape the target vector
y = y.values.reshape(-1, 1)

# Normal equation estimates
normal_eq_betas = np.linalg.inv(X.T @ X) @ X.T @ y
