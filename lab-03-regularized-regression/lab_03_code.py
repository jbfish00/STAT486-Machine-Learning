import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import RidgeCV, LassoCV
from sklearn.metrics import mean_squared_error
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder


### SETUP
url = 'https://raw.githubusercontent.com/esnt/Data/main/OceanicFisheries/ocean_data.csv'
data = pd.read_csv(url)

X = data.drop('T_degC', axis=1)
y = data['T_degC']

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=307)

numeric_features = X_train.select_dtypes(include=['int64', 'float64']).columns
categorical_features = X_train.select_dtypes(include=['object']).columns

# Define preprocessing for numeric and categorical columns
preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='mean')),
            ('poly', PolynomialFeatures(degree=2, include_bias=False)),
            ('scaler', StandardScaler())
        ]), numeric_features),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ]), categorical_features)
    ]
)

#### Part 2 Ridge
pipe = Pipeline([
    ('preprocessor', preprocessor),
    ('ridgecv', RidgeCV(alphas=np.logspace(-6, 6, 30), cv=10, scoring='neg_mean_squared_error'))
])

# Fit the pipeline to the training data
pipe.fit(X_train, y_train)

# Extract the optimal alpha value
optimal_alpha = pipe.named_steps['ridgecv'].alpha_
print(f"Optimal alpha: {optimal_alpha}")

# Predict on the test set and calculate MSE
y_pred = pipe.predict(X_test)
test_mse = mean_squared_error(y_test, y_pred)
print(f"Test MSE: {test_mse}")

# Extract the RidgeCV model coefficients
ridge_coefs = pipe.named_steps['ridgecv'].coef_

# Find the maximum coefficient by magnitude (excluding the intercept)
max_coef = np.max(np.abs(ridge_coefs))
print(f"Largest coefficient by magnitude (excluding the intercept): {max_coef}")

# Count coefficients exactly equal to 0 (Ridge typically doesn't produce exact zeros)
zero_coefs = np.sum(ridge_coefs == 0)
print(f"Number of coefficients exactly equal to 0: {zero_coefs}")



#####PART 3 Lasso
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('lassocv', LassoCV(cv=10, random_state=307))  # Use default alphas
])

# Fit the pipeline to the training data
pipeline.fit(X_train, y_train)

# Extract the optimal alpha value
optimal_alpha = pipeline.named_steps['lassocv'].alpha_
print(f"Optimal alpha: {optimal_alpha}")

# Predict on the test set and calculate MSE
y_pred = pipeline.predict(X_test)
test_mse = mean_squared_error(y_test, y_pred)
print(f"Test MSE: {test_mse}")

# Extract the LassoCV model coefficients
lasso_coefs = pipeline.named_steps['lassocv'].coef_

# Find the maximum coefficient by magnitude (excluding the intercept)
max_coef = np.max(np.abs(lasso_coefs))
print(f"Largest coefficient by magnitude (excluding the intercept): {max_coef}")

# Count coefficients exactly equal to 0
zero_coefs = np.sum(lasso_coefs == 0)
print(f"Number of coefficients exactly equal to 0: {zero_coefs}")
