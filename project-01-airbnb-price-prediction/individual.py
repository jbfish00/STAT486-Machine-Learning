import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error


# Read data
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

# Display information and descriptive statistics
print(train_df.info())
print(train_df.describe())

# Histogram of 'price'
sns.histplot(train_df['price'], kde=True)
plt.title('Price Distribution')
plt.show()

# Check for missing values
print(train_df.isnull().sum())


#####Actual Model

# Define numerical and categorical columns
numerical_cols = train_df.select_dtypes(include=['float64', 'int64']).columns.drop('price')
categorical_cols = train_df.select_dtypes(include=['object']).columns

# Preprocessing for numerical data
numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean', add_indicator=True)),
    ('scaler', StandardScaler())
])

# Preprocessing for categorical data
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent', fill_value='missing')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', dtype='int8'))
])

# Bundle preprocessing for numerical and categorical data
preprocessor = ColumnTransformer(transformers=[
    ('num', numerical_transformer, numerical_cols),
    ('cat', categorical_transformer, categorical_cols)
])

# Define model
model = Pipeline(steps=[('preprocessor', preprocessor),
                        ('model', LinearRegression())])

# Split the dataset
y = train_df['price'].astype('float32')
X = train_df.drop(['price'], axis=1)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model
model.fit(X_train, y_train)

# Evaluate the model
y_pred = model.predict(X_val)
mae = mean_absolute_error(y_val, y_pred)
print(f'MAE: {mae}')


# from sklearn.preprocessing import PolynomialFeatures

# # Example for a specific feature
# poly = PolynomialFeatures(degree=2, include_bias=False)
# X_poly_train = poly.fit_transform(X_train[['price']])  # Transforming a feature column from X_train
# X_poly_val = poly.transform(X_val[['price']])  # Transforming the same feature column from X_val

# y_pred = model.predict(X_poly_val)
# mae = mean_absolute_error(y_val, y_pred)
# print(f'MAE: {mae}')



# ###Decision Tree
# from sklearn.compose import ColumnTransformer
# from sklearn.preprocessing import OneHotEncoder

# # Assuming 'categorical_cols' is a list of your categorical columns
# # If you haven't defined it yet, you can do so by checking dtypes or manually specifying the column names
# categorical_cols = [col for col in X_train.columns if X_train[col].dtype == "object"]

# # Create the ColumnTransformer with OneHotEncoder for categorical variables
# preprocessor = ColumnTransformer(
#     transformers=[
#         ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
#     ], remainder='passthrough')  # 'remainder=passthrough' allows us to keep the other columns untouched

# # Apply the transformation to your training data
# X_train_transformed = preprocessor.fit_transform(X_train)

# # Train a simple decision tree regressor to estimate feature importance
# tree = DecisionTreeRegressor()
# tree.fit(X_train, y_train)

# # Select features based on importance
# selector = SelectFromModel(tree, prefit=True, threshold=-np.inf, max_features=5)  # Adjust max_features as needed
# X_train_selected = selector.transform(X_train)
# X_val_selected = selector.transform(X_val)

# # Get selected feature names
# selected_features = X_train.columns[selector.get_support()]
# print("Selected features for transformation:", selected_features)




test_df[numerical_cols] = test_df[numerical_cols].astype('float32')
test_df[categorical_cols] = test_df[categorical_cols].astype('category')

# Make predictions
min_price = train_df['price'].min()
price_predictions = model.predict(test_df)
price_predictions = np.maximum(price_predictions, min_price)

############# Create submission DataFrame
submission_df = pd.DataFrame({
    'Id': test_df['Id'],
    'price': price_predictions
})

# Ensure correct data types and format
submission_df['price'] = submission_df['price'].astype(float)

# Export to CSV
submission_df.to_csv('submission.csv', index=False)






# Assuming 'model' is your Pipeline with the final estimator being LinearRegression
# and 'X_train' is your training data before preprocessing

# Fit the model (this step should already be done in your provided code)
model.fit(X_train, y_train)

# Access the LinearRegression model from the pipeline
linear_model = model.named_steps['model']

# Get the model's coefficients
coefficients = linear_model.coef_

# For the features, we need to transform the feature names through the ColumnTransformer
# This part gets a bit tricky since we have to account for the OneHotEncoded features

# Get the preprocessor from the pipeline
preprocessor = model.named_steps['preprocessor']

# Transform feature names
feature_names_transformed = preprocessor.transformers_[0][2].tolist()  # Start with numerical columns

# Append one-hot encoded feature names
ohe_categories = preprocessor.named_transformers_['cat'].named_steps['onehot'].get_feature_names_out()
feature_names_transformed.extend(ohe_categories)

# Match coefficients with feature names
feature_coefficients = pd.DataFrame(zip(feature_names_transformed, coefficients), columns=['Feature', 'Coefficient'])

# Display the feature coefficients
print(feature_coefficients.sort_values(by='Coefficient', ascending=False))
