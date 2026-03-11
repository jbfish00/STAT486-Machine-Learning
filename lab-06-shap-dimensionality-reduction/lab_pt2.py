from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import time
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
import umap
import matplotlib.pyplot as plt
import numpy as np



# Load data
X, y = fetch_openml(data_id=40996, return_X_y=True, as_frame=False, parser='auto')

# Preprocess data
X = X / 255.0
mean = X.mean(axis=0)
X = (X - mean)
X_train, X_test = X[:50000], X[50000:]
y_train, y_test = y[:50000], y[50000:]

# Train Random Forest classifier
rf_clf = RandomForestClassifier()  # Using default hyperparameters

# Record the time taken to fit the Random Forest
start_time = time.time()
rf_clf.fit(X_train, y_train)
end_time = time.time()

# Compute time taken to fit the model
training_time = end_time - start_time

# Predict on test data
y_pred = rf_clf.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Training time: {:.2f} seconds".format(training_time))
print("Test accuracy: {:.2f}%".format(accuracy * 100))




# Assuming X_train, X_test, y_train, y_test have already been defined as per previous steps.

# Step 1: Perform PCA to reduce to 2 dimensions
pca = PCA(n_components=2)
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

# Step 2: Plot the 2D projection
plt.figure(figsize=(10, 8))
scatter = plt.scatter(X_train_pca[:, 0], X_train_pca[:, 1], c=y_train, cmap='viridis', alpha=0.5)
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.title('2D PCA of Fashion MNIST')
plt.legend(handles=scatter.legend_elements()[0], labels=target_map.values())
plt.show()

# Step 3: Determine variance captured by the first two principal components
explained_variance = pca.explained_variance_ratio_.sum()
print(f"Total Variance captured by first two components: {explained_variance:.2%}")

# Step 4: Evaluate label separation in 2D space is subjective, do this visually from the plot

# Step 5: Calculate number of PCs needed to capture 85% of the variance
pca_85 = PCA(n_components=0.85)
pca_85.fit(X_train)
n_components_85 = pca_85.n_components_
print(f"Number of principal components to capture 85% of variance: {n_components_85}")

# Step 6: Train Random Forest using the reduced data
pca_rf_clf = RandomForestClassifier()
start_time = time.time()
pca_rf_clf.fit(pca_85.transform(X_train), y_train)
end_time = time.time()

# Step 7: Measure training time and report accuracy on test data
pca_training_time = end_time - start_time
y_pred_pca = pca_rf_clf.predict(pca_85.transform(X_test))
pca_accuracy = accuracy_score(y_test, y_pred_pca)

print(f"PCA-based Random Forest Training Time: {pca_training_time:.2f} seconds")
print(f"PCA-based Random Forest Test Accuracy: {pca_accuracy:.2%}")

# Step 8: Compare to full-data Random Forest model
# Assuming rf_clf, training_time and accuracy have been calculated from part A
print(f"Full-data Random Forest Training Time: {training_time:.2f} seconds")
print(f"Full-data Random Forest Test Accuracy: {accuracy:.2%}")




### PART C tsne

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.manifold import TSNE  # Import TSNE

# Load Fashion MNIST data
X, y = fetch_openml('Fashion-MNIST', version=1, return_X_y=True, as_frame=False)

# Preprocess the data: scale and split
X = X / 255.0
X_train, X_test = X[:50000], X[50000:]
y_train, y_test = y[:50000], y[50000:]

# Convert labels from strings to integers
y_train_int = y_train.astype(int)
y_test_int = y_test.astype(int)

# Define the mapping from category numbers to names
target_map = {
    0: 'T-shirt/top', 1: 'Trouser', 2: 'Pullover', 3: 'Dress', 4: 'Coat',
    5: 'Sandal', 6: 'Shirt', 7: 'Sneaker', 8: 'Bag', 9: 'Ankle boot'
}

# Apply t-SNE with perplexity=50
tsne_reducer = TSNE(n_components=2, perplexity=50, random_state=42)  # Use TSNE instead of UMAP
embeddings_tsne = tsne_reducer.fit_transform(X_train)

# Plotting
plt.figure(figsize=(10, 8))
scatter = plt.scatter(embeddings_tsne[:, 0], embeddings_tsne[:, 1], c=y_train_int, cmap='Spectral', s=1)
plt.colorbar(scatter, ticks=range(10))
plt.clim(-0.5, 9.5)  # Ensure that color bar labels match your class labels
plt.title('2D t-SNE Projection of the Fashion MNIST Dataset')
plt.xlabel('t-SNE Dimension 1')
plt.ylabel('t-SNE Dimension 2')
plt.grid(True)
plt.show()


tsne_reducer = TSNE(n_components=2, perplexity=30, random_state=42)  # Use TSNE instead of UMAP
embeddings_tsne = tsne_reducer.fit_transform(X_train)

# Plotting
plt.figure(figsize=(10, 8))
scatter = plt.scatter(embeddings_tsne[:, 0], embeddings_tsne[:, 1], c=y_train_int, cmap='Spectral', s=1)
plt.colorbar(scatter, ticks=range(10))
plt.clim(-0.5, 9.5)  # Ensure that color bar labels match your class labels
plt.title('2D t-SNE Projection of the Fashion MNIST Dataset')
plt.xlabel('t-SNE Dimension 1')
plt.ylabel('t-SNE Dimension 2')
plt.grid(True)
plt.show()

tsne_reducer = TSNE(n_components=2, perplexity=5, random_state=42)  # Use TSNE instead of UMAP
embeddings_tsne = tsne_reducer.fit_transform(X_train)

# Plotting
plt.figure(figsize=(10, 8))
scatter = plt.scatter(embeddings_tsne[:, 0], embeddings_tsne[:, 1], c=y_train_int, cmap='Spectral', s=1)
plt.colorbar(scatter, ticks=range(10))
plt.clim(-0.5, 9.5)  # Ensure that color bar labels match your class labels
plt.title('2D t-SNE Projection of the Fashion MNIST Dataset')
plt.xlabel('t-SNE Dimension 1')
plt.ylabel('t-SNE Dimension 2')
plt.grid(True)
plt.show()


### UMAP


import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
import umap.umap_ as umap  # Correctly import UMAP

# Load Fashion MNIST data
X, y = fetch_openml('Fashion-MNIST', version=1, return_X_y=True, as_frame=False)

# Preprocess the data: scale and split
X = X / 255.0
X_train, X_test = X[:50000], X[50000:]
y_train, y_test = y[:50000], y[50000:]

# Convert labels from strings to integers
y_train_int = y_train.astype(int)
y_test_int = y_test.astype(int)

# Define the mapping from category numbers to names
target_map = {
    0: 'T-shirt/top', 1: 'Trouser', 2: 'Pullover', 3: 'Dress', 4: 'Coat',
    5: 'Sandal', 6: 'Shirt', 7: 'Sneaker', 8: 'Bag', 9: 'Ankle boot'
}

# Apply UMAP with n_neighbors=50
umap_reducer = umap.UMAP(n_neighbors=50, n_components=2, random_state=42)  # Correct usage
embeddings = umap_reducer.fit_transform(X_train)

# Plotting
plt.figure(figsize=(10, 8))
scatter = plt.scatter(embeddings[:, 0], embeddings[:, 1], c=y_train_int, cmap='Spectral', s=1)
plt.colorbar(scatter, ticks=range(10))
plt.clim(-0.5, 9.5)  # Ensure that color bar labels match your class labels
plt.title('2D UMAP Projection of the Fashion MNIST Dataset')
plt.xlabel('UMAP Dimension 1')
plt.ylabel('UMAP Dimension 2')
plt.grid(True)
plt.show()

umap_reducer = umap.UMAP(n_neighbors=75, n_components=2, random_state=42)  # Correct usage
embeddings = umap_reducer.fit_transform(X_train)

# Plotting
plt.figure(figsize=(10, 8))
scatter = plt.scatter(embeddings[:, 0], embeddings[:, 1], c=y_train_int, cmap='Spectral', s=1)
plt.colorbar(scatter, ticks=range(10))
plt.clim(-0.5, 9.5)  # Ensure that color bar labels match your class labels
plt.title('2D UMAP Projection of the Fashion MNIST Dataset')
plt.xlabel('UMAP Dimension 1')
plt.ylabel('UMAP Dimension 2')
plt.grid(True)
plt.show()



umap_reducer = umap.UMAP(n_neighbors=10, n_components=2, random_state=42)  # Correct usage
embeddings = umap_reducer.fit_transform(X_train)

# Plotting
plt.figure(figsize=(10, 8))
scatter = plt.scatter(embeddings[:, 0], embeddings[:, 1], c=y_train_int, cmap='Spectral', s=1)
plt.colorbar(scatter, ticks=range(10))
plt.clim(-0.5, 9.5)  # Ensure that color bar labels match your class labels
plt.title('2D UMAP Projection of the Fashion MNIST Dataset')
plt.xlabel('UMAP Dimension 1')
plt.ylabel('UMAP Dimension 2')
plt.grid(True)
plt.show()


