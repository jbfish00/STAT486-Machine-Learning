import pandas as pd
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Input, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.applications import VGG16
from tensorflow.keras.optimizers import Adam
import os
import zipfile
import matplotlib.pyplot as plt
import numpy as np


zip_path = r"C:\Users\jbren\Documents\STAT\STAT_486\Proj2\stat-486-image-classification.zip"
extract_to = r"C:\Users\jbren\Documents\STAT\STAT_486\Proj2\extracted_images"
images_dir = r"C:\Users\jbren\Documents\STAT\STAT_486\Proj2\extracted_images\training\training"

# Make sure the target directory exists
os.makedirs(extract_to, exist_ok=True)

# Extract the zip file
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_to)


labels = pd.read_csv("C:/Users/jbren/Documents/STAT/STAT_486/Proj2/extracted_images/training_labels.csv")

# add the directory to the filename
labels['ID'] = labels['ID'].apply(lambda x: os.path.join(images_dir, x))



# Initialize the ImageDataGenerator
# You can change the size of the validation split (0.25 is 25% of data used as validation set)
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.25,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)


train_generator = datagen.flow_from_dataframe(
    dataframe=labels,
    directory=None,  # No need since paths are absolute
    x_col='ID',
    y_col='target',
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

validation_generator = datagen.flow_from_dataframe(
    dataframe=labels,
    directory=None,  # No need since paths are absolute
    x_col='ID',
    y_col='target',
    target_size=(224, 224),
    batch_size=20,
    class_mode='categorical',
    subset='validation'
)



####Model 1 and Test Gen


model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
    MaxPooling2D(2, 2),
    
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    
    Flatten(),
    Dense(512, activation='relu'),
    Dropout(0.5),
    
    # Add first fully connected layer
    Dense(256, activation='relu'),
    Dropout(0.5),
    
    # Add second fully connected layer
    Dense(128, activation='relu'),
    Dropout(0.5),
    
    Dense(len(train_generator.class_indices), activation='softmax')
])

model.summary()

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])


history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // train_generator.batch_size,
    epochs=25,
    validation_data=validation_generator,
    validation_steps=validation_generator.samples // validation_generator.batch_size
)

# Predict
test_images_dir = 'C:/Users/jbren/Documents/STAT/STAT_486/Proj2/extracted_images/testing/testing'

# Create a list of image file names in the test_images_dir
image_filenames = [f for f in os.listdir(test_images_dir) if os.path.isfile(os.path.join(test_images_dir, f))]

# Create a DataFrame with image filenames and their full paths
test_df = pd.DataFrame({
    'ID': image_filenames,
    'path': [os.path.join(test_images_dir, fname) for fname in image_filenames]
})


test_datagen = ImageDataGenerator(rescale=1./255,
    validation_split=0.25,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest')
test_generator = test_datagen.flow_from_dataframe(
    dataframe=test_df,
    directory=None,  # Since 'path' contains absolute paths
    x_col='path',
    y_col=None,
    target_size=(224, 224),
    batch_size=32,
    class_mode=None,
    shuffle=False
)

# Predict the classes
predictions = model.predict(test_generator, steps=np.ceil(len(test_df) / test_generator.batch_size))

# Assuming your model's classes are as follows
class_indices = ['daisy', 'dandelion', 'roses', 'sunflower', 'tulip']

# Map numerical predictions to labels
predicted_classes = np.argmax(predictions, axis=1)
predicted_labels = [class_indices[i] for i in predicted_classes]

# Create a DataFrame for submission
submission_df = pd.DataFrame({
    'ID': test_df['ID'],
    'Prediction': predicted_labels
})

# Save the DataFrame to a CSV file
submission_file_path = 'C:/Users/jbren/Documents/STAT/STAT_486/Proj2/final_submission.csv'
submission_df.to_csv(submission_file_path, index=False)



####VGG116

# Load VGG16 base model without the top layer
input_tensor = Input(shape=(224, 224, 3))  # VGG16's expected input shape
base_model = VGG16(weights='imagenet', include_top=False, input_tensor=input_tensor)

# Freeze the layers of the base model
for layer in base_model.layers:
    layer.trainable = False

# Add custom layers on top for our specific classification task
x = base_model.output
x = Flatten()(x)  # Convert the 2D outputs to 1D
x = Dense(512, activation='relu')(x)
x = Dropout(0.5)(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(len(train_generator.class_indices), activation='softmax')(x)  # Final classification layer

# Define the full model: base model + custom layers
model = Model(inputs=base_model.input, outputs=predictions)

# Compile the model
model.compile(optimizer=Adam(lr=0.0001), loss='categorical_crossentropy', metrics=['accuracy'])

# Initialize data generators
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.25,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

train_generator = datagen.flow_from_dataframe(
    dataframe=labels,
    directory=None,  # Assuming absolute paths are provided
    x_col='ID',
    y_col='target',
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

validation_generator = datagen.flow_from_dataframe(
    dataframe=labels,
    directory=None,  # Assuming absolute paths are provided
    x_col='ID',
    y_col='target',
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

# Train the model
history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // train_generator.batch_size,
    epochs=25,
    validation_data=validation_generator,
    validation_steps=validation_generator.samples // validation_generator.batch_size
)


# Predict
test_images_dir = 'C:/Users/jbren/Documents/STAT/STAT_486/Proj2/extracted_images/testing/testing'

# Create a list of image file names in the test_images_dir
image_filenames = [f for f in os.listdir(test_images_dir) if os.path.isfile(os.path.join(test_images_dir, f))]

# Create a DataFrame with image filenames and their full paths
test_df = pd.DataFrame({
    'ID': image_filenames,
    'path': [os.path.join(test_images_dir, fname) for fname in image_filenames]
})


test_datagen = ImageDataGenerator(rescale=1./255,
    validation_split=0.25,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest')
test_generator = test_datagen.flow_from_dataframe(
    dataframe=test_df,
    directory=None,  # Since 'path' contains absolute paths
    x_col='path',
    y_col=None,
    target_size=(224, 224),
    batch_size=64,
    class_mode=None,
    shuffle=False
)

# Predict the classes
predictions = model.predict(test_generator, steps=np.ceil(len(test_df) / test_generator.batch_size))

# Assuming your model's classes are as follows
class_indices = ['daisy', 'dandelion', 'roses', 'sunflower', 'tulip']

# Map numerical predictions to labels
predicted_classes = np.argmax(predictions, axis=1)
predicted_labels = [class_indices[i] for i in predicted_classes]

# Create a DataFrame for submission
submission_df = pd.DataFrame({
    'ID': test_df['ID'],
    'Prediction': predicted_labels
})

# Save the DataFrame to a CSV file
submission_file_path = 'C:/Users/jbren/Documents/STAT/STAT_486/Proj2/final_submission.csv'
submission_df.to_csv(submission_file_path, index=False)



##########Orion's Code

# %%
import pandas as pd
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os
from keras.applications import VGG16
from keras.layers import Flatten, Dense
from keras.models import Model
from keras.optimizers import Adam
import keras.models
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from keras.callbacks import EarlyStopping
from sklearn.utils.class_weight import compute_class_weight


# %%
images_dir = r"C:\Users\jbren\Documents\STAT\STAT_486\Proj2\extracted_images\training\training"
labels = pd.read_csv("C:/Users/jbren/Documents/STAT/STAT_486/Proj2/extracted_images/training_labels.csv")

# add the directory to the filename
labels['ID'] = labels['ID'].apply(lambda x: os.path.join(images_dir, x))

# Initialize the ImageDataGenerator
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.25,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

# Create the training and validation generators
train_generator = datagen.flow_from_dataframe(
    dataframe=labels,
    directory=None,  
    x_col='ID',
    y_col='target',
    target_size=(224, 224), # You can change the size of the image
    batch_size=64, # You can change the batch_size
    class_mode='categorical',  
    subset='training',
    shuffle=False
)

validation_generator = datagen.flow_from_dataframe(
    dataframe=labels,
    directory=None,  
    x_col='ID',
    y_col='target',
    target_size=(224, 224), # Should match training size
    batch_size=64, # Should match training
    class_mode='categorical',  
    subset='validation',
    shuffle=False
)

# %%
num_classes = 5

# Load pre-trained VGG16 model
base_model = VGG16(include_top=False, pooling='avg', weights='imagenet', input_shape=(224, 224, 3))

# Freeze layers in base model
for layer in base_model.layers:
    layer.trainable = False

# Build new model on top of VGG16
my_new_model = Sequential([
    base_model,
    Flatten(),
    Dense(512, activation='relu'),
    Dense(256, activation='relu'),
    Dense(num_classes, activation='softmax')
])

# Compile the model
my_new_model.compile(optimizer=Adam(learning_rate=1e-4), loss='categorical_crossentropy', metrics=['accuracy'])

# Callbacks for early stopping and learning rate reduction
early_stopping_callback = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

reduce_lr_callback = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.2,
    patience=2,
    min_lr=1e-6
)

# Train the model
history = my_new_model.fit(
    train_generator,
    epochs=20,
    validation_data=validation_generator,
    callbacks=[early_stopping_callback, reduce_lr_callback]
)

## FITTING
# %%

my_new_model.fit(
        train_generator,
        epochs=20,
        validation_data=validation_generator,
        workers=3,
        validation_steps=1,
        callbacks=[early_stopping_callback])

# %%
# my_new_model.save('imageNet10Epoch.keras')
# my_new_model = keras.models.load_model("imageNet10Epoch.keras")

## VALIDATION
# %%
train_preds = my_new_model.predict(train_generator)
valid_preds = my_new_model.predict(validation_generator)

# %%
train_labels = train_generator.classes
valid_labels = validation_generator.classes
test_preds_labs = np.argmax(train_preds, axis=1)
valid_preds_labs = np.argmax(valid_preds, axis=1)
print("Train Accuracy",accuracy_score(train_labels,test_preds_labs))
print("Test (Validation) Accuracy",accuracy_score(valid_labels,valid_preds_labs))

## Optional validation
# %%
# train_eval = my_new_model.evaluate(train_generator)
# validation_eval = my_new_model.evaluate(validation_generator)

## PREDICTION
# %%
test_images_dir = 'C:/Users/jbren/Documents/STAT/STAT_486/Proj2/extracted_images/testing/testing/'

# Create a list of image file names in the test_images_dir
image_filenames = [f for f in os.listdir(test_images_dir) if os.path.isfile(os.path.join(test_images_dir, f))]

# Create a DataFrame with image filenames and their full paths
test_df = pd.DataFrame({
    'ID': image_filenames,
    'path': [os.path.join(test_images_dir, fname) for fname in image_filenames]
})

# test_images_dir = 'C:/Users/jbren/Documents/STAT/STAT_486/Proj2/extracted_images/testing/testing'
# image_filenames = [f for f in os.listdir(test_images_dir) if os.path.isfile(os.path.join(test_images_dir, f))]
# #test_image_paths = [f for f in os.listdir(test_images_dir)]
# test_df = pd.DataFrame({
#     'ID': image_filenames,
#     'path': [os.path.join(test_images_dir, fname) for fname in image_filenames]
# })
# #test_df['ID'] = image_filenames
# #test_df['ID'] = test_df['ID'].apply(lambda x: os.path.join(test_images_dir, x))

# Initialize the ImageDataGenerator
test_datagen = ImageDataGenerator(rescale=1./255)

# Create the training and validation generators
test_generator = test_datagen.flow_from_dataframe(
    dataframe=test_df,
    directory=None,  
    x_col='ID',
    target_size=(224, 224),
    class_mode=None,  
    validate_filenames=False,
    shuffle=False
)

# %%
test_preds = my_new_model.predict(test_generator)

# %%
class_names = list(train_generator.class_indices.keys())
test_df['Prediction'] = np.argmax(test_preds, axis=-1)
test_df['Prediction'] = [class_names[label] for label in test_df['Prediction']]
test_df['ID'] = [i[21:] for i in test_df['ID']]

test_df.to_csv("VG116Epoch11.csv", index=False)







############Predict

# Predict
test_images_dir = 'C:/Users/jbren/Documents/STAT/STAT_486/Proj2/extracted_images/testing/testing'

# Create a list of image file names in the test_images_dir
image_filenames = [f for f in os.listdir(test_images_dir) if os.path.isfile(os.path.join(test_images_dir, f))]

# Create a DataFrame with image filenames and their full paths
test_df = pd.DataFrame({
    'ID': image_filenames,
    'path': [os.path.join(test_images_dir, fname) for fname in image_filenames]
})


test_datagen = ImageDataGenerator(rescale=1./255,
    validation_split=0.25,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest')
test_generator = test_datagen.flow_from_dataframe(
    dataframe=test_df,
    directory=None,  # Since 'path' contains absolute paths
    x_col='path',
    y_col=None,
    target_size=(224, 224),
    batch_size=64,
    class_mode=None,
    shuffle=False
)

# Predict the classes
predictions = my_new_model.predict(test_generator, steps=np.ceil(len(test_df) / test_generator.batch_size))

# Assuming your model's classes are as follows
class_indices = ['daisy', 'dandelion', 'roses', 'sunflower', 'tulip']

# Map numerical predictions to labels
predicted_classes = np.argmax(predictions, axis=1)
predicted_labels = [class_indices[i] for i in predicted_classes]

# Create a DataFrame for submission
submission_df = pd.DataFrame({
    'ID': test_df['ID'],
    'Prediction': predicted_labels
})

# Save the DataFrame to a CSV file
submission_file_path = 'C:/Users/jbren/Documents/STAT/STAT_486/Proj2/final_submission.csv'
submission_df.to_csv(submission_file_path, index=False)




#PLOT

acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']

epochs = range(len(acc))

plt.plot(epochs, acc, 'r', label='Training accuracy')
plt.plot(epochs, val_acc, 'b', label='Validation accuracy')
plt.title('Training and validation accuracy')
plt.legend()

plt.figure()

plt.plot(epochs, loss, 'r', label='Training Loss')
plt.plot(epochs, val_loss, 'b', label='Validation Loss')
plt.title('Training and validation loss')
plt.legend()

plt.show()



# %%
