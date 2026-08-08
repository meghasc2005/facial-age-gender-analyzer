import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from model import build_age_model
import os

full_raw_df = pd.read_csv("../outputs/utkface_data.csv")
valid_idx = full_raw_df[full_raw_df['gender'].isin([0, 1])].index
images = np.load("../outputs/image_arrays.npy")[valid_idx]
ages = full_raw_df.loc[valid_idx, 'age'].values.astype('float32')

X_train, X_test, y_train, y_test = train_test_split(images, ages, test_size=0.2, random_state=42)

datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    brightness_range=[0.7, 1.3],
    zoom_range=0.15,
    horizontal_flip=True
)
datagen.fit(X_train)

model = build_age_model()
model.fit(
    datagen.flow(X_train, y_train, batch_size=32),
    validation_data=(X_test, y_test),
    epochs=20
)

os.makedirs("../models", exist_ok=True)
model.save("../models/age_model.h5")
np.save("../outputs/X_test_age.npy", X_test)
np.save("../outputs/y_test_age.npy", y_test)
print("Improved age model saved")
