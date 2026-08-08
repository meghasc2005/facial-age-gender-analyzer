import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from model import build_age_model
import os

raw_df = pd.read_csv("../outputs/utkface_data.csv")
raw_df = raw_df[raw_df['gender'].isin([0, 1])].reset_index(drop=True)

images = np.load("../outputs/image_arrays.npy")
# align images with cleaned df (same logic as train.py)
full_raw_df = pd.read_csv("../outputs/utkface_data.csv")
valid_idx = full_raw_df[full_raw_df['gender'].isin([0, 1])].index
images = images[valid_idx]
ages = full_raw_df.loc[valid_idx, 'age'].values.astype('float32')

print("Images shape:", images.shape)
print("Ages shape:", ages.shape)

X_train, X_test, y_train, y_test = train_test_split(
    images, ages, test_size=0.2, random_state=42
)

print("Train:", X_train.shape, "Test:", X_test.shape)

model = build_age_model()
model.summary()

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=10,
    batch_size=32
)

os.makedirs("../models", exist_ok=True)
model.save("../models/age_model.h5")

np.save("../outputs/X_test_age.npy", X_test)
np.save("../outputs/y_test_age.npy", y_test)

print("Age model saved to ../models/age_model.h5")