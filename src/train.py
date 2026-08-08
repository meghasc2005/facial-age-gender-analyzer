import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from model import build_gender_model
import os

df = pd.read_csv("../outputs/utkface_data.csv")
df = df[df['gender'].isin([0, 1])].reset_index(drop=True)

images = np.load("../outputs/image_arrays.npy")

# images array was saved in the same order as original df (before cleaning)
# so we need to filter images the same way — safer to redo the filter using index
raw_df = pd.read_csv("../outputs/utkface_data.csv")
valid_idx = raw_df[raw_df['gender'].isin([0, 1])].index
images = images[valid_idx]
labels = raw_df.loc[valid_idx, 'gender'].values

print("Images shape:", images.shape)
print("Labels shape:", labels.shape)

X_train, X_test, y_train, y_test = train_test_split(
    images, labels, test_size=0.2, random_state=42, stratify=labels
)

print("Train:", X_train.shape, "Test:", X_test.shape)

model = build_gender_model()
model.summary()

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=10,
    batch_size=32
)

os.makedirs("../models", exist_ok=True)
model.save("../models/gender_model.h5")

np.save("../outputs/X_test.npy", X_test)
np.save("../outputs/y_test.npy", y_test)

print("Model saved to ../models/gender_model.h5")