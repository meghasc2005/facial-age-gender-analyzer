import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.applications import MobileNetV2
import os

full_raw_df = pd.read_csv("../outputs/utkface_data.csv")
valid_idx = full_raw_df[full_raw_df['gender'].isin([0, 1])].index
images = np.load("../outputs/image_arrays.npy")[valid_idx]
ages = full_raw_df.loc[valid_idx, 'age'].values.astype('float32')

X_train, X_test, y_train, y_test = train_test_split(images, ages, test_size=0.2, random_state=42)

# Pretrained base (trained on millions of images, understands faces/objects generally)
base_model = MobileNetV2(input_shape=(128,128,3), include_top=False, weights='imagenet')
base_model.trainable = False  # freeze pretrained layers initially

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(1, activation='linear')
])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])
model.summary()

early_stop = callbacks.EarlyStopping(monitor='val_mae', patience=5, restore_best_weights=True)

print("Phase 1: training top layers only...")
model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=15,
    batch_size=32,
    callbacks=[early_stop]
)

# Phase 2: unfreeze base model, fine-tune with low learning rate
print("Phase 2: fine-tuning pretrained layers...")
base_model.trainable = True
model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss='mse', metrics=['mae'])

model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=10,
    batch_size=32,
    callbacks=[early_stop]
)

os.makedirs("../models", exist_ok=True)
model.save("../models/age_model.h5")
np.save("../outputs/X_test_age.npy", X_test)
np.save("../outputs/y_test_age.npy", y_test)
print("Transfer learning age model saved")