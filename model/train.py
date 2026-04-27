import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # hide warnings

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# -------------------------
# DATA PATH
# -------------------------
data_dir = "../MySkinData"   # IMPORTANT (because train.py is inside /model)

if not os.path.exists(data_dir):
    print("❌ Dataset folder not found at:", data_dir)
    exit()

img_size = 160   # smaller = faster
batch_size = 8

# -------------------------
# LOAD DATA
# -------------------------
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(img_size, img_size),
    batch_size=batch_size
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(img_size, img_size),
    batch_size=batch_size
)

class_names = train_ds.class_names
print("✅ Classes:", class_names)

# -------------------------
# PERFORMANCE
# -------------------------
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# -------------------------
# MODEL
# -------------------------
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(img_size, img_size, 3),
    include_top=False,
    weights='imagenet'
)

base_model.trainable = False

inputs = keras.Input(shape=(img_size, img_size, 3))
x = layers.Rescaling(1./255)(inputs)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(128, activation='relu')(x)
x = layers.Dropout(0.5)(x)
outputs = layers.Dense(len(class_names), activation='softmax')(x)

model = keras.Model(inputs, outputs)

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# -------------------------
# TRAIN
# -------------------------
print("\n🚀 Training started...\n")

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=5   # faster training
)

# -------------------------
# SAVE MODEL
# -------------------------
model.save("skin_model.keras")

print("\n✅ Model saved at: model/skin_model.keras")