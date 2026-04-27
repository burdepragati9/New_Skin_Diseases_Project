import tensorflow as tf
import numpy as np
import os

model_path = "skin_model.keras"

if not os.path.exists(model_path):
    print("❌ Model not found. Run train.py first.")
    exit()

model = tf.keras.models.load_model(model_path)

class_names = ['Acne','Tinea', 'Psoriasis', 'Vitiligo']

img_path = "MySkinData/Acne/07Acne081101.jpg"

img = tf.keras.utils.load_img(img_path, target_size=(224,224))
img_array = tf.keras.utils.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)

pred = model.predict(img_array)
score = pred[0]

print("\n🔍 RESULT\n")
print("Disease:", class_names[np.argmax(score)])
print("Confidence:", round(np.max(score)*100,2), "%")