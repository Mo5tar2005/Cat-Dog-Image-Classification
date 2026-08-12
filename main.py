import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

model = load_model("vgg16_cats_dogs.keras")


def predict_cat_dog(image):
    image = image.convert("RGB")
    image = image.resize((224, 224))

    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)

    prediction = model.predict(image)[0][0]

    if prediction >= 0.5:
        return "Dog", prediction
    else:
        return "Cat", 1 - prediction
