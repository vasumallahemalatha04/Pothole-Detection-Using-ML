
import cv2
import os
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


DATASET_PATH = "dataset"
MODEL_PATH = "pothole_model.pkl"

IMAGE_SIZE = (64, 64)


def extract_features(image):
    image = cv2.resize(image, IMAGE_SIZE)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Resize and normalize image pixels
    pixels = gray.flatten() / 255.0

    # Calculate basic image features
    mean_value = np.mean(gray)
    std_value = np.std(gray)

    return np.append(pixels, [mean_value, std_value])


def load_dataset():
    features = []
    labels = []

    categories = {
        "normal": 0,
        "pothole": 1
    }

    for category, label in categories.items():

        folder = os.path.join(DATASET_PATH, category)

        if not os.path.isdir(folder):
            raise FileNotFoundError(
                f"Dataset folder not found: {folder}"
            )

        for filename in os.listdir(folder):

            path = os.path.join(folder, filename)

            image = cv2.imread(path)

            if image is None:
                continue

            feature = extract_features(image)

            features.append(feature)
            labels.append(label)

    if len(features) < 4:
        raise ValueError(
            "Please add more valid images to both dataset folders."
        )

    if len(set(labels)) < 2:
        raise ValueError(
            "Both normal and pothole images are required."
        )

    return np.array(features), np.array(labels)


def train_model():

    print("Loading dataset...")

    X, y = load_dataset()

    print("Dataset loaded successfully!")
    print("Total images:", len(X))

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\nTraining Random Forest model...")

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\nModel Training Completed!")
    print("Accuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Normal Road", "Pothole"],
            zero_division=0
        )
    )

    joblib.dump(model, MODEL_PATH)

    print("Model saved as:", MODEL_PATH)

    return model


def predict_pothole(image_path):

    if not os.path.exists(MODEL_PATH):
        print("Train the model first.")
        return

    model = joblib.load(MODEL_PATH)

    image = cv2.imread(image_path)

    if image is None:
        print("Unable to read image:", image_path)
        return

    feature = extract_features(image)

    prediction = model.predict([feature])[0]

    print("\nDetection Result:")

    if prediction == 1:
        print("POTHOLE DETECTED!")
        print("Warning: Road damage found.")
    else:
        print("NORMAL ROAD")
        print("No pothole detected by the model.")


if __name__ == "__main__":

    print("POTHOLE DETECTION USING MACHINE LEARNING")
    print("-----------------------------------------")

    model = train_model()

    # Test using a new road image
    test_image = input(
        "\nEnter test image path (or press Enter to skip): "
    ).strip()

    if test_image:
        predict_pothole(test_image)
