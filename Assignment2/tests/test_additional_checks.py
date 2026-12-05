
import unittest
import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix

NUM_CLASSES = 38


class TestAdditionalChecks(unittest.TestCase):

    def test_grayscale_image_becomes_rgb(self):
        image = Image.new("L", (250, 200), color=128)
        pixels = np.asarray(
            image.convert("RGB").resize((160, 160)),
            dtype=np.float32,
        )
        self.assertEqual(pixels.shape, (160, 160, 3))

    def test_prediction_index_to_label(self):
        class_names = [f"class_{i}" for i in range(NUM_CLASSES)]
        scores = np.zeros((1, NUM_CLASSES), dtype=np.float32)
        scores[0, 7] = 0.9

        prediction_index = int(np.argmax(scores, axis=1)[0])
        self.assertEqual(
            class_names[prediction_index], "class_7"
        )

    def test_confusion_matrix_counts(self):
        true_labels = [0, 1, 1, 37]
        predicted_labels = [0, 1, 2, 37]

        matrix = confusion_matrix(
            true_labels,
            predicted_labels,
            labels=list(range(NUM_CLASSES)),
        )

        self.assertEqual(int(matrix.sum()), len(true_labels))
        self.assertEqual(int(np.trace(matrix)), 3)


if __name__ == "__main__":
    unittest.main()
