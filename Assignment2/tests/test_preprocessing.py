
import unittest
import numpy as np
from PIL import Image


class TestImagePreprocessing(unittest.TestCase):

    def test_image_size(self):
        # Check that images can be resized to 160x160 RGB
        image = Image.new("RGB", (250, 200))
        image = image.resize((160, 160))
        pixels = np.array(image, dtype=np.float32)

        self.assertEqual(pixels.shape, (160, 160, 3))

    def test_pixel_scaling(self):
        # Check the scaling used for MobileNetV2
        pixels = np.array([0, 127.5, 255])
        scaled = pixels / 127.5 - 1

        np.testing.assert_allclose(
            scaled, [-1, 0, 1]
        )


if __name__ == "__main__":
    unittest.main()
