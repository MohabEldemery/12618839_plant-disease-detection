### tests

I added a small tests to check parts of my image preprocessing. The tests check that images are resized to 160 × 160 pixels with three RGB channels and that the pixel scaling used for MobileNetV2 gives the expected values.

These tests helped me check the preprocessing steps separately from the training process. They do not replace the model evaluation on the test dataset.

To run the tests:

```bash
python -m unittest discover -s tests -v
```
