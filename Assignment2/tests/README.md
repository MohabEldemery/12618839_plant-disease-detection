### Tests

I added some basic tests to check parts of my image preprocessing and post-processing. The tests cover resizing images to 160 × 160 pixels, RGB conversion, pixel scaling for MobileNetV2, converting prediction scores into class labels, and checking confusion matrix results.

These tests helped me check that these steps work correctly without having to train the model again. However, they do not replace evaluating the trained model on the test dataset.

To run the tests:

```bash
python -m unittest discover -s tests -v
```
