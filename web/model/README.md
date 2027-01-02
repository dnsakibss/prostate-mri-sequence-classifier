# Model files for the website

These four files were made by `notebooks/4_Export_web_model.ipynb` in Google Colab:

- `model.json`: AdaBN statistics and test scores
- `samples.json`: 18 example images from PI-CAI (CC BY-NC 4.0) and ProstateX (CC BY 3.0), three randomly chosen patients each
- `improved.onnx`: ResNet18 with 100 mm crop and zoom augmentation (K2)
- `baseline.onnx`: ResNet18 baseline (A)

To replace them, run the notebook again and unzip the new `web_model.zip` here.
To check the files, open the website with `?check` at the end of the address. It compares its answers with the ones from PyTorch.
