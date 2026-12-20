# Interview Guide: pytorch-image-classifier-api

A plain-English guide to this project, written for a beginner. This is a personal learning project. It is not job experience.

---

## 1. Each skill in 3 sentences

1. **PyTorch.** PyTorch is a Python library for building and training neural networks. You describe the network as a Python class, and PyTorch works out the gradients (how to change each weight) for you. It is the most common deep learning library in research and industry.
2. **CNN (convolutional neural network).** A CNN is a neural network built for images. Small filters slide over the picture and learn to spot edges, then shapes, then whole objects. Pooling layers shrink the image step by step so the network stays small and fast.
3. **Training with a seed (reproducibility).** Training uses random numbers for the first weights and for shuffling the data. Setting a seed fixes those random numbers, so the same code gives the same result every time. This makes it possible to compare experiments fairly.
4. **Train/validation/test split.** The training set teaches the model, the validation set picks the best settings, and the test set is touched only once at the end. Keeping them separate shows how the model does on images it has never seen. Mixing them gives scores that look too good.
5. **Confusion matrix.** A confusion matrix is a table of true class against predicted class. The diagonal shows the correct answers, and every other cell shows a specific mistake. It tells you *which* classes get mixed up, which a single accuracy number hides.
6. **Model export (ONNX) and ONNX Runtime.** ONNX (Open Neural Network Exchange) is an open file format that stores a trained model's layers and weights in one `.onnx` file. ONNX Runtime is a fast inference engine that can run that file without PyTorch or the original Python class. This separates the training code from the serving code.
7. **FastAPI + Pydantic.** FastAPI is a Python web framework for building APIs (programs that answer web requests). Pydantic models describe the exact shape of the data the API returns and check it. FastAPI uses them to create interactive docs at `/docs` automatically.
8. **MLflow experiment tracking.** MLflow records every training run: its settings (params), its scores (metrics) and its output files (artifacts). You can open a web UI and compare runs side by side. Without it, results end up scattered in notebooks and lost.
9. **pytest.** pytest is the standard Python testing tool. Each `test_` function checks one small fact and fails loudly if it is wrong. FastAPI's `TestClient` lets tests call the API without starting a real server.
10. **Docker.** Docker packs the app, Python and all libraries into one image that runs the same way on any machine. A `Dockerfile` is the recipe for that image. `docker-compose.yml` starts it with one command.
11. **GitHub Actions CI (continuous integration).** CI runs checks automatically on every push to GitHub. Here it runs the linter (ruff), the tests (pytest) and a Docker build. A red cross means something broke before it reaches anyone else.
12. **uv.** uv is a fast Python package and environment manager. `uv sync` creates a virtual environment from `pyproject.toml` and the exact versions in `uv.lock`. Everyone, including CI and Docker, then gets the same library versions.

---

## 2. How this project uses each skill (key files, line by line)

### `src/classifier/data.py`: getting the images
- `MEAN, STD = 0.2860, 0.3530`: the average pixel brightness and its spread in FashionMNIST. Normalising with these helps training.
- `build_transform()`: turns any image into grayscale, resizes it to 28x28, converts it to a tensor (a grid of numbers) and normalises it. **The same function is used in training and in the API**, so the API sees images exactly like training did.
- `split_indices()`: shuffles the 60,000 training images with a fixed seed and takes 20,000 for training and 5,000 for validation. They never overlap.
- `make_loaders()`: wraps the data in `DataLoader`s that serve batches of 64 images. `num_workers=0` keeps memory use low on a small PC.
- `load_fashion_mnist()`: downloads the dataset the first time (about 30 MB) into `data/`.

### `src/classifier/model.py`: the CNN
- `Conv2d(1, 16, 3)`: 16 small 3x3 filters look at the 1-channel (grayscale) image.
- `ReLU()`: keeps positive values and sets negative ones to zero. This lets the network learn non-linear patterns.
- `MaxPool2d(2)`: halves the image size (28 → 14 → 7) by keeping the strongest value in each 2x2 square.
- A second conv block with 32 filters learns more complex shapes.
- `Flatten → Linear(1568, 128) → Dropout → Linear(128, 10)`: turns the features into 10 scores, one per clothing class. Dropout randomly switches off neurons during training to reduce overfitting.
- `count_parameters()`: counts the weights (206,922 here), which proves the model is small.

### `src/classifier/train.py`: training, tracking, exporting
- `TrainConfig`: one dataclass holding every setting (learning rate, epochs, seed and so on). The same object is logged to MLflow as params.
- `set_seed()`: fixes Python, NumPy and PyTorch random numbers.
- `train_one_epoch()`: for each batch it runs a forward pass, computes the cross-entropy loss, runs `loss.backward()` to get gradients, and calls `optimizer.step()` (Adam) to update the weights.
- `evaluate()`: same forward pass but in `torch.no_grad()` and `model.eval()` mode (no learning, dropout off). It returns loss, accuracy and all predictions.
- `plot_curves()` / `plot_confusion()`: save `curves.png` and `confusion_matrix.png` with matplotlib.
- `export_onnx()`: `torch.onnx.export` runs the model once on a dummy 1x1x28x28 image, records the operations and writes `model.onnx`. The input is named `image`, the output `logits`, and the batch size is left dynamic so the file accepts 1 or many images.
- `run()`: sets `MLFLOW_ALLOW_FILE_STORE` (MLflow 3 needs this to use a plain `./mlruns` folder), starts an MLflow run, logs params, logs metrics every epoch, then logs the test accuracy, training time and the PNG/model files as artifacts.

### `src/classifier/experiments.py`: 3 runs
- Defines 3 configs: `baseline` (lr 0.001, dropout 0.25), `high-lr` (lr 0.003) and `no-dropout`.
- Runs them **one after another** (not in parallel) to save RAM.
- Picks the best run by **validation** accuracy (not test accuracy, which would be cheating) and copies its model to `models/model.onnx` and its plots to `reports/`.

### `src/classifier/api.py`: the web service
- `MODEL_PATH = os.getenv(...)`: the model location comes from an environment variable, so Docker or tests can change it.
- `Prediction` / `Health`: Pydantic models. `Field(ge=0.0, le=1.0)` makes sure confidence is between 0 and 1.
- `@lru_cache load_model()`: opens the ONNX file once with an ONNX Runtime `InferenceSession` (CPU only) and keeps it in memory, so each request is fast.
- `softmax()`: turns the 10 raw scores into probabilities that add up to 1, with NumPy.
- `preprocess()`: reads the uploaded bytes with Pillow and reuses `build_transform()`.
- `GET /health`: says whether the model can be loaded. Docker's `HEALTHCHECK` and CI call it.
- `POST /predict`: reads the uploaded file, returns HTTP 400 if it is not an image, otherwise runs the ONNX model, applies softmax and returns the top class plus the top 3.

### `tests/`: 10 tests
- `test_data.py`: the transform gives 1x28x28, the split is repeatable and has no overlap, batches have the right shape (uses `FakeData`, so no download is needed).
- `test_model.py`: the forward pass gives (4, 10), the model has fewer than 1 million weights, and the ONNX file run by ONNX Runtime gives the same output as the PyTorch model.
- `test_api.py`: `/health` is ok, `/predict` returns a valid label, a text file gets a 400 error, and a missing model is reported. `conftest.py` makes a tiny untrained model, so tests never need real training.

### `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`
- The Dockerfile starts from `python:3.12-slim`, copies in uv, installs locked dependencies first (a cached layer), then copies the code and model, and runs `uvicorn` on port 8000.
- `docker compose up --build` builds and starts it with one command.
- CI has 2 jobs: `test` (uv sync → ruff → pytest), then `docker` (build the image, start it, and check that `/health` says `model_loaded: true`).

---

## 3. 15 likely interview questions (with short answers)

1. **Walk me through the project.**
   I trained a small CNN on FashionMNIST with PyTorch, tracked 3 experiments in MLflow, exported the best model to ONNX, and served it with ONNX Runtime inside FastAPI. It has pytest tests, a Dockerfile and a GitHub Actions pipeline. The best run (learning rate 0.003) reached 87.6% test accuracy in about 2 minutes on a laptop CPU, and all 3 runs took about 7 minutes.

2. **Why a CNN and not a plain fully connected network?**
   Convolutions share the same small filter across the whole image, so they need far fewer weights and they notice patterns wherever they appear. For images they usually give better accuracy for the same size.

3. **Why did you use a subset of the data?**
   My PC has little RAM and only a CPU, so I used 20,000 training images and 5,000 for validation to keep training under 10 minutes. I still tested on the full 10,000-image test set.

4. **What is the difference between validation and test sets?**
   I used validation accuracy to choose the best of the 3 runs. The test set was only used to report the final number, so that number is not biased by my choices.

5. **How did you make training reproducible?**
   I set the seed for Python, NumPy and PyTorch, and used a seeded generator for the data split and shuffling. The seed is also logged in MLflow.

6. **What does the confusion matrix tell you here?**
   Most mistakes are between similar upper-body clothes: shirts are found only 68% of the time and are mostly mistaken for T-shirts, and coats are often called pullovers. Trousers, bags and sneakers are right about 98-99% of the time.

7. **What is overfitting and how did you handle it?**
   Overfitting is when the model memorises the training data and does worse on new data. I watched the train and validation curves and compared a run with dropout against one without it. With only 3 epochs the gap was small, but dropout still gave slightly better test accuracy (86.8% vs 86.4%).

8. **Why ONNX and not just saving the state_dict?**
   A state_dict only holds the weights, so you need the Python class to rebuild the model. ONNX stores the computation and the weights in one file that ONNX Runtime can run from Python, C++, Java or C#. I first planned TorchScript, but my PyTorch version (2.16) no longer has `torch.jit.trace`, so I switched to ONNX, which is the more portable choice anyway. A test checks that ONNX and PyTorch give the same outputs.

9. **What does MLflow give you?**
   Every run's params, per-epoch metrics, plots and model file are stored in one place, and I can compare runs in the MLflow UI instead of copying numbers by hand.

10. **How does the /predict endpoint work?**
    It accepts an uploaded image, converts it with the same transform as training, runs the ONNX model with ONNX Runtime, applies softmax, and returns the label, confidence and top 3 as a Pydantic model.

11. **How do you test an API without starting a server?**
    FastAPI's `TestClient` calls the app directly in Python. In my tests I point the API to a tiny untrained model, so tests are fast and do not need training.

12. **What happens if someone uploads a PDF?**
    Pillow cannot read it, so I catch `UnidentifiedImageError` and return HTTP 400 with a clear message instead of a server error. There is a test for that.

13. **Why Docker, and how did you check it works without Docker on your PC?**
    Docker makes the service run the same everywhere. Docker is not installed on my PC, so the GitHub Actions job builds the image, starts the container and checks `/health`.

14. **What would you improve for production?**
    Add data augmentation and a slightly deeper network for accuracy, limit the upload size, add request logging and metrics, version models in the MLflow model registry, and batch requests if traffic grows.

15. **What would happen with real photos instead of FashionMNIST images?**
    Accuracy would drop, because FashionMNIST images are centred, 28x28 and on a black background. I would need to fine-tune on real photos or use a pretrained model such as a small ResNet.

---

## 4. Say this in 60 seconds

"I built an end-to-end image classification service to practise the full machine learning workflow, not just the model. I trained a small CNN in PyTorch on the FashionMNIST clothing dataset using only a laptop CPU. I ran 3 experiments with different learning rates and dropout, tracked them in MLflow, and picked the best by validation accuracy. It reached 87.6% accuracy on the 10,000-image test set in about 2 minutes of training. I saved learning curves and a confusion matrix, which showed the model mostly confuses shirts with T-shirts and pullovers. I exported the model to ONNX and served it with FastAPI and ONNX Runtime, with a `/predict` upload endpoint and a `/health` check, using Pydantic for the response format. It has 10 pytest tests, a Dockerfile, and a GitHub Actions pipeline that lints, tests and builds the Docker image on every push. The main thing I learned is how to keep training and serving consistent, for example by using the same preprocessing function in both."

---

## 5. Free resources to learn more (links checked on 20 Dec 2026)

1. **PyTorch "Learn the Basics" tutorial** (official, uses FashionMNIST too): https://docs.pytorch.org/tutorials/beginner/basics/intro.html
2. **FastAPI Tutorial - User Guide** (official): https://fastapi.tiangolo.com/tutorial/
3. **MLflow Tracking Quickstart** (official): https://mlflow.org/docs/latest/ml/tracking/quickstart/
4. **Video: "PyTorch for Deep Learning & Machine Learning – Full Course"** (freeCodeCamp, YouTube): https://www.youtube.com/watch?v=V_xro1bcAuA
5. **Export a PyTorch model to ONNX** (official PyTorch tutorial): https://docs.pytorch.org/tutorials/beginner/onnx/export_simple_model_to_onnx_tutorial.html
