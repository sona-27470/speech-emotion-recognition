# Speech Emotion Recognition

A CPU-based PyTorch coursework project that compares a multilayer perceptron (MLP) with a convolutional neural network (CNN) for classifying acted speech into negative, neutral, and positive groups.

## Workflow

1. Load WAV clips from the RAVDESS speech dataset and map the filename emotion codes to three classes.
2. Extract 60 features per clip from the time averages of 20 MFCCs and their first and second derivatives.
3. Standardize features, train both networks, and use Optuna to explore CNN learning rate and dropout.
4. Inspect the confusion matrix, classification report, and example predictions in the [notebook](speech_emotion_recognition.ipynb).

## Run locally

Download the speech audio archive from the [RAVDESS dataset](https://zenodo.org/records/1188976) and extract the `Actor_*` folders directly into `ravdess_dataset/` next to the notebook. Install Graphviz on your system if you want to render the optional computational graph cell.

```sh
python -m pip install -r requirements.txt
python -m jupyterlab
```

Open `speech_emotion_recognition.ipynb` and run the cells in order. The notebook trains on CPU. Dataset audio and model checkpoints are obtained or generated separately.

## Evaluation notes

The coursework notebook augments feature vectors before splitting and uses the test loader while tuning. Its output scores can be optimistic. To measure performance on unseen speakers, split by actor before augmentation, augment training data only, tune on validation actors, and reserve a separate set of test actors for the final evaluation.
