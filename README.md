# Deep Learning with PyTorch

Hands-on deep learning notebooks in PyTorch, from optimisation basics to CNNs, sequence models, NLP, generative models and MLOps deployment. Includes a Malaysian food image classifier built from scratch and with transfer learning.

**Tech stack:** Python, PyTorch, torchvision, NumPy, scikit-learn, Matplotlib, FastAPI, ONNX, Docker, Google Colab

## Highlight: Malaysian Food Image Classifier
`malaysian_food_cnn_classifier.ipynb` classifies 6 Malaysian foods (fried noodles, kaya toast, laksa, mixed rice, popiah, satay) from 1,200 images.
- Data augmentation and a weighted sampler to handle class imbalance.
- Custom 4-block CNN built from scratch, compared with a fine-tuned ResNet-50.
- **Result (training accuracy, 15 epochs):** ResNet-50 reached **92.8%** vs **56.9%** for the custom CNN, showing the advantage of transfer learning.

## Notebooks
| Notebook | Topic |
|---|---|
| `malaysian_food_cnn_classifier.ipynb` | Custom CNN vs ResNet-50 transfer learning |
| `optimization_regularization_lab.ipynb` | Overfitting, dropout, weight decay and optimisers |
| `cnn_lab.ipynb` | Convolution from first principles to a full CNN |
| `rnn_lstm_gru_lab.ipynb` | RNN, LSTM and GRU sequence modelling |
| `nlp_word_embeddings_sentiment_lab.ipynb` | Skip-gram word embeddings and LSTM sentiment analysis |
| `generative_models_vae_gan_lab.ipynb` | Variational autoencoders and GANs |
| `mnist_mlops_pipeline_lab.ipynb` | MNIST model to FastAPI service with ONNX, tests, Docker and CI |

## Run
Open any notebook in Google Colab with its "Open in Colab" badge. The food classifier needs your own image folder at `malaysian_foods_dataset/`, with one sub-folder per class.
