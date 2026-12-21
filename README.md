**Fruit Ripeness Detection Using Deep Learning**

**About the Project**

Fruit Ripeness Detection is a machine learning project that identifies the ripeness level of a fruit from an image. 
The system uses a deep learning model to classify fruits into four categories: Unripe, Ripe, Overripe, and Rotten.
The project is built using TensorFlow and MobileNetV2. A simple Streamlit interface allows users to upload a fruit image and 
view the predicted ripeness level along with the model's confidence score.
The main aim of this project is to make fruit ripeness identification easier and faster through image-based classification.

**Features**

Upload fruit images in JPG, JPEG, PNG, or WEBP format.
Predict fruit ripeness using a trained deep learning model.
Classify fruits into four categories:
Unripe
Ripe
Overripe
Rotten
Display prediction confidence.
Show probability scores for each class.
Train and evaluate the model using a dataset.
Generate accuracy and loss graphs.
Generate a confusion matrix and classification report.

**Technologies Used**

Python 
TensorFlow / Keras 
MobileNetV2 
NumPy 
Pandas 
Matplotlib & Seaborn 
Scikit-learn
Streamlit
Pillow (PIL)

**Model Approach**

The project uses MobileNetV2 with transfer learning. The pre-trained model is used to extract image features, and a classification layer is
added to predict the fruit's ripeness.
The dataset is organized into training, validation, and testing folders. Data augmentation is 
applied during training to improve the model's ability to handle different images.
The model is evaluated using accuracy, precision, recall, F1-score, and a confusion matrix.

**Project Structure**

Fruit-Ripeness-Detection/
│
├── app.py
├── train.py
├── model.py
│
├── saved_model/
│   ├── best_fruit_model.keras
│   ├── fruit_ripeness_model.keras
│   ├── class_names.json
│   ├── training_history.csv
│   ├── training_graph.png
│   ├── confusion_matrix.png
│   └── classification_report.txt
│
└── README.md


**Future Improvements**

Support for more fruit varieties.
Improve prediction performance with a larger dataset.
Add a history of previous predictions.
Improve the user interface.
Deploy the application online.

**Project Purpose**

This project was developed as a learning experience in deep learning, image classification, transfer learning, and building a simple machine learning application.
