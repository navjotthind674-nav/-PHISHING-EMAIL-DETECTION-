# # Phishing Email Detection Model

## Project Overview
The Phishing Email Detection Model is a Machine Learning project that identifies whether an email is phishing or safe. The system analyzes email content and extracts important features to classify suspicious emails.

## Objective
- Detect phishing emails automatically using Machine Learning.
- Analyze email text for suspicious patterns.
- Identify phishing indicators such as URLs and keywords.
- Classify emails into two categories:
  - Phishing
  - Safe

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- TF-IDF Vectorization
- Multinomial Naive Bayes Algorithm

## Machine Learning Algorithm

### Multinomial Naive Bayes
The project uses the Multinomial Naive Bayes classifier for email classification. It is suitable for text classification problems and works effectively with TF-IDF features.

## Features Implemented

### 1. Email Text Analysis
- Converts email text into numerical values using TF-IDF Vectorization.
- Identifies important words and patterns from email content.

### 2. URL Detection
- Extracts the number of URLs present in an email.
- Detects suspicious links commonly found in phishing emails.

### 3. Phishing Keyword Detection
The system checks for suspicious keywords such as:

- verify
- urgent
- password
- bank
- click
- login
- account
- suspended
- security
- confirm

### 4. Feature Combination
The model combines:
- TF-IDF text features
- URL count
- Phishing keyword count

to improve classification performance.

### 5. Model Training
- Dataset is divided into training and testing data.
- The model learns patterns from phishing and safe emails.

### 6. Model Evaluation
The system provides:

- Accuracy score
- Classification report
- Confusion matrix visualization

### 7. Real-Time Email Testing
Users can enter a new email message and the model predicts:

- Phishing
- Safe

The system also displays:
- Number of URLs detected
- Number of phishing keywords found

## Project Workflow

1. Load email dataset
2. Extract email features
3. Convert text using TF-IDF
4. Train Machine Learning model
5. Test model performance
6. Predict new emails

## Model Performance

Accuracy: 100%

## Output Examples

### Phishing Email

Input: