# 📰 Sports vs Politics Text Classification

**Binary News Article Classification using TF-IDF and Machine Learning**

Natural Language Understanding – Assignment 1  
**Author:** Mohit Kumar (B22CS035)

---

## 📌 Project Overview

This project implements a binary text classification system that automatically classifies news articles into two categories:

- **Sports**: Articles about sports events, athletes, games, and sporting activities
- **Politics**: Articles about political events, government, policies, and elections

The system employs **TF-IDF feature extraction** combined with three distinct machine learning classifiers to achieve near-perfect classification accuracy.

### 🎯 Key Results

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Naive Bayes | 97.42% | 94.67% | 100.0% | 97.21% |
| Logistic Regression | 98.45% | 100.0% | 96.55% | 98.25% |
| **Linear SVM** | **99.48%** | **98.86%** | **100.0%** | **99.43%** |

🏆 **Best Model: Linear SVM with 99.48% accuracy**

---

## 📂 Repository Structure

```
Problem_4/
│
├── B22CS035_Prob4.py                    # Main classification implementation
├── BBC_news_dataset.csv                 # Dataset (from Kaggle BBC News Classification)
├── plots/                               # Visualizations (PDF format)
│   ├── Accuracy_Comparison.pdf
│   ├── Best_Model_F1_Comparison.pdf
│   ├── Combined_Metrics_Comparison.pdf
│   ├── Confusion_Matrices.pdf
│   ├── Metrics_Across_Models.pdf
│   ├── Model_F1_Comparison.pdf
│   ├── Model_Precision_Comparison.pdf
│   ├── Model_Recall_Comparison.pdf
│   ├── Performance_Heatmap.pdf
│   ├── Performance_Trend.pdf
│   └── Summary_Table.pdf
├── plots.ipynb                          # Jupyter notebook for plot generation
├── FinalReport_CORRECTED.pdf            # Comprehensive academic report
├── README.md                            # This file
└── .gitignore                           # Git ignore file
```

---

## 📊 Dataset


## 📊 Dataset Information

- **Source:** Kaggle – BBC News Classification  
  https://www.kaggle.com/datasets/shineucc/bbc-news-dataset

- **Original Dataset Size:** 2,400+ news articles  
- **Filtered Dataset (Sports + Politics only):** 970 articles  


### Class Distribution (After Filtering)

- Sports: 536 articles (55.3%)  
- Politics: 434 articles (44.7%)

### Dataset Format

The CSV file contains the following columns:

- `Description` – News article content (used for classification)
- `tags` – Category labels (used to filter Sports and Politics)

### Data Characteristics

- **Training Set:** 776 articles (80%)
- **Test Set:** 194 articles (20%)
- **Stratified Split:** Maintains class proportions
- **Average Article Length:** ~245 words
- **Vocabulary Size:** 16,576 unique words

---

## ⚙️ Methodology

### 1. Data Preprocessing

The text preprocessing pipeline includes three main steps:

- Lowercase conversion for case-insensitive matching
- Special character removal to eliminate noise
- Whitespace normalization for consistency

### 2. Feature Extraction: TF-IDF

**TF-IDF (Term Frequency-Inverse Document Frequency)** converts text documents into numerical vectors:

```
TF-IDF(t,d) = TF(t,d) × IDF(t)

where:
  TF(t,d) = Frequency of term t in document d / Total terms in d
  IDF(t) = log(Total documents / Documents containing t)
```

### 3. Machine Learning Classifiers

#### A. Naive Bayes
- **Type:** Probabilistic classifier based on Bayes' theorem
- **Assumption:** Conditional feature independence
- **Advantages:** Fast, works well with sparse data
- **Performance:** 97.21% F1-Score

#### B. Logistic Regression
- **Type:** Linear classifier with logistic function
- **Optimization:** Cross-entropy loss via gradient descent
- **Advantages:** Fast, interpretable feature weights
- **Performance:** 98.25% F1-Score

#### C. Linear Support Vector Machine (SVM)
- **Type:** Finds optimal hyperplane maximizing margin between classes
- **Advantages:** Excellent generalization on high-dimensional sparse data
- **Configuration:** Linear kernel, default parameters
- **Performance:** 99.43% F1-Score ← **Best Model**

---

## 📊 Results & Analysis

### Overall Performance Comparison

**Test Set Results:**

| Metric | Naive Bayes | Logistic Regression | Linear SVM |
|--------|-------------|-------------------|------------|
| Accuracy | 97.42% | 98.45% | **99.48%** |
| Precision | 94.67% | 100.0% | 98.86% |
| Recall | 100.0% | 96.55% | **100.0%** |
| F1-Score | 97.21% | 98.25% | **99.43%** |


### Why Linear SVM Performs Best

1. **High-dimensional sparse data:** TF-IDF creates sparse vectors where SVM excels
2. **Margin maximization:** Explicitly maximizes separation between classes
3. **Linear separability:** Dataset exhibits reasonable linear separability in TF-IDF space
4. **Robustness:** Inherently robust to irrelevant features and outliers
5. **Generalization:** Minimal train-test gap indicates strong generalization

---

## 🚀 Installation & Usage

### Requirements

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Running the Classifier

```bash
python B22CS035_Prob4.py
```

**Expected Output In Terminal:**
```
Total documents: 970
Sports: 536
Politics: 434

Train size: 776
Test size: 194

TF-IDF feature size: 16576

========================================
Model: Naive Bayes
========================================
Train Accuracy: 92.30%
Test Accuracy : 97.42%
Precision     : 94.67%
Recall        : 100.0%
F1-Score      : 97.21%
CV F1 (mean)  : 87.34%

... [similar output for other models]

========================================
Best Performing Model: Linear SVM
========================================
```

---

## 📖 Comprehensive Report

For detailed analysis including:
- Complete methodology
- Mathematical foundations (TF-IDF equations)
- Detailed confusion matrix analysis
- Limitations and future work
- Academic citations

See: **FinalReport.pdf**

---

## 🔍 Key Findings

1. ✅ **All models perform excellently** with F1-Scores exceeding 97%
2. ✅ **Linear SVM is optimal** for this task with 99.43% F1-Score
3. ✅ **Strong generalization** demonstrated by small train-test gaps (<4%)
4. ✅ **Perfect recall achieved** by both Naive Bayes and SVM for Politics articles
5. ✅ **Balanced performance** across both Sports and Politics categories

---

## ⚠️ Limitations

1. **TF-IDF limitations:** Ignores word order, semantic relationships, and context
2. **Binary classification:** Limited to two classes; multi-class would require modifications
3. **Default hyperparameters:** Used default model configurations without extensive tuning
4. **Feature reduction:** Limiting to 5,000 features may exclude some discriminative rare terms
5. **Dataset size:** Results based on 970 articles; performance may vary on larger datasets
