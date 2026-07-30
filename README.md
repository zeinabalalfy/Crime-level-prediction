

# Bangladesh Crime Statistics Analysis & Classification (2010-2019)

## Project Overview

This project analyzes a decade of historical crime data from various police units across Bangladesh. The primary objective is to build a machine learning pipeline capable of automatically classifying the overall severity of crime in a specific region into four distinct categories: **Critical, High, Medium, and Low**.

By evaluating 15 specific crime types (such as robbery, narcotics, and kidnapping) alongside temporal and geographic data, the models learn to identify underlying patterns that contribute to different threat levels without relying on the total sum of crimes.

## Dataset

* **File:** `Crime Statistics Of Bangladesh 2010-2019.csv`
* **Size:** 180 records across 18 initial columns.
* **Scope:** Tracks crime statistics across 18 unique police units (e.g., DMP, CMP, Dhaka Range) over a 10-year period (2010-2019).
* **Features Tracked:** Dacoity, Robbery, Murder, Speedy Trial, Riot, Woman & Child Repression, Kidnapping, Police Assault, Burglary, Theft, Other Cases, Arms Act, Explosive, Narcotics, and Smuggling.

## Feature Engineering & Preprocessing

To prepare the dataset for machine learning, the following steps were taken:

1. **Data Cleaning:** Column names were standardized (lowercased, stripped of whitespaces and special characters), and missing values were filled with zeros.
2. **Target Variable Creation:** A new categorical feature, `crime_level`, was engineered from the `total_cases` column:
* **Critical:** $\ge$ 20,000 cases
* **High:** 10,000 – 19,999 cases
* **Medium:** 5,000 – 9,999 cases
* **Low:** $<$ 5,000 cases


3. **Data Leakage Prevention:** The `total_cases` column was explicitly dropped from the training features so the models are forced to predict the severity based purely on individual crime factors.
4. **Encoding:**
* `LabelEncoder` was used to transform the target variable (`crime_level`) into numeric classes.
* `pd.get_dummies` (One-Hot Encoding) was applied to the categorical `unit_name` column to incorporate geographic units as binary features.



## Machine Learning Models

The project implements a supervised learning approach, comparing two classification algorithms on an 80/20 train-test split:

### 1. Random Forest Classifier

* **Configuration:** 100 estimators.
* **Performance:** Achieved an accuracy of **91.67%**.
* **Notes:** Handled the data reasonably well but showed a weakness in distinguishing the 'High' severity class from 'Critical' and 'Medium' boundaries.

### 2. Logistic Regression (Optimized)

* **Configuration:** Standardized features using `StandardScaler` to ensure convergence, paired with the `lbfgs` solver for multiclass optimization.
* **Performance:** Achieved an accuracy of **97.22%**.
* **Notes:** Outperformed the Random Forest model. By scaling the wildly varying crime counts (e.g., narcotics vs. riots), the model successfully drew precise mathematical boundaries between the severity levels, making only 1 prediction error on the unseen test set.

## Key Insights & Feature Importance

Based on the Random Forest feature extraction, the top 5 most critical features influencing the overall crime severity level are:

1. **Woman and Child Repression** (Highest predictive weight)
2. **Other Cases**
3. **Murder**
4. **Arms Act**
5. **Burglary**

## Technologies Used

* **Python 3.x**
* **Pandas & NumPy** (Data manipulation and mathematics)
* **Scikit-Learn** (Preprocessing, Machine Learning algorithms, and Evaluation metrics)
* **Matplotlib & Seaborn** (Data visualization and Confusion Matrix heatmaps)

## How to Run

1. Ensure all dependencies are installed (`pip install pandas numpy scikit-learn matplotlib seaborn`).
2. Place the `Crime Statistics Of Bangladesh 2010-2019.csv` file in the root directory.
3. Run the Jupyter Notebook (`crimeProject final.ipynb`) sequentially to view the data processing, model training, and visual outputs.
