# Identifying Outlier Reviewers on TripAdvisor Using Anomaly Detection

An academic unsupervised machine learning project that identifies reviewers whose average ratings across multiple travel categories differ unusually from the general reviewer population.

## Problem Statement

The objective is to identify potentially unusual reviewer rating patterns in TripAdvisor data using anomaly detection. Since the dataset does not contain confirmed normal/outlier labels, the task is exploratory and unsupervised.

An outlier is a statistically unusual rating profile, not necessarily a fake or fraudulent reviewer.

## Dataset

The supplied dataset, `tripadvisor_reviews.csv`, contains **980 reviewers and 5 columns**, including four numerical rating features. The supplied data has no missing values or duplicate reviewer IDs.

| Column | Description |
| --- | --- |
| `user_id` | Unique reviewer identifier (excluded from model features) |
| `avg_museum_rating` | Average museum rating |
| `avg_park_rating` | Average park rating |
| `avg_restaurant_rating` | Average restaurant rating |
| `avg_nightlife_rating` | Average nightlife rating |

## Project Workflow

1. Load the dataset and examine its structure and statistics.
2. Check missing values, duplicates and reviewer IDs.
3. Clean numerical data and handle missing values if necessary.
4. Explore rating distributions using histograms, boxplots and a correlation heatmap.
5. Standardize the four numerical features using StandardScaler.
6. Fit **Isolation Forest** as the primary anomaly detector.
7. Fit **Local Outlier Factor (LOF)** for comparison.
8. Compare detected outliers, visualize the rating profiles using PCA and investigate the highest-ranked unusual reviewers.
9. Test sensitivity to different contamination assumptions.
10. Export the reviewer anomaly results and the flagged subset.

## Algorithms Used

### Isolation Forest

Isolation Forest uses randomly selected features and splits to isolate observations. Unusual observations tend to require fewer splits. This project uses 300 trees, a reproducible random seed of 42, and a default assumed contamination of 5%.

### Local Outlier Factor (LOF)

LOF measures how unusual an observation is compared with the density of its nearby observations. It uses 20 nearest neighbors, where the dataset size permits, and the same default contamination of 5%.

### Principal Component Analysis (PCA)

PCA reduces the four standardized features into two components to visualize how flagged reviewers are distributed. Both anomaly detectors are trained on all four features, not the two PCA components.

## Results

The following results were obtained on the supplied dataset using the default notebook configuration.

| Model | Inliers | Outliers | Flagged percentage |
| --- | ---: | ---: | ---: |
| Isolation Forest | 931 | 49 | 5.00% |
| Local Outlier Factor | 931 | 49 | 5.00% |

- Reviewers flagged by both models: **19**
- Overall labeling agreement: **93.88%**
- Jaccard similarity between flagged reviewer sets: **24.05%**
- Highest-ranked Isolation Forest candidate: **User 667**
- Combined variance captured by the two PCA components: approximately **57.74%**

The 5% contamination is a chosen screening threshold, not a verified anomaly rate. Model agreement is not accuracy, and the high overall agreement partly reflects the large inlier population. Accuracy, precision, recall, F1-score and ROC-AUC cannot be computed without reliable ground-truth labels.

## Technologies Used

- Python
- Jupyter Notebook
- Pandas and NumPy
- Matplotlib
- Scikit-learn

## Project Structure

```text
TripAdvisor-Outlier-Reviewers/
├── tripadvisor_reviews.csv
├── TripAdvisor_Outlier_Reviewers_Anomaly_Detection.ipynb
└── README.md
```

## Installation and Execution

### 1. Install the required libraries

```bash
pip install pandas numpy matplotlib scikit-learn jupyter
```

### 2. Keep the files together

Place the supplied `tripadvisor_reviews.csv` in the same directory as the notebook. No other dataset is required.

### 3. Start Jupyter Notebook

Open a terminal in the project directory and run:

```bash
jupyter notebook
```

Open `TripAdvisor_Outlier_Reviewers_Anomaly_Detection.ipynb` and choose **Run → Run All Cells** (or **Cell → Run All** in classic Jupyter).

The notebook can also be opened in VS Code or Google Colab. In Colab, upload the CSV to the notebook's current working directory before running the cells.

### 4. Change the contamination assumption (optional)

Change `CONTAMINATION = 0.05` in the configuration cell and rerun the notebook. For example, `0.02` assumes roughly 2% of the reviewers should be flagged.

## Generated Output Files

Running the export cell creates the following files:

| File | Description |
| --- | --- |
| `tripadvisor_anomaly_results.csv` | All reviewers ranked by Isolation Forest anomaly score, with both model predictions and descriptive feature deviations |
| `tripadvisor_outlier_reviewers.csv` | Only reviewers flagged by the primary Isolation Forest model |

The original dataset is not modified.

## Limitations and Future Improvements

- The dataset does not contain verified anomaly labels.
- Only average category ratings are available; review counts, text, timing and other behavioral data are missing.
- Genuine differences in reviewer preferences may also produce unusual rating profiles.
- Changing model parameters or the assumed contamination may change the flagged list.
- Future work could include more reviewer behavior features, human-reviewed anomaly labels, independent evaluation and stability testing.

## Conclusion

Isolation Forest and Local Outlier Factor offer complementary ways to identify unusual reviewer rating profiles. The project provides an interpretable screening workflow with visualizations, sensitivity analysis and a ranked candidate list for further investigation. Flagged reviewers should be examined in context rather than automatically treated as fraudulent.
