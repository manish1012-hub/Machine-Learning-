window.ML_SYLLABUS = {
  title: "Machine Learning Capstone Syllabus",
  totalHours: 41,
  units: [
    {
      id: "unit-1",
      number: 1,
      title: "Foundations of Machine Learning",
      hours: 10,
      description:
        "Core ML concepts, end-to-end workflow, data types, Pandas manipulation, data cleaning, statistical EDA, and visualization with Matplotlib & Seaborn.",
      topics: [
        {
          id: "u1-intro-workflow",
          title: "Introduction to Machine Learning & ML Workflow",
          summary:
            "How machines learn patterns from data instead of explicit rules, and the 7-stage lifecycle from problem framing to deployment.",
          explanation: [
            "Traditional programming feeds explicit human-written rules and data into a computer to get answers. Machine Learning (ML) flips this paradigm: you feed historical data and desired answers (or structure) into a learning algorithm, and it infers the underlying rules (the model) automatically.",
            "A disciplined ML Workflow prevents common capstone failures like data leakage, misaligned metrics, and brittle models. Every stage feeds into the next, and evaluation loops back to feature engineering or data collection when performance falls short."
          ],
          intuition:
            "Think of ML like teaching a student with past exam papers instead of memorizing a rigid textbook of 'if-else' rules. The ML workflow is the study schedule: gather notes (data), clean messy pages, practice on mock tests (train/val), and take the final exam (test/deploy).",
          formulas: [
            "Traditional: Rules + Data -> Output",
            "Machine Learning: Data + Labels -> Learned Model (f_hat) -> Predictions on Unseen Data"
          ],
          comparisonTable: {
            headers: ["Workflow Stage", "Core Activity", "Key Output"],
            rows: [
              ["1. Problem Framing", "Define target, metric & business goal", "Success criteria (e.g., RMSE < 5)"],
              ["2. Data Collection", "Gather CSVs, SQL tables, APIs", "Raw dataset"],
              ["3. Data Cleaning & EDA", "Handle NaNs, outliers, explore distributions", "Clean dataset & insights"],
              ["4. Feature Engineering", "Scale, encode, create domain features", "Model-ready feature matrix X"],
              ["5. Model Training", "Fit algorithm(s) on training split", "Trained model parameters"],
              ["6. Evaluation & Tuning", "Score on validation/test via CV", "Generalization metrics"],
              ["7. Deployment & Monitor", "Save with joblib, serve API, track drift", "Production predictions"]
            ]
          },
          keyPoints: [
            "ML shines when rules are too complex to hand-code (spam filtering, price prediction, customer churn).",
            "Never evaluate a model on the same data it memorized during training.",
            "Data quality almost always beats model complexity ('Garbage In, Garbage Out')."
          ],
          code: `import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# 1. Load -> 2. Split -> 3. Train -> 4. Evaluate
df = pd.read_csv("housing.csv").dropna()
X, y = df[["area_sqft", "bedrooms"]], df["price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)
preds = model.predict(X_test)
print("MAE:", round(mean_absolute_error(y_test, preds), 2))`,
          simId: "workflow",
          simTitle: "Interactive ML Workflow Pipeline Simulator"
        },
        {
          id: "u1-types-ml",
          title: "Types of Machine Learning (Supervised, Unsupervised, Semi-supervised)",
          summary:
            "Distinguishing ML paradigms based on whether training data has ground-truth labels, partial labels, or no labels.",
          explanation: [
            "Supervised Learning learns a mapping from input features X to known target labels y. It splits into Regression (predicting continuous numbers like house price) and Classification (predicting discrete categories like spam vs. not-spam).",
            "Unsupervised Learning works on unlabeled data X only. Its goal is to discover hidden structure—grouping similar items (Clustering), compressing dimensions (PCA), or finding frequent co-occurrences.",
            "Semi-supervised Learning bridges both worlds when labeling is expensive: a small labeled subset guides structure discovered from a large pool of unlabeled examples (common in medical imaging and web classification)."
          ],
          intuition:
            "Supervised = learning with an answer key. Unsupervised = sorting a box of mixed LEGO bricks by shape/color with no instructions. Semi-supervised = a teacher labels 5 bricks, and you sort the remaining 500 accordingly.",
          comparisonTable: {
            headers: ["Paradigm", "Training Data", "Goal", "Common Algorithms"],
            rows: [
              ["Supervised", "Features X + Labels y", "Predict y for new X", "Linear/Logistic Regression, k-NN, Trees"],
              ["Unsupervised", "Features X only (no y)", "Discover clusters or latent factors", "k-Means, Hierarchical, PCA"],
              ["Semi-supervised", "Small labeled + large unlabeled", "Leverage unlabeled structure to boost accuracy", "Label Propagation, Pseudo-labeling"]
            ]
          },
          keyPoints: [
            "If you have a target column to predict, it is Supervised Learning.",
            "If you want to segment customers or reduce 50 columns to 2, it is Unsupervised Learning.",
            "Semi-supervised shines when raw data is cheap (hours of audio/images) but expert annotation is costly."
          ],
          code: `# Supervised (Classification) vs Unsupervised (Clustering)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans

# Supervised requires X and y
clf = KNeighborsClassifier(n_neighbors=3).fit(X_train, y_train)

# Unsupervised requires only X
clusters = KMeans(n_clusters=3, n_init="auto", random_state=42).fit_predict(X_train)`,
          simId: "mlTypes",
          simTitle: "ML Paradigm Classifier & Decision Simulator"
        },
        {
          id: "u1-understanding-data",
          title: "Understanding Data (Structured vs. Unstructured)",
          summary:
            "Tabular structured datasets, numerical vs. categorical data types, and unstructured formats like text, images, and audio.",
          explanation: [
            "Structured Data fits neatly into rows and columns (tables, SQL databases, CSVs) with a fixed schema. Each column has a clear data type: Numerical (Continuous like height, Discrete like clicks) or Categorical (Nominal like city, Ordinal like Low/Med/High).",
            "Unstructured Data has no rigid tabular schema—examples include raw text, images, audio waveforms, and video. Before classical ML algorithms can use unstructured data, it must be converted into numerical vectors (e.g., TF-IDF for text, pixel arrays/embeddings for images).",
            "Semi-structured formats like JSON and XML sit in between: they carry tags/keys without a strict fixed table shape."
          ],
          intuition:
            "Structured data is an Excel spreadsheet where every cell belongs to a labeled column. Unstructured data is a folder full of WhatsApp voice notes, selfies, and PDFs—rich in signal, but needing translation into numbers first.",
          comparisonTable: {
            headers: ["Property", "Structured Data", "Unstructured Data"],
            rows: [
              ["Format", "Tables (CSV, SQL, DataFrames)", "Text, Images, Audio, Video"],
              ["Schema", "Pre-defined columns & types", "Schema-less / variable length"],
              ["Storage", "Relational DBs, Parquet", "Object storage (S3/GCS), Data Lakes"],
              ["Typical ML Models", "Linear Models, Trees, XGBoost", "CNN, Transformers, Embeddings + ML"]
            ]
          },
          keyPoints: [
            "Always distinguish Numerical (Continuous vs. Discrete) from Categorical (Nominal vs. Ordinal) before encoding.",
            "Nominal categories have no order (Red, Blue); Ordinal categories have rank (Small < Medium < Large).",
            "Dates and IDs look numeric/string—IDs should be dropped so models don't memorize row numbers."
          ],
          code: `import pandas as pd

df = pd.DataFrame({
    "age": [22, 35, 29],               # Numerical (Discrete/Continuous)
    "city": ["Delhi", "Pune", "Goa"],  # Categorical (Nominal)
    "tier": ["Silver", "Gold", "Gold"] # Categorical (Ordinal)
})
print(df.dtypes)`,
          simId: "dataExplorer",
          simTitle: "Data Type & Schema Inspector Simulator"
        },
        {
          id: "u1-pandas-ops",
          title: "Data Loading and Basic Operations with Python (Pandas)",
          summary:
            "Loading datasets into DataFrames, inspecting shapes/schemas, slicing with loc/iloc, filtering, and grouping.",
          explanation: [
            "Pandas is Python's core library for tabular data manipulation. Its primary structure is the DataFrame (2D labeled table of Series columns).",
            "A standard inspection checklist right after loading data includes df.head(), df.shape, df.info(), and df.describe(). Selection uses df['col'] for columns, .loc[] for label-based slicing, and .iloc[] for integer-position slicing.",
            "Aggregation with .groupby() implements split-apply-combine: split rows by category, apply an aggregate like mean() or count(), and combine into a summary table."
          ],
          intuition:
            "Pandas is like programmable Excel on steroids: every filter, pivot table, or VLOOKUP becomes a reproducible 1-line Python command.",
          formulas: [
            "df.loc[row_label, col_label]   -> Label-based indexing (inclusive slice)",
            "df.iloc[row_idx, col_idx]      -> Integer position indexing (exclusive end)"
          ],
          keyPoints: [
            "df.info() immediately reveals column dtypes and non-null counts (spotting missing values).",
            "Boolean masking like df[df['score'] > 80] filters rows cleanly without loops.",
            "Always inspect df.shape before and after joins/drops to ensure you didn't silently lose data."
          ],
          code: `import pandas as pd

df = pd.read_csv("students.csv")
print(df.shape)        # (rows, columns)
print(df.info())       # dtypes + non-null counts
print(df.describe())   # mean, std, quartiles

# Filter & GroupBy
top_students = df[df["gpa"] >= 8.5]
dept_avg = df.groupby("department")["gpa"].mean().sort_values(ascending=False)`,
          simId: "pandasOps",
          simTitle: "Interactive Pandas Query & GroupBy Sandbox"
        },
        {
          id: "u1-data-cleaning",
          title: "Data Cleaning: Handling Missing Values, Outliers, Duplicate Values",
          summary:
            "Detecting and repairing NaNs, extreme outliers (IQR & Z-score), and duplicate records without corrupting data distributions.",
          explanation: [
            "Real-world datasets arrive dirty. Missing values (NaN/None) break most ML models. Depending on the missingness percentage and distribution, you can drop rows/columns (when <5% missing or >70% empty) or impute with Mean (symmetric numeric), Median (skewed numeric), or Mode (categorical).",
            "Outliers are extreme values far from the bulk of the data. The IQR rule flags values outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR]; the Z-score rule flags |z| > 3. Decide carefully whether an outlier is a sensor error (remove/cap) or a genuine rare event (fraud).",
            "Duplicate rows bias models toward repeated samples and cause train-test leakage if identical records land in both splits. Remove them with df.drop_duplicates()."
          ],
          intuition:
            "Mean gets pulled violently by a billionaire walking into a room; Median stays calm. That's why Median imputation is safer when data has outliers or skew!",
          formulas: [
            "IQR = Q3 - Q1   |   Outlier if x < Q1 - 1.5*IQR  or  x > Q3 + 1.5*IQR",
            "Z-score: z = (x - mean) / std   |   Outlier if |z| > 3"
          ],
          keyPoints: [
            "Drop duplicates early—especially before train-test splitting.",
            "Compute imputation statistics (mean/median) ONLY on the training set, then apply to test data.",
            "Capping (Winsorization) preserves sample size while taming extreme outliers."
          ],
          code: `# 1. Duplicates
df = df.drop_duplicates()

# 2. Missing values
df["age"] = df["age"].fillna(df["age"].median())
df["city"] = df["city"].fillna(df["city"].mode()[0])

# 3. IQR Outlier Filtering
Q1, Q3 = df["income"].quantile([0.25, 0.75])
IQR = Q3 - Q1
df_clean = df[(df["income"] >= Q1 - 1.5 * IQR) & (df["income"] <= Q3 + 1.5 * IQR)]`,
          simId: "dataCleaning",
          simTitle: "Live Data Cleaning, Imputation & Outlier Lab"
        },
        {
          id: "u1-eda-stats",
          title: "Exploratory Data Analysis (EDA): Statistical Techniques",
          summary:
            "Summarizing central tendency, spread, skewness, quantiles, and feature correlations before choosing a model.",
          explanation: [
            "EDA systematically summarizes a dataset's statistical properties so you understand assumptions, spot anomalies, and discover predictive signals.",
            "Central Tendency (Mean, Median, Mode) describes the center; Dispersion (Variance, Standard Deviation, IQR, Range) describes spread. Shape metrics like Skewness reveal asymmetry (right-skewed income often benefits from log transforms).",
            "Bivariate statistics such as Pearson Correlation (r in [-1, +1]) measure linear relationships between numeric features and detect multicollinearity among predictors."
          ],
          intuition:
            "Two cities can share the exact same average temperature (Mean = 20°C), yet one is mild year-round (Std = 2°C) and the other swings from freezing to boiling (Std = 18°C). Spread and shape tell the story Mean hides.",
          formulas: [
            "Variance: sigma^2 = (1/N) * sum((x_i - mu)^2)   |   Std Dev: sigma = sqrt(sigma^2)",
            "Pearson r = cov(X, Y) / (sigma_X * sigma_Y)   in [-1, +1]"
          ],
          keyPoints: [
            "Compare Mean vs. Median: Mean > Median usually indicates right (positive) skew.",
            "High correlation between two features signals redundancy (multicollinearity in Linear Regression).",
            "Correlation measures linear association only—a perfect U-shape can have r = 0!"
          ],
          code: `# Univariate & Bivariate EDA in Pandas
summary = df.describe().T[["mean", "50%", "std", "min", "max"]]
skewness = df.skew(numeric_only=True)
corr_matrix = df.corr(numeric_only=True)
print(corr_matrix["target"].sort_values(ascending=False))`,
          simId: "edaStats",
          simTitle: "Statistical EDA & Skewness Explorer"
        },
        {
          id: "u1-visualization",
          title: "Data Visualization: Matplotlib & Seaborn",
          summary:
            "Choosing the right chart—histograms, boxplots, scatter plots, bar charts, and correlation heatmaps—using Matplotlib and Seaborn.",
          explanation: [
            "Matplotlib is Python's foundational plotting library giving fine-grained control over figures, axes, labels, and layouts. Seaborn builds atop Matplotlib with cleaner defaults and statistical plots directly from Pandas DataFrames.",
            "Choosing the right visual depends on variable types: Histograms/KDE plots show single-variable distributions; Boxplots highlight medians and IQR outliers; Scatter plots reveal relationships between two numeric variables; Heatmaps display correlation matrices."
          ],
          intuition:
            "Summary numbers can deceive (remember Anscombe's Quartet—four wildly different scatter plots with identical mean, variance, and correlation!). Always plot your data.",
          comparisonTable: {
            headers: ["Question to Answer", "Best Plot", "Seaborn Function"],
            rows: [
              ["How is one numeric column distributed?", "Histogram / KDE", "sns.histplot(df['x'], kde=True)"],
              ["Are there outliers across categories?", "Boxplot / Violin", "sns.boxplot(x='cat', y='val', data=df)"],
              ["Do two numeric features relate?", "Scatter Plot", "sns.scatterplot(x='a', y='b', hue='y')"],
              ["Which features correlate strongly?", "Heatmap", "sns.heatmap(df.corr(), annot=True)"]
            ]
          },
          keyPoints: [
            "Use Matplotlib (plt.subplots, plt.title, plt.savefig) for layout control and custom annotations.",
            "Use Seaborn's hue parameter to add a 3rd categorical dimension to scatter/hist plots effortlessly.",
            "Always label axes with units and choose readable color palettes."
          ],
          code: `import matplotlib.pyplot as plt
import seaborn as sns

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
sns.histplot(df["price"], kde=True, ax=axes[0]).set_title("Price Distribution")
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", ax=axes[1])
plt.tight_layout()
plt.show()`,
          simId: "vizLab",
          simTitle: "Interactive Chart Selector & Plot Simulator"
        }
      ]
    },
    {
      id: "unit-2",
      number: 2,
      title: "Supervised Learning: Regression and Classification",
      hours: 10,
      description:
        "Supervised prediction models, Simple & Multiple Linear Regression, regression metrics, Logistic Regression, k-NN, and classification metrics.",
      topics: [
        {
          id: "u2-intro-supervised",
          title: "Introduction to Supervised Learning",
          summary:
            "Learning a predictive function f(X) -> y from labeled examples, distinguishing Regression from Classification.",
          explanation: [
            "In Supervised Learning, every training sample is a pair (x_i, y_i), where x_i is a vector of input features and y_i is the ground-truth label. The algorithm searches a hypothesis space to minimize a loss function measuring prediction error.",
            "The two main branches depend on the target y: Regression predicts continuous real numbers (temperature, salary, sales), whereas Classification predicts discrete class labels (disease/healthy, digits 0-9)."
          ],
          intuition:
            "Supervised learning is curve-fitting with accountability: you have historical examples with known answers, so you can score every guess and adjust model weights to reduce mistakes.",
          formulas: [
            "Training Objective: min_theta  (1/N) * sum( Loss(y_i, f_theta(x_i)) )",
            "Regression Loss: MSE / MAE   |   Classification Loss: Binary Cross-Entropy (Log Loss)"
          ],
          keyPoints: [
            "Continuous output -> Regression; Discrete category -> Classification.",
            "Training minimizes loss on training data, but true success is generalization to unseen test data.",
            "Hyperparameters (like k in k-NN) are set before training; parameters (weights w, bias b) are learned during training."
          ],
          code: `# Supervised Learning universal Scikit-learn API: fit() -> predict()
from sklearn.linear_model import LinearRegression, LogisticRegression

reg = LinearRegression().fit(X_train, y_reg_train)
y_reg_pred = reg.predict(X_test)

clf = LogisticRegression().fit(X_train, y_cls_train)
y_cls_pred = clf.predict(X_test)`,
          simId: "supervisedIntro",
          simTitle: "Regression vs. Classification Task Simulator"
        },
        {
          id: "u2-linear-regression",
          title: "Simple and Multiple Linear Regression",
          summary:
            "Modeling linear relationships y = wx + b (simple) and y = w1x1 + ... + wpxp + b (multiple) using Ordinary Least Squares.",
          explanation: [
            "Simple Linear Regression fits a single straight line through data with one feature x to predict y = w*x + b, where w is the slope (rate of change) and b is the y-intercept.",
            "Multiple Linear Regression generalizes this to p features: y_hat = b + w_1*x_1 + w_2*x_2 + ... + w_p*x_p, fitting a flat hyperplane. Each weight w_j represents the expected change in y for a 1-unit increase in x_j while holding all other features constant.",
            "Ordinary Least Squares (OLS) finds the weights that minimize the Sum of Squared Residuals (SSR): the vertical distances between actual points y_i and predicted values y_hat_i."
          ],
          intuition:
            "Imagine stretching rubber bands vertically from every data point to a rigid rod. OLS lets the rod settle where the total squared tension of all rubber bands is smallest.",
          formulas: [
            "Simple: y_hat = w*x + b",
            "Multiple: y_hat = w^T x + b = b + w1*x1 + w2*x2 + ... + wp*xp",
            "OLS Objective: min_{w,b}  sum_{i=1}^n (y_i - y_hat_i)^2"
          ],
          keyPoints: [
            "Squaring residuals penalizes large errors heavily—making OLS sensitive to outliers.",
            "Key assumptions: Linearity, Independence of errors, Homoscedasticity (constant error variance), and No severe multicollinearity.",
            "Always inspect residual plots: random scatter around 0 means a good linear fit; curved residuals mean non-linear patterns exist."
          ],
          code: `from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)

print("Slope(s):", model.coef_)
print("Intercept:", model.intercept_)
y_pred = model.predict(X_test)`,
          simId: "linearRegression",
          simTitle: "Interactive Linear Regression & Residuals Lab"
        },
        {
          id: "u2-regression-metrics",
          title: "Model Evaluation Metrics (RMSE, MAE, R²)",
          summary:
            "Quantifying regression accuracy and explained variance using Mean Absolute Error, Root Mean Squared Error, and Coefficient of Determination (R²).",
          explanation: [
            "MAE (Mean Absolute Error) averages the absolute differences |y - y_hat|. Every error contributes linearly, making MAE easy to interpret in the target's original units and robust to outliers.",
            "RMSE (Root Mean Squared Error) squares errors before averaging and takes the square root. Because errors are squared, a single huge mistake inflates RMSE much more than MAE—ideal when large errors are especially costly.",
            "R² (Coefficient of Determination) measures the proportion of variance in y explained by the model compared to a dumb baseline that always predicts the mean y_bar. R² = 1 is perfect; R² = 0 means no better than predicting the mean; R² < 0 means worse than the mean!"
          ],
          intuition:
            "MAE treats two 5-unit errors the same as one 10-unit error. RMSE hates that 10-unit error and penalizes it much harder. R² answers: 'How much better is my model than simply guessing the average?'",
          formulas: [
            "MAE  = (1/n) * sum( |y_i - y_hat_i| )",
            "RMSE = sqrt( (1/n) * sum( (y_i - y_hat_i)^2 ) )",
            "R^2  = 1 - ( sum((y_i - y_hat_i)^2) / sum((y_i - y_bar)^2) )"
          ],
          keyPoints: [
            "MAE <= RMSE always; the gap grows wider when large outliers exist.",
            "Both MAE and RMSE share the same unit as y (e.g., dollars or marks).",
            "Adding useless features can falsely nudge R² up on training data—use Adjusted R² or test-set R²."
          ],
          code: `import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
print(f"MAE={mae:.3f}, RMSE={rmse:.3f}, R2={r2:.3f}")`,
          simId: "linearRegression",
          simTitle: "Interactive MAE / RMSE / R² Stress Tester"
        },
        {
          id: "u2-logistic-regression",
          title: "Logistic Regression",
          summary:
            "Predicting class probabilities between 0 and 1 by passing a linear combination through the Sigmoid function.",
          explanation: [
            "Despite its name, Logistic Regression is a Classification algorithm. Linear regression cannot directly predict probabilities because its output ranges from -infinity to +infinity.",
            "Logistic Regression solves this by passing the linear score z = w^T x + b through the Sigmoid (logistic) function sigma(z) = 1 / (1 + e^-z), squashing any real number smoothly into (0, 1).",
            "The output p = P(y=1 | x) is converted into a class label using a decision threshold (default 0.5). Weights are trained by minimizing Binary Cross-Entropy (Log Loss) via gradient-based optimization."
          ],
          intuition:
            "Think of Logistic Regression as computing a weighted risk score z, then passing it through an S-curve dimmer switch that outputs a 0% to 100% probability.",
          formulas: [
            "Linear logit: z = w^T x + b",
            "Sigmoid: P(y=1 | x) = sigma(z) = 1 / (1 + exp(-z))",
            "Log-Odds: log( p / (1 - p) ) = w^T x + b"
          ],
          keyPoints: [
            "Because log-odds is linear in x, Logistic Regression produces a linear decision boundary.",
            "Lower the decision threshold (e.g., 0.3) when missing positive cases (like cancer screening) is dangerous.",
            "Feature scaling helps Logistic Regression converge faster and makes L1/L2 regularization fair."
          ],
          code: `from sklearn.linear_model import LogisticRegression

clf = LogisticRegression()
clf.fit(X_train, y_train)

probs = clf.predict_proba(X_test)[:, 1]   # probability of class 1
preds_custom = (probs >= 0.35).astype(int) # custom threshold`,
          simId: "logisticRegression",
          simTitle: "Sigmoid Curve & Decision Threshold Simulator"
        },
        {
          id: "u2-intro-classification",
          title: "Introduction to Classification Problems",
          summary:
            "Binary, multiclass, and multilabel classification, decision boundaries, and probabilistic vs. hard predictions.",
          explanation: [
            "Classification assigns an input vector x to one of K discrete classes. Binary classification has K=2 classes (Spam/Ham, Pass/Fail). Multiclass has K > 2 mutually exclusive classes (Iris species, digits 0-9). Multilabel allows multiple tags simultaneously (movie genres).",
            "Every classifier carves the feature space into regions separated by a Decision Boundary. Linear models (Logistic Regression) form flat lines/hyperplanes; non-linear models (k-NN, Decision Trees) can carve curved or piecewise boundaries."
          ],
          intuition:
            "Classification draws fences across a map so points on one side belong to Class A and points on the other belong to Class B.",
          comparisonTable: {
            headers: ["Type", "Classes per Sample", "Example"],
            rows: [
              ["Binary", "1 of 2 classes", "Fraud vs. Legitimate transaction"],
              ["Multiclass", "1 of K classes (K > 2)", "Recognizing handwritten digits 0-9"],
              ["Multilabel", "0, 1, or more labels", "Tagging an article as [AI, Health, Python]"]
            ]
          },
          keyPoints: [
            "Check class balance first: imbalanced targets (99% vs 1%) require stratified splits and F1/PR-AUC.",
            "Prefer predict_proba() when you need confidence scores or threshold tuning.",
            "Linearly separable data is solved easily by linear boundaries; complex islands need non-linear classifiers."
          ],
          code: `# Stratified split keeps class ratios identical in train and test
from sklearn.model_selection import train_test_split

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)`,
          simId: "logisticRegression",
          simTitle: "Decision Boundary & Probability Threshold Explorer"
        },
        {
          id: "u2-knn",
          title: "k-Nearest Neighbors (k-NN)",
          summary:
            "Instance-based, non-parametric learning that classifies a query point by majority vote of its k closest training neighbors.",
          explanation: [
            "k-Nearest Neighbors (k-NN) is a 'lazy learner'—it stores the training data with almost zero training time and defers computation until prediction time.",
            "To classify a new point x_q, k-NN computes distances (usually Euclidean or Manhattan) to all training points, selects the k closest neighbors, and assigns the majority class (or mean target value for regression).",
            "The hyperparameter k controls model smoothness: k=1 creates jagged boundaries sensitive to noise (high variance/overfitting), while a very large k oversmooths and ignores local patterns (high bias/underfitting)."
          ],
          intuition:
            "'Tell me who your k closest neighbors are, and I'll tell you who you are.' Small k listens to individual quirks; large k follows the broad neighborhood consensus.",
          formulas: [
            "Euclidean Distance: d(p, q) = sqrt( sum_i (p_i - q_i)^2 )",
            "Manhattan Distance: d(p, q) = sum_i |p_i - q_i|"
          ],
          keyPoints: [
            "CRITICAL: Always scale features (StandardScaler/MinMaxScaler) before k-NN, otherwise large-magnitude features dominate distance.",
            "Use an odd value of k (3, 5, 7) for binary classification to avoid majority-vote ties.",
            "Prediction is slow O(N*d) on huge datasets and suffers from the Curse of Dimensionality in high dimensions."
          ],
          code: `from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, metric="euclidean"))
knn.fit(X_train, y_train)
print("Accuracy:", knn.score(X_test, y_test))`,
          simId: "knn",
          simTitle: "Interactive k-NN Distance & Decision Boundary Lab"
        },
        {
          id: "u2-classification-metrics",
          title: "Performance Metrics for Classification (Accuracy, Precision, Recall, F1-score)",
          summary:
            "Interpreting Confusion Matrices (TP, FP, TN, FN) and selecting between Accuracy, Precision, Recall, and F1-score.",
          explanation: [
            "A Confusion Matrix breaks predictions into 4 buckets: True Positives (TP), True Negatives (TN), False Positives (FP — false alarm), and False Negatives (FN — missed detection).",
            "Accuracy = (TP + TN) / Total is misleading on imbalanced datasets (predicting 'healthy' for everyone yields 99% accuracy when 1% are sick!).",
            "Precision = TP / (TP + FP) asks: 'Of all positives predicted, how many were actually positive?' (Crucial for spam filters). Recall = TP / (TP + FN) asks: 'Of all actual positives, how many did we catch?' (Crucial for cancer/fraud detection). F1-score is their harmonic mean, punishing extreme imbalance between the two."
          ],
          intuition:
            "Precision is quality ('don't cry wolf'); Recall is completeness ('don't let any wolf slip past'). F1 balances both so you can't cheat by predicting all 1s or all 0s.",
          formulas: [
            "Accuracy  = (TP + TN) / (TP + TN + FP + FN)",
            "Precision = TP / (TP + FP)",
            "Recall    = TP / (TP + FN)",
            "F1-Score  = 2 * (Precision * Recall) / (Precision + Recall)"
          ],
          keyPoints: [
            "High Precision, Low Recall -> conservative model (few false alarms, misses real positives).",
            "High Recall, Low Precision -> aggressive model (catches everything, many false alarms).",
            "Harmonic mean (F1) is always pulled toward the lower of Precision and Recall."
          ],
          code: `from sklearn.metrics import confusion_matrix, classification_report

print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, digits=3))`,
          simId: "classificationMetrics",
          simTitle: "Confusion Matrix & Precision-Recall-F1 Simulator"
        }
      ]
    },
    {
      id: "unit-3",
      number: 3,
      title: "Unsupervised Learning",
      hours: 11,
      description:
        "Discovering hidden patterns without labels: k-Means, Hierarchical Clustering, Elbow & Silhouette validation, PCA, and Customer/Market case studies.",
      topics: [
        {
          id: "u3-intro-unsupervised",
          title: "Introduction to Unsupervised Learning",
          summary:
            "Finding latent structure, natural groupings, and compact representations from unlabeled feature data X.",
          explanation: [
            "Unsupervised Learning operates on feature vectors X with zero ground-truth labels y. Instead of optimizing prediction accuracy against an answer key, algorithms optimize structural objectives like intra-cluster compactness or retained variance.",
            "The two primary pillars in this unit are Clustering (grouping similar observations together so points in the same group are more alike than points across groups) and Dimensionality Reduction (compressing many correlated features into fewer informative components)."
          ],
          intuition:
            "Imagine walking into a library with 10,000 unlabeled books. You group them by topic similarity (Clustering) and summarize each book onto a 2-sentence index card (Dimensionality Reduction).",
          comparisonTable: {
            headers: ["Task", "Input", "Output", "Use Cases"],
            rows: [
              ["Clustering", "Unlabeled matrix X", "Cluster IDs (0, 1, ..., k-1)", "Customer segmentation, anomaly detection"],
              ["Dimensionality Reduction", "High-dim matrix X (p cols)", "Compressed matrix Z (m < p cols)", "2D visualization, noise removal, speedup"]
            ]
          },
          keyPoints: [
            "Feature scaling is essential because distance and variance depend directly on feature units.",
            "Validation is trickier than supervised learning—there is no single 'test accuracy'; you combine internal metrics (Silhouette) with domain inspection."
          ],
          code: `# Unsupervised workflow: Scale -> Fit -> Inspect clusters
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

X_scaled = StandardScaler().fit_transform(X)
labels = KMeans(n_clusters=4, n_init="auto", random_state=42).fit_predict(X_scaled)`,
          simId: "kmeans",
          simTitle: "k-Means Unsupervised Grouping Simulator"
        },
        {
          id: "u3-clustering",
          title: "Clustering Algorithms: k-Means & Hierarchical Clustering",
          summary:
            "Partitioning data via iterative centroid updates (k-Means) vs. building a nested merge tree (Agglomerative Hierarchical Clustering).",
          explanation: [
            "k-Means is a centroid-based partitioning algorithm. You choose k beforehand. It initializes k centroids, assigns each point to its nearest centroid, recomputes each centroid as the mean of its assigned points, and repeats until centroids stabilize (minimizing Within-Cluster Sum of Squares / Inertia).",
            "Hierarchical Clustering (Agglomerative) needs no upfront k. It starts with every point as its own singleton cluster and greedily merges the two closest clusters step-by-step until one giant cluster remains, producing a tree called a Dendrogram.",
            "Linkage criteria define distance between two clusters: Single (closest pair—can chain), Complete (farthest pair—compact spheres), Average, or Ward (minimizes variance increase, most popular)."
          ],
          intuition:
            "k-Means drops k magnets on a table and slides them to the center of their attracted points. Hierarchical Clustering builds a family tree from individual leaves upward—you choose how many clusters you want later by slicing the tree horizontally.",
          formulas: [
            "k-Means Inertia (WCSS) = sum_{c=1}^k sum_{x in C_c} ||x - mu_c||^2",
            "Single Linkage: min d(a,b)  |  Complete: max d(a,b)  |  Average: mean d(a,b)"
          ],
          keyPoints: [
            "k-Means is fast O(n*k*t) and scales to big datasets, but struggles with non-spherical shapes and outliers.",
            "Hierarchical Clustering reveals multi-scale structure via Dendrograms, but costs O(n^2) memory/time—best for small/medium datasets.",
            "Use k-means++ initialization (Scikit-learn default) to avoid poor random centroid starts."
          ],
          code: `from sklearn.cluster import KMeans, AgglomerativeClustering

km = KMeans(n_clusters=3, init="k-means++", n_init="auto", random_state=42).fit(X_scaled)
hc = AgglomerativeClustering(n_clusters=3, linkage="ward").fit(X_scaled)
print("k-Means inertia:", km.inertia_)`,
          simId: "hierarchical",
          simTitle: "Hierarchical Dendrogram & Linkage Simulator"
        },
        {
          id: "u3-cluster-validation",
          title: "Cluster Validation Techniques (Silhouette Score & Elbow Method)",
          summary:
            "Choosing the optimal number of clusters k using Inertia curves (Elbow) and cohesion-vs-separation (Silhouette Score).",
          explanation: [
            "Since k-Means requires specifying k, how do we choose it? The Elbow Method plots Inertia (WCSS) for k = 1, 2, ..., K. Inertia always decreases as k increases (reaching 0 when k = N), so you look for the 'elbow' bend where marginal gain drops sharply.",
            "The Silhouette Score measures how similar a point i is to its own cluster (cohesion a_i) compared to the nearest neighboring cluster (separation b_i). It ranges from -1 (wrong cluster) through 0 (overlapping border) to +1 (dense, well-separated cluster)."
          ],
          intuition:
            "Elbow asks: 'When does adding another cluster stop reducing error meaningfully?' Silhouette asks: 'Are points sitting comfortably inside their own home, far away from the neighbor's fence?'",
          formulas: [
            "Silhouette s(i) = (b(i) - a(i)) / max(a(i), b(i))   in [-1, +1]",
            "a(i) = mean intra-cluster dist  |  b(i) = mean dist to nearest other cluster"
          ],
          keyPoints: [
            "Higher average Silhouette Score (typically > 0.5) indicates well-separated clusters.",
            "Elbow bend can be subjective on smooth real-world curves—always cross-check with Silhouette Score.",
            "Silhouette Score is undefined for k = 1 (needs at least 2 clusters)."
          ],
          code: `from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

for k in range(2, 7):
    km = KMeans(n_clusters=k, n_init="auto", random_state=42).fit(X_scaled)
    sil = silhouette_score(X_scaled, km.labels_)
    print(f"k={k}: Inertia={km.inertia_:.1f}, Silhouette={sil:.3f}")`,
          simId: "clusterValidation",
          simTitle: "Elbow Method & Silhouette Score Lab"
        },
        {
          id: "u3-pca",
          title: "Dimensionality Reduction (Principal Component Analysis - PCA)",
          summary:
            "Projecting high-dimensional correlated features onto orthogonal Principal Components that capture maximum variance.",
          explanation: [
            "Real datasets often have dozens or hundreds of correlated features—causing slow training, overfitting, and impossible visualization. Principal Component Analysis (PCA) linearly transforms correlated features into uncorrelated orthogonal axes called Principal Components (PC1, PC2, ...).",
            "PC1 points along the direction of greatest variance in the standardized data; PC2 is perpendicular to PC1 and captures the greatest remaining variance, and so on. Keeping the top m components retains most information while slashing feature count.",
            "Mathematically, Principal Components are eigenvectors of the covariance matrix, and their corresponding eigenvalues measure the variance explained along each axis."
          ],
          intuition:
            "Suppose you want to photograph a 3D surfboard so its shape is most recognizable in 2D. You don't shoot straight down the nose (everything overlaps); you angle the camera broadside where the spread (variance) is widest. That camera angle is PCA!",
          formulas: [
            "1. Standardize X  ->  2. Covariance Matrix Sigma = (1/(n-1)) X^T X",
            "3. Eigen-decomp: Sigma * v_j = lambda_j * v_j   |   Explained Var Ratio = lambda_j / sum(lambda)"
          ],
          keyPoints: [
            "ALWAYS standardize features (mean=0, std=1) before PCA, otherwise high-scale columns hijack PC1.",
            "Use Explained Variance Ratio (e.g., >= 95% cumulative variance) to pick the number of components.",
            "Trade-off: PCA components are linear combinations of original features, reducing direct human interpretability."
          ],
          code: `from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

X_std = StandardScaler().fit_transform(X)
pca = PCA(n_components=0.95) # keep 95% variance
Z = pca.fit_transform(X_std)
print("Components kept:", pca.n_components_, "Var:", pca.explained_variance_ratio_.round(3))`,
          simId: "pca",
          simTitle: "Interactive 2D -> 1D PCA Projection & Variance Lab"
        },
        {
          id: "u3-case-studies",
          title: "Case Studies on Real-world Data: Customer Segmentation & Market Analysis",
          summary:
            "Applying scaling, PCA, and k-Means end-to-end on Customer Segmentation (RFM / Mall Visitors) and Market Basket Analysis.",
          explanation: [
            "Customer Segmentation groups buyers with shared purchasing behavior so marketing teams can tailor offers. Using features like Annual Income, Spending Score, or RFM (Recency, Frequency, Monetary value), we scale features, pick k via Elbow/Silhouette, run k-Means, and profile each cluster's centroid.",
            "Market Analysis uncovers product affinities and regional/category demand clusters—helping retailers optimize store layouts, bundle promotions, and detect high-value vs. churning cohorts."
          ],
          intuition:
            "Clustering gives numbers (Cluster 0, 1, 2); turning them into business personas ('High-Income Savers', 'VIP Big Spenders', 'Bargain Hunters') is what wins a Capstone presentation!",
          comparisonTable: {
            headers: ["Segment Persona", "Avg Income", "Spending Score", "Recommended Action"],
            rows: [
              ["Cluster 0: VIP Spenders", "High", "High", "Loyalty tiers, early access launches"],
              ["Cluster 1: Careful Wealthy", "High", "Low", "Quality-focused upsells & guarantees"],
              ["Cluster 2: Impulsive Youth", "Low", "High", "Flash deals, BNPL & social promos"],
              ["Cluster 3: Budget Regulars", "Low", "Low", "Value bundles & discount coupons"]
            ]
          },
          keyPoints: [
            "Always inverse-transform or group the original unscaled DataFrame by cluster label to interpret clusters in real units (dollars, age).",
            "Use PCA (2D) to plot high-dimensional customer segments visually.",
            "Combine behavioral RFM features with clustering for actionable retention campaigns."
          ],
          code: `df["cluster"] = kmeans.fit_predict(X_scaled)
# Profile each segment in original business units
profile = df.groupby("cluster")[["age", "annual_income", "spending_score"]].mean().round(1)
print(profile)`,
          simId: "customerSegmentation",
          simTitle: "Customer Segmentation (Income vs. Spending) Case Study"
        }
      ]
    },
    {
      id: "unit-4",
      number: 4,
      title: "Model Evaluation and Data Processing Techniques",
      hours: 10,
      description:
        "Production-grade preprocessing & evaluation: Scaling, Encoding, Train-Test Split, k-Fold CV, Bias-Variance, Imbalanced Data, Pipelines, and Model Saving.",
      topics: [
        {
          id: "u4-feature-scaling",
          title: "Feature Scaling Techniques: Normalization and Standardization",
          summary:
            "Bringing features to comparable scales using Min-Max Normalization [0,1] vs. Z-Score Standardization (mean=0, std=1).",
          explanation: [
            "When one feature is Age (18-70) and another is Salary (20,000-200,000), distance-based algorithms (k-NN, k-Means, SVM), PCA, and gradient descent models become biased toward Salary simply due to units.",
            "Normalization (Min-Max Scaling) rescales every value linearly into [0, 1]. It preserves exact relative distances within bounds, making it great for neural net inputs and bounded features, though it is sensitive to outliers.",
            "Standardization (Z-score Scaling) shifts mean to 0 and scales standard deviation to 1. It has no hard bounds, handles outliers much better, and is the default choice for Linear/Logistic Regression, SVM, and PCA."
          ],
          intuition:
            "Normalization squeezes everyone into a 0-to-100% ruler. Standardization measures everyone in 'how many standard deviations above or below average' they stand.",
          formulas: [
            "Min-Max Normalization: x' = (x - x_min) / (x_max - x_min)   -> [0, 1]",
            "Standardization (Z):   x' = (x - mu) / sigma               -> mean=0, std=1"
          ],
          keyPoints: [
            "Tree-based models (Decision Trees, Random Forest) do NOT need feature scaling; distance/gradient models DO.",
            "Fit the scaler ONLY on X_train (.fit_transform), then apply .transform() to X_test to prevent data leakage.",
            "Use RobustScaler (median & IQR) if your data has severe unremoved outliers."
          ],
          code: `from sklearn.preprocessing import MinMaxScaler, StandardScaler

std_scaler = StandardScaler()
X_train_std = std_scaler.fit_transform(X_train)
X_test_std  = std_scaler.transform(X_test) # NEVER fit on X_test!`,
          simId: "featureScaling",
          simTitle: "Normalization vs. Standardization Distribution Lab"
        },
        {
          id: "u4-encoding",
          title: "Encoding Categorical Variables: One-Hot Encoding & Label Encoding",
          summary:
            "Converting text categories into numeric representations cleanly without introducing fake ordinal rankings.",
          explanation: [
            "ML algorithms expect numerical matrices, not strings like 'Delhi' or 'Gold'. Encoding turns categories into numbers.",
            "Label Encoding (or OrdinalEncoder) maps categories to integers 0, 1, 2, ... Use it ONLY for target labels y or genuinely ordered Ordinal features (Low=0, Med=1, High=2). Using it on nominal features like City tricks linear models into thinking Goa (2) > Delhi (0)!",
            "One-Hot Encoding creates a binary indicator column (0 or 1) for each unique category. Every category sits equidistantly without false ordering. Set drop='first' in linear models to avoid the Dummy Variable Trap (perfect multicollinearity)."
          ],
          intuition:
            "Label Encoding assigns jersey numbers (1, 2, 3)—fine if rank matters, dangerous if a math equation thinks Player #3 is triple Player #1. One-Hot Encoding gives each category its own yes/no light switch.",
          comparisonTable: {
            headers: ["Technique", "Best For", "Pros", "Watch Out For"],
            rows: [
              ["Label / Ordinal", "Target y or ordered categories", "Zero extra columns", "Implies fake order on nominal data"],
              ["One-Hot Encoding", "Nominal features (low cardinality)", "No false ordering", "Explodes columns if 1000+ categories"]
            ]
          },
          keyPoints: [
            "Use handle_unknown='ignore' in OneHotEncoder so unseen categories in production/test don't crash.",
            "For Linear/Logistic Regression, drop='first' prevents redundant columns summing to 1.",
            "High-cardinality columns (e.g., ZIP code) may need Target/Frequency encoding instead of One-Hot."
          ],
          code: `from sklearn.preprocessing import OneHotEncoder, LabelEncoder

ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
X_cat_encoded = ohe.fit_transform(df[["city", "gender"]])

le = LabelEncoder()
y_encoded = le.fit_transform(df["species"])`,
          simId: "encoding",
          simTitle: "Interactive Label vs. One-Hot Encoder"
        },
        {
          id: "u4-train-test-split",
          title: "Train-Test Splitting",
          summary:
            "Holding out an untouched test set to measure true generalization on unseen data, and preventing data leakage.",
          explanation: [
            "If you test a student with the exact questions they memorized last night, 100% score proves memory, not understanding. Train-Test Splitting partitions data into a Training set (typically 70-80%) to fit parameters and a Test set (20-30%) locked in a vault until final evaluation.",
            "When tuning hyperparameters, add a third Validation split (or use Cross-Validation on the training set) so the test set never leaks into model selection decisions.",
            "Use stratify=y for classification so rare classes keep the same proportion in both splits, and chronological splitting (no shuffling!) for time-series data."
          ],
          intuition:
            "Training data = practice workbook. Validation = mock exams to tweak study strategy. Test set = final board exam opened once at the very end.",
          formulas: [
            "Common Splits: 80/20 (Train/Test)  or  70/15/15 (Train/Val/Test)",
            "Rule Zero: Preprocessing statistics (mean, median, vocab) come from Train ONLY."
          ],
          keyPoints: [
            "Always fix random_state (e.g., 42) for reproducible experiments.",
            "Never shuffle time-series data—training on future data to predict the past causes temporal leakage.",
            "Split BEFORE scaling, imputing, or oversampling (SMOTE)."
          ],
          code: `from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)`,
          simId: "trainTestSplit",
          simTitle: "Train / Val / Test Split & Leakage Guard Simulator"
        },
        {
          id: "u4-cross-validation",
          title: "Cross-validation Techniques (k-Fold Cross-Validation)",
          summary:
            "Evaluating model stability across k rotating validation folds instead of relying on a single lucky or unlucky split.",
          explanation: [
            "A single train-test split can mislead on small/medium datasets: what if easy samples happened to land in the test split? k-Fold Cross-Validation splits the training data into k equal folds (typically k=5 or 10).",
            "It runs k training rounds: in round i, fold i acts as the validation set while the remaining k-1 folds train the model. Averaging the k validation scores (and inspecting their standard deviation) yields a far more reliable generalization estimate.",
            "Stratified k-Fold preserves class percentages inside every fold, making it the default for classification."
          ],
          intuition:
            "Instead of judging a cricket batter on one match, k-Fold runs a 5-match series where every pitch gets a turn, then reports the average and consistency.",
          formulas: [
            "CV Score = (1/k) * sum_{j=1}^k Score(Fold_j)",
            "Variants: k-Fold, StratifiedKFold (classification), Leave-One-Out (LOOCV)"
          ],
          keyPoints: [
            "k=5 or k=10 offers the best bias-variance balance for error estimation.",
            "Cross-validation evaluates a modeling pipeline/hyperparameter choice—after picking the winner, retrain on all training data and test once on the holdout test set.",
            "Wrap preprocessing inside a Pipeline before calling cross_val_score() to avoid leakage across folds."
          ],
          code: `from sklearn.model_selection import StratifiedKFold, cross_val_score

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1")
print(f"CV F1: {scores.mean():.3f} +/- {scores.std():.3f}")`,
          simId: "crossValidation",
          simTitle: "Interactive k-Fold Cross-Validation Animator"
        },
        {
          id: "u4-bias-variance",
          title: "Understanding Bias and Variance",
          summary:
            "Diagnosing Underfitting (High Bias) vs. Overfitting (High Variance) and navigating the Bias-Variance Tradeoff.",
          explanation: [
            "Prediction error decomposes into Bias^2 + Variance + Irreducible Noise. Bias is error from overly simplistic assumptions (fitting a straight line to a parabola)—causing Underfitting where both train and test errors are high.",
            "Variance is sensitivity to tiny fluctuations in the training set (fitting a degree-12 wiggly polynomial through noisy points)—causing Overfitting where training error is tiny but test error explodes.",
            "As model complexity rises, Bias drops and Variance rises, producing the classic U-shaped test error curve. The sweet spot minimizes total test error."
          ],
          intuition:
            "High Bias = rigid archer who misses the bullseye consistently in the same direction (underfitting). High Variance = shaky archer whose arrows scatter wildly around the target (overfitting).",
          formulas: [
            "Expected Test Error = Bias^2 + Variance + Irreducible Noise (sigma^2)",
            "Underfit: High Train Error, High Test Error | Overfit: Low Train Error, High Test Error"
          ],
          keyPoints: [
            "Fix High Bias (Underfitting): add better features, use a more flexible model, reduce regularization.",
            "Fix High Variance (Overfitting): collect more data, add regularization (L1/L2), prune/simplify model, use CV.",
            "Always compare Training vs. Validation error side by side to diagnose which regime you are in."
          ],
          code: `# Compare Train vs Test error across polynomial degrees
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge

for deg in [1, 3, 10]:
    pipe = make_pipeline(PolynomialFeatures(deg), Ridge(alpha=0.1))
    pipe.fit(X_train, y_train)
    print(f"deg={deg}: train_R2={pipe.score(X_train, y_train):.3f}, test_R2={pipe.score(X_test, y_test):.3f}")`,
          simId: "biasVariance",
          simTitle: "Bias-Variance Tradeoff & Polynomial Fit Lab"
        },
        {
          id: "u4-imbalanced-data",
          title: "Handling Imbalanced Data",
          summary:
            "Addressing skewed class ratios (fraud, rare diseases) with class weights, oversampling (SMOTE), undersampling, and right metrics.",
          explanation: [
            "When 98% of transactions are legitimate and 2% are fraud, a lazy classifier predicting 'legitimate' 100% of the time achieves 98% accuracy while failing completely.",
            "To solve class imbalance: (1) Switch metrics to Precision, Recall, F1, and PR-AUC; (2) Use class_weight='balanced' so minority errors penalize loss proportionally more; (3) Resample ONLY the training set via Random Undersampling (shrinks majority) or Oversampling / SMOTE (synthesizes realistic minority neighbors)."
          ],
          intuition:
            "If a textbook has 99 pages on dogs and 1 page on cats, a student ignores cats. Oversampling/SMOTE prints extra cat examples; class_weight='balanced' makes cat questions worth 99x more marks on the quiz.",
          comparisonTable: {
            headers: ["Technique", "How It Works", "Pros / Cons"],
            rows: [
              ["class_weight='balanced'", "Weights loss inversely to class freq", "Fast, zero synthetic noise, no data loss"],
              ["SMOTE Oversampling", "Interpolates synthetic minority points", "Keeps all majority data; risk of noise if applied before split"],
              ["Random Undersampling", "Drops excess majority samples", "Fast training; loses potentially useful majority info"]
            ]
          },
          keyPoints: [
            "NEVER apply SMOTE before train_test_split—synthetic minority points will leak into the test evaluation!",
            "Always keep the test set in its natural imbalanced real-world distribution.",
            "Threshold tuning (moving cutoff from 0.5) is often the cleanest post-training lever."
          ],
          code: `from sklearn.linear_model import LogisticRegression
# Option A: Cost-sensitive learning (cleanest built-in method)
clf = LogisticRegression(class_weight="balanced").fit(X_train, y_train)

# Option B: SMOTE inside imblearn Pipeline (never on X_test!)
# from imblearn.over_sampling import SMOTE`,
          simId: "imbalancedData",
          simTitle: "Class Imbalance, SMOTE & Class-Weight Simulator"
        },
        {
          id: "u4-pipelines",
          title: "Introduction to Pipelines in Scikit-learn",
          summary:
            "Chaining preprocessing steps (imputation, scaling, encoding) with an estimator into one leak-proof, reproducible object.",
          explanation: [
            "Manual preprocessing (scaling train, transforming test, encoding separately) is error-prone and easily leaks validation statistics during Cross-Validation.",
            "Scikit-learn's Pipeline bundles sequential transformers and a final estimator into a single object with .fit() and .predict(). ColumnTransformer extends this to apply different transformations to numeric vs. categorical columns simultaneously.",
            "When passed to cross_val_score() or GridSearchCV(), Pipeline guarantees every fold fits its imputer/scaler/encoder strictly on that fold's training split."
          ],
          intuition:
            "A Pipeline is an automated factory assembly line: raw DataFrame goes in one end, clean scaled/encoded predictions come out the other—impossible to forget a step in production.",
          formulas: [
            "ColumnTransformer([ ('num', num_pipe, num_cols), ('cat', cat_pipe, cat_cols) ])",
            "Pipeline([ ('prep', preprocessor), ('model', estimator) ])"
          ],
          keyPoints: [
            "Eliminates train-test and CV data leakage by design.",
            "Simplifies deployment: save ONE pipeline object instead of 5 separate scalers/encoders.",
            "Supports hyperparameter tuning across preprocessing + model steps together (e.g., model__n_neighbors)."
          ],
          code: `from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

num_pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
cat_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))])

prep = ColumnTransformer([("num", num_pipe, ["age", "income"]), ("cat", cat_pipe, ["city"])])
full_pipe = Pipeline([("prep", prep), ("clf", RandomForestClassifier(random_state=42))])
full_pipe.fit(X_train, y_train)`,
          simId: "sklearnPipeline",
          simTitle: "Interactive Scikit-learn Pipeline Builder"
        },
        {
          id: "u4-model-saving",
          title: "Saving and Loading Models",
          summary:
            "Persisting trained models and pipelines to disk with joblib or pickle so predictions run instantly without retraining.",
          explanation: [
            "Training an ML model can take minutes or hours, but once trained, its learned parameters (weights, trees, scaler means) can be serialized to disk and reloaded in milliseconds inside a web API or batch script.",
            "Python's built-in pickle works for general objects, while joblib is preferred in Scikit-learn because it efficiently compresses large NumPy weight arrays.",
            "Always save the complete Pipeline (preprocessing + model) together, record library versions (requirements.txt), and never unpickle untrusted files from unknown sources."
          ],
          intuition:
            "Saving a model is like baking a cake once and freezing slices—you don't re-bake from raw flour (retrain on CSV) every time a user clicks 'Predict' on your website.",
          comparisonTable: {
            headers: ["Tool", "Pros", "Best Practice"],
            rows: [
              ["joblib", "Fast on large NumPy arrays, supports compression", "Default choice for Scikit-learn Pipelines"],
              ["pickle", "Built into Python stdlib", "Fine for small pure-Python dicts/models"],
              ["ONNX", "Cross-language & ultra-low latency serving", "When deploying Python models to C++/JS/mobile"]
            ]
          },
          keyPoints: [
            "Save the entire Pipeline, not just the final classifier—otherwise raw user inputs won't be scaled/encoded identically!",
            "Verify reloaded model predictions match the original model on a sanity sample.",
            "Security warning: pickle/joblib files can execute arbitrary code on load—only load trusted artifacts."
          ],
          code: `import joblib

# Save entire fitted pipeline
joblib.dump(full_pipe, "capstone_model.joblib", compress=3)

# Later in API / production script:
loaded_model = joblib.load("capstone_model.joblib")
prediction = loaded_model.predict(new_customer_df)`,
          simId: "modelPersistence",
          simTitle: "Model Serialization & Inference Latency Simulator"
        }
      ]
    }
  ],
  quiz: [
    {
      q: "Which imputation strategy is safest for a numeric column with strong right skew and extreme outliers?",
      options: ["Mean imputation", "Median imputation", "Zero-filling", "Label encoding"],
      answer: 1,
      explain: "Median is robust to extreme outliers, whereas the Mean gets pulled heavily toward skewed tails."
    },
    {
      q: "On a dataset with 99% legitimate and 1% fraud transactions, why is Accuracy a poor evaluation metric?",
      options: [
        "Accuracy cannot be computed for binary classes",
        "Predicting 'legitimate' for every row scores 99% while catching 0% of fraud",
        "Accuracy requires feature scaling",
        "Accuracy only works for regression"
      ],
      answer: 1,
      explain: "High class imbalance makes naive majority-class guessing look artificially accurate; Precision, Recall, and F1 reveal minority-class failure."
    },
    {
      q: "What is the main risk of calling StandardScaler().fit_transform(X) BEFORE train_test_split()?",
      options: [
        "Model training takes twice as long",
        "Data leakage: test-set mean and variance leak into training preprocessing",
        "One-hot encoding stops working",
        "PCA eigenvalues become negative"
      ],
      answer: 1,
      explain: "Fitting scalers or imputers on the full dataset leaks test distribution statistics into training, inflating test metrics."
    },
    {
      q: "Which metric penalizes a few very large regression errors more heavily than MAE?",
      options: ["R-squared", "RMSE", "F1-score", "Silhouette score"],
      answer: 1,
      explain: "RMSE squares residuals before averaging, giving large errors disproportionately higher weight than MAE."
    },
    {
      q: "In k-Means clustering, what does a Silhouette Score close to +1 indicate?",
      options: [
        "Points are poorly assigned to the wrong cluster",
        "Too few dimensions in PCA",
        "Points are dense inside their cluster and well-separated from neighboring clusters",
        "The model is overfitting training labels"
      ],
      answer: 2,
      explain: "Silhouette score s(i) = (b-a)/max(a,b) approaches +1 when intra-cluster distance (a) is much smaller than nearest-cluster distance (b)."
    },
    {
      q: "Why should you avoid Label Encoding on a nominal feature like City = ['Delhi', 'Goa', 'Pune'] for Linear Regression?",
      options: [
        "It creates too many columns",
        "It imposes a false numerical ordering (Pune > Goa > Delhi)",
        "It deletes missing values",
        "It converts regression into classification"
      ],
      answer: 1,
      explain: "Linear models multiply weights by integer codes, falsely assuming ordered arithmetic relationships between nominal cities. Use One-Hot Encoding."
    },
    {
      q: "Your model achieves 99% training accuracy but only 62% validation accuracy. Which regime is this?",
      options: [
        "High Bias (Underfitting)",
        "High Variance (Overfitting)",
        "Optimal Generalization",
        "Perfect Data Leakage"
      ],
      answer: 1,
      explain: "Near-perfect training performance paired with poor validation performance is the classic signature of High Variance (Overfitting)."
    },
    {
      q: "Why do we wrap preprocessing steps inside a Scikit-learn Pipeline before running k-Fold Cross-Validation?",
      options: [
        "To convert unsupervised models into supervised ones",
        "To ensure imputers/scalers fit independently inside each CV training fold without leaking validation folds",
        "To replace joblib when saving models",
        "To increase the number of features"
      ],
      answer: 1,
      explain: "Pipeline guarantees every CV fold runs fit_transform() strictly on that fold's training indices and transform() on its validation indices."
    }
  ]
};
