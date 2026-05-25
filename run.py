import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from src.preprocess import preprocess_data
from src.train import train_knn, train_nb
from src.evaluate import evaluate_model, cross_validate
from src.predict import predict_crop

DATA_PATH = "data/raw/Crop_recommendation.csv"

(
    df,
    X_train,
    X_test,
    y_train,
    y_test,
    X_train_scaled,
    X_test_scaled,
    scaler,
    encoder
) = preprocess_data(DATA_PATH)

# Feature Distribution Visualization
sns.set_style("whitegrid")

features = df.drop('label', axis=1).columns

plt.figure(figsize=(15, 10))

for i, col in enumerate(features, 1):

    plt.subplot(3, 3, i)

    sns.histplot(
        data=df,
        x=col,
        kde=True,
        bins=25,
        color='#2E8B57',
        alpha=0.75
    )

    plt.title(col)

plt.tight_layout()

plt.savefig(
    'reports/figures/feature_distribution.png'
)

plt.close()

# Correlation Heatmap
plt.figure(figsize=(11, 8))

sns.heatmap(
    df.drop('label', axis=1).corr(),
    annot=True,
    fmt='.2f',
    cmap='YlGnBu'
)

plt.title('Feature Correlation Heatmap')

plt.tight_layout()

plt.savefig(
    'reports/figures/correlation_heatmap.png'
)

plt.close()

# Before Scaling
plt.figure(figsize=(14,6))

sns.boxplot(data=X_train)

plt.xticks(rotation=45)

plt.title('Before Scaling')

plt.tight_layout()

plt.savefig(
    'reports/figures/before_scaling.png'
)

plt.close()

# After Scaling
plt.figure(figsize=(14,6))

sns.boxplot(
    data=pd.DataFrame(
        X_train_scaled,
        columns=X_train.columns
    )
)

plt.xticks(rotation=45)

plt.title('After Standardization')

plt.tight_layout()

plt.savefig(
    'reports/figures/after_scaling.png'
)

plt.close()

# Train Models
knn_model = train_knn(
    X_train_scaled,
    y_train
)

nb_model = train_nb(
    X_train,
    y_train
)

# Evaluate
knn_accuracy = evaluate_model(
    knn_model,
    X_test_scaled,
    y_test,
    "KNN",
    encoder
)

nb_accuracy = evaluate_model(
    nb_model,
    X_test,
    y_test,
    "GaussianNB",
    encoder
)

# Model Comparison Chart

models = ['KNN', 'GaussianNB']

accuracies = [
    knn_accuracy * 100,
    nb_accuracy * 100
]

plt.figure(figsize=(8,6))

bars = plt.bar(
    models,
    accuracies
)

plt.ylim(90, 100)

plt.ylabel('Accuracy (%)')

plt.title(
    'Model Accuracy Comparison',
    fontsize=16,
    fontweight='bold'
)

for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width()/2,
        height + 0.2,
        f'{height:.2f}%',
        ha='center',
        fontsize=12,
        fontweight='bold'
    )

plt.tight_layout()

plt.savefig(
    'reports/figures/model_comparison.png',
    dpi=300
)

plt.close()

# Cross Validation
knn_cv = cross_validate(
    knn_model,
    X_train_scaled,
    y_train
)

nb_cv = cross_validate(
    nb_model,
    X_train,
    y_train
)

print("KNN CV Score:", knn_cv)
print("NB CV Score:", nb_cv)

# Save Models
joblib.dump(knn_model, 'models/knn_model.pkl')
joblib.dump(nb_model, 'models/gaussian_nb.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(encoder, 'models/label_encoder.pkl')

# Prediction Example
new_data = pd.DataFrame(
    [[90, 42, 43, 21, 82, 6.5, 202]],
    columns=[
        "N",
        "P",
        "K",
        "temperature",
        "humidity",
        "ph",
        "rainfall"
    ]
)

prediction = predict_crop(
    knn_model,
    scaler,
    encoder,
    new_data
)

print("Predicted Crop:", prediction)
