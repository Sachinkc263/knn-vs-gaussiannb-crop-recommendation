import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

from sklearn.model_selection import cross_val_score


def evaluate_model(
    model,
    X_test,
    y_test,
    model_name,
    encoder
):

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(f"\n{model_name} Accuracy:", accuracy)

    print(classification_report(y_test, predictions))

    # Decode class labels
    labels = encoder.inverse_transform(
        sorted(set(y_test))
    )

    # Confusion Matrix
    cm = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(18, 14))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='YlGnBu',
        linewidths=0.5,
        linecolor='white',
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
        square=True,
        annot_kws={"size": 8}
    )
    
    plt.title(
        f'{model_name} Confusion Matrix',
        fontsize=20,
        fontweight='bold',
        pad=20
    )

    plt.xlabel(
        'Predicted Label',
        fontsize=14,
        fontweight='bold'
    )

    plt.ylabel(
        'Actual Label',
        fontsize=14,
        fontweight='bold'
    )

    plt.xticks(
        rotation=45,
        ha='right',
        fontsize=9
    )

    plt.yticks(
        rotation=0,
        fontsize=9
    )

    plt.tight_layout()

    plt.savefig(
        f'reports/figures/{model_name.lower()}_confusion_matrix.png',
        dpi=300,
        bbox_inches='tight'
    )
    
    plt.close()

    return accuracy


def cross_validate(model, X_train, y_train):

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring='accuracy'
    )

    return scores.mean()