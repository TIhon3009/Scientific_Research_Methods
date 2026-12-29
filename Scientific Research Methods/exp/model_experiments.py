"""Cross-validated model selection and one-time holdout evaluation."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


TARGET_ORDER = (
    'Optimal Recovery',
    'Mild Deficit',
    'Moderate Debt',
    'Severe Sleep Debt',
)

GENERATOR_LINKED_FEATURES = {
    'primary_bedtime_app',
    'screen_brightness_pct',
    'blue_light_filter_active',
}

EXCLUDED_PREDICTOR_FEATURES = {
    'user_id',
    'sleep_debt_category',
    'sleep_latency_min',
    'total_sleep_hours',
    'deep_sleep_pct',
    'rem_sleep_pct',
    'morning_alarm_snoozes',
    'next_day_fatigue_score',
}


def _macro_f1_scorer(estimator, X, y):
    predictions = estimator.predict(X)
    return f1_score(
        y,
        predictions,
        labels=TARGET_ORDER,
        average='macro',
        zero_division=0,
    )


CV_SCORING = {
    'Accuracy': 'accuracy',
    'Precision': make_scorer(
        precision_score, average='macro', zero_division=0
    ),
    'Recall': make_scorer(
        recall_score, average='macro', zero_division=0
    ),
    'Macro-F1': _macro_f1_scorer,
}


def get_experiments(df):
    phone_features = [
        'bedtime_phone_minutes',
        'primary_bedtime_app',
        'screen_brightness_pct',
        'blue_light_filter_active',
    ]
    lifestyle_features = [
        'caffeine_post_5pm_mg',
        'physical_activity_min',
        'chronotype',
    ]
    experiments = {
        'TN1 - Dien thoai': phone_features,
        'TN2 - Thoi quen': lifestyle_features,
        'TN3 - Ket hop': phone_features + lifestyle_features,
        'TN4 - Ket hop bo bien duoc neu trong co che mo phong': [
            'bedtime_phone_minutes',
            *lifestyle_features,
        ],
    }

    missing_features = sorted({
        feature
        for features in experiments.values()
        for feature in features
        if feature not in df.columns
    })
    if missing_features:
        raise KeyError(f'Thiếu cột đặc trưng bắt buộc: {missing_features}')

    excluded_features = sorted({
        feature
        for features in experiments.values()
        for feature in features
        if feature in EXCLUDED_PREDICTOR_FEATURES
    })
    if excluded_features:
        raise ValueError(
            'Không dùng ID hoặc chỉ số giấc ngủ có nguy cơ rò rỉ nhãn làm '
            f'đặc trưng: {excluded_features}'
        )

    return experiments


def _validate_target_values(*targets):
    observed_targets = {
        value
        for target in targets
        for value in pd.Series(target).dropna().unique()
    }
    unexpected_targets = sorted(observed_targets.difference(TARGET_ORDER))
    if unexpected_targets:
        raise ValueError(
            f'Nhãn mục tiêu chưa được định nghĩa thứ tự: {unexpected_targets}'
        )


def _model_templates(random_state):
    return {
        'Logistic Regression': LogisticRegression(
            max_iter=2000,
            class_weight=None,
        ),
        'Decision Tree': DecisionTreeClassifier(
            random_state=random_state,
            class_weight=None,
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
            class_weight=None,
            n_jobs=-1,
        ),
    }


def _tuning_parameter_grids():
    return {
        'Logistic Regression': {
            'model__C': [0.1, 1.0, 10.0, 100.0],
        },
        'Decision Tree': {
            'model__max_depth': [None, 5, 10],
            'model__min_samples_leaf': [1, 5],
        },
        'Random Forest': {
            'model__n_estimators': [100, 200],
            'model__max_depth': [None, 10],
            'model__min_samples_leaf': [1, 3],
        },
    }


def _create_pipeline(X_train, model_template):
    numeric_features = X_train.select_dtypes(include=np.number).columns.tolist()
    categorical_features = X_train.select_dtypes(exclude=np.number).columns.tolist()

    numeric_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])
    categorical_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore')),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ('numeric', numeric_pipeline, numeric_features),
        ('categorical', categorical_pipeline, categorical_features),
    ])

    return Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', clone(model_template)),
    ])


def _summarize_cross_validation(estimator, X_train, y_train, cv):
    scores = cross_validate(
        estimator,
        X_train,
        y_train,
        scoring=CV_SCORING,
        cv=cv,
        n_jobs=1,
        error_score='raise',
        return_train_score=False,
    )
    summary = {}
    for metric in CV_SCORING:
        values = scores[f'test_{metric}']
        summary[f'{metric}_mean'] = float(np.mean(values))
        summary[f'{metric}_std'] = float(np.std(values, ddof=1))
    return summary


def cross_validate_experiments(
    df,
    experiments,
    train_indices,
    y_train,
    random_state=42,
    n_splits=5,
):
    if n_splits < 2:
        raise ValueError('n_splits phải từ 2 trở lên.')

    class_counts = pd.Series(y_train).value_counts()
    if class_counts.empty or class_counts.min() < n_splits:
        raise ValueError(
            'Mỗi lớp trong tập huấn luyện cần có ít nhất '
            f'{n_splits} mẫu để chạy StratifiedKFold.'
        )

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    templates = _model_templates(random_state)
    rows = []

    for experiment_name, features in experiments.items():
        X_train = df.loc[train_indices, features]
        for model_name, model_template in templates.items():
            pipeline = _create_pipeline(X_train, model_template)
            rows.append({
                'Experiment': experiment_name,
                'Model': model_name,
                **_summarize_cross_validation(
                    pipeline, X_train, y_train, cv
                ),
            })

    baseline_scores = _summarize_cross_validation(
        DummyClassifier(strategy='prior'),
        np.zeros((len(y_train), 1)),
        y_train,
        cv,
    )
    rows.append({
        'Experiment': 'Baseline',
        'Model': 'Dummy (prior)',
        **baseline_scores,
    })

    cv_results = pd.DataFrame(rows)
    cv_results['CV_Folds'] = n_splits
    cv_results['Random_State'] = random_state
    candidates = cv_results.loc[cv_results['Experiment'] != 'Baseline']
    selected_row = candidates.sort_values(
        ['Accuracy_mean', 'Accuracy_std'],
        ascending=[False, True],
        kind='mergesort',
    ).iloc[0]
    selection = {
        'Experiment': selected_row['Experiment'],
        'Model': selected_row['Model'],
    }
    return cv_results, selection


def evaluate_selected_experiment(
    df,
    experiments,
    selection,
    train_indices,
    test_indices,
    y_train,
    y_test,
    random_state=42,
):
    _validate_target_values(y_train, y_test)
    experiment_name = selection['Experiment']
    model_name = selection['Model']
    features = experiments[experiment_name]
    model_template = _model_templates(random_state)[model_name]

    X_train = df.loc[train_indices, features]
    X_test = df.loc[test_indices, features]
    final_model = _create_pipeline(X_train, model_template)
    final_model.fit(X_train, y_train)
    predictions = final_model.predict(X_test)
    per_class_report = classification_report(
        y_test,
        predictions,
        labels=TARGET_ORDER,
        output_dict=True,
        zero_division=0,
    )
    return final_model, predictions, per_class_report


def evaluate_prior_baseline(y_train, y_test):
    _validate_target_values(y_train, y_test)
    baseline = DummyClassifier(strategy='prior')
    baseline.fit(np.zeros((len(y_train), 1)), y_train)
    predictions = baseline.predict(np.zeros((len(y_test), 1)))
    per_class_report = classification_report(
        y_test,
        predictions,
        labels=TARGET_ORDER,
        output_dict=True,
        zero_division=0,
    )
    return predictions, per_class_report


def tune_selected_experiment(
    df,
    experiments,
    selection,
    train_indices,
    test_indices,
    y_train,
    y_test,
    random_state=42,
    n_splits=3,
):
    if n_splits < 2:
        raise ValueError('n_splits phải từ 2 trở lên.')
    class_counts = pd.Series(y_train).value_counts()
    if class_counts.empty or class_counts.min() < n_splits:
        raise ValueError(
            'Mỗi lớp trong tập huấn luyện cần có ít nhất '
            f'{n_splits} mẫu để chạy StratifiedKFold.'
        )
    _validate_target_values(y_train, y_test)

    experiment_name = selection['Experiment']
    model_name = selection['Model']
    features = experiments[experiment_name]
    X_train = df.loc[train_indices, features]
    X_test = df.loc[test_indices, features]
    pipeline = _create_pipeline(
        X_train,
        _model_templates(random_state)[model_name],
    )
    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    search = GridSearchCV(
        pipeline,
        param_grid=_tuning_parameter_grids()[model_name],
        scoring=CV_SCORING['Accuracy'],
        cv=cv,
        n_jobs=1,
        error_score='raise',
        return_train_score=False,
        refit=True,
    )
    search.fit(X_train, y_train)
    predictions = search.predict(X_test)
    per_class_report = classification_report(
        y_test,
        predictions,
        labels=TARGET_ORDER,
        output_dict=True,
        zero_division=0,
    )
    return (
        search.best_estimator_,
        predictions,
        per_class_report,
        search.best_params_,
        float(search.best_score_),
    )


def summarize_predictions(y_true, y_pred):
    y_true = pd.Series(y_true).reset_index(drop=True)
    y_pred = pd.Series(y_pred).reset_index(drop=True)
    if y_true.empty or len(y_true) != len(y_pred):
        raise ValueError('y_true và y_pred phải có cùng độ dài khác 0.')
    _validate_target_values(y_true, y_pred)

    rank = {label: index for index, label in enumerate(TARGET_ORDER)}
    confusion = confusion_matrix(y_true, y_pred, labels=TARGET_ORDER)
    return {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision_macro': precision_score(
            y_true, y_pred, labels=TARGET_ORDER, average='macro',
            zero_division=0,
        ),
        'Recall_macro': recall_score(
            y_true, y_pred, labels=TARGET_ORDER, average='macro',
            zero_division=0,
        ),
        'Macro-F1': f1_score(
            y_true, y_pred, labels=TARGET_ORDER, average='macro',
            zero_division=0,
        ),
        'Ordinal_MAE': float(np.mean([
            abs(rank[actual] - rank[predicted])
            for actual, predicted in zip(y_true, y_pred)
        ])),
        'Quadratic_Weighted_Kappa': cohen_kappa_score(
            y_true,
            y_pred,
            labels=TARGET_ORDER,
            weights='quadratic',
        ),
        'Confusion_Matrix': confusion,
    }


def stratified_bootstrap_intervals(
    y_true,
    y_pred,
    n_bootstrap=1000,
    confidence_level=0.95,
    random_state=42,
):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.size == 0 or y_true.size != y_pred.size:
        raise ValueError('y_true và y_pred phải có cùng độ dài khác 0.')
    if n_bootstrap < 2:
        raise ValueError('n_bootstrap phải từ 2 trở lên.')
    if not 0 < confidence_level < 1:
        raise ValueError('confidence_level phải nằm trong khoảng (0, 1).')
    _validate_target_values(y_true, y_pred)

    present_labels = [
        label for label in TARGET_ORDER if np.any(y_true == label)
    ]
    class_indices = [
        np.flatnonzero(y_true == label) for label in present_labels
    ]
    metric_samples = {
        'Macro-F1': [],
        **{
            f'{label}_{metric}': []
            for label in present_labels
            for metric in ('Precision', 'Recall')
        },
    }
    random = np.random.default_rng(random_state)

    for _ in range(n_bootstrap):
        sampled_indices = np.concatenate([
            random.choice(indices, size=len(indices), replace=True)
            for indices in class_indices
        ])
        confusion = confusion_matrix(
            y_true[sampled_indices],
            y_pred[sampled_indices],
            labels=present_labels,
        ).astype(float)
        true_support = confusion.sum(axis=1)
        predicted_support = confusion.sum(axis=0)
        true_positive = np.diag(confusion)
        recall = np.divide(
            true_positive,
            true_support,
            out=np.zeros_like(true_positive),
            where=true_support != 0,
        )
        precision = np.divide(
            true_positive,
            predicted_support,
            out=np.zeros_like(true_positive),
            where=predicted_support != 0,
        )
        f1 = np.divide(
            2 * precision * recall,
            precision + recall,
            out=np.zeros_like(precision),
            where=(precision + recall) != 0,
        )
        metric_samples['Macro-F1'].append(float(np.mean(f1)))
        for index, label in enumerate(present_labels):
            metric_samples[f'{label}_Precision'].append(
                float(precision[index])
            )
            metric_samples[f'{label}_Recall'].append(float(recall[index]))

    tail_probability = (1 - confidence_level) / 2
    return {
        metric: (
            float(np.quantile(values, tail_probability)),
            float(np.quantile(values, 1 - tail_probability)),
        )
        for metric, values in metric_samples.items()
    }
