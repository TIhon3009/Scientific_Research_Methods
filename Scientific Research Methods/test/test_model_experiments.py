import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from exp.model_experiments import (
    EXCLUDED_PREDICTOR_FEATURES,
    GENERATOR_LINKED_FEATURES,
    cross_validate_experiments,
    evaluate_prior_baseline,
    evaluate_selected_experiment,
    get_experiments,
    stratified_bootstrap_intervals,
    summarize_predictions,
    tune_selected_experiment,
)

@pytest.fixture
def sample_data():
    random = np.random.default_rng(42)
    labels = np.repeat([
        'Optimal Recovery',
        'Mild Deficit',
        'Moderate Debt',
        'Severe Sleep Debt',
    ], 30)
    random.shuffle(labels)
    return pd.DataFrame({
        'bedtime_phone_minutes': random.integers(0, 180, len(labels)),
        'primary_bedtime_app': random.choice(
            ['Video', 'Social', 'Other'], len(labels)
        ),
        'screen_brightness_pct': random.integers(10, 100, len(labels)),
        'blue_light_filter_active': random.integers(0, 2, len(labels)),
        'caffeine_post_5pm_mg': random.integers(0, 250, len(labels)),
        'physical_activity_min': random.integers(0, 120, len(labels)),
        'chronotype': random.choice(
            ['Early', 'Intermediate', 'Late'], len(labels)
        ),
        'user_id': [f'USR-{index:04d}' for index in range(len(labels))],
        'sleep_latency_min': random.integers(0, 100, len(labels)),
        'total_sleep_hours': random.uniform(2, 10, len(labels)),
        'deep_sleep_pct': random.uniform(0, 40, len(labels)),
        'rem_sleep_pct': random.uniform(0, 40, len(labels)),
        'morning_alarm_snoozes': random.integers(0, 10, len(labels)),
        'next_day_fatigue_score': random.uniform(1, 10, len(labels)),
        'sleep_debt_category': labels,
    })


def test_missing_feature_is_reported(sample_data):
    with pytest.raises(KeyError, match='chronotype'):
        get_experiments(sample_data.drop(columns='chronotype'))


def test_model_features_exclude_ids_and_sleep_outcomes(sample_data):
    experiments = get_experiments(sample_data)
    selected_features = {
        feature
        for features in experiments.values()
        for feature in features
    }

    assert selected_features.isdisjoint(EXCLUDED_PREDICTOR_FEATURES)
    ablation_features = set(
        experiments['TN4 - Ket hop bo bien duoc neu trong co che mo phong']
    )
    assert ablation_features.isdisjoint(GENERATOR_LINKED_FEATURES)
    assert 'bedtime_phone_minutes' in ablation_features


def test_selection_uses_cross_validation_and_reports_holdout_by_class(sample_data):
    experiments = get_experiments(sample_data)
    train_indices, test_indices = train_test_split(
        sample_data.index,
        test_size=0.25,
        random_state=42,
        stratify=sample_data['sleep_debt_category'],
    )
    y_train = sample_data.loc[train_indices, 'sleep_debt_category']
    y_test = sample_data.loc[test_indices, 'sleep_debt_category']

    cv_results, selection = cross_validate_experiments(
        sample_data,
        experiments,
        train_indices,
        y_train,
        random_state=42,
        n_splits=3,
    )
    _, predictions, class_report = evaluate_selected_experiment(
        sample_data,
        experiments,
        selection,
        train_indices,
        test_indices,
        y_train,
        y_test,
        random_state=42,
    )

    assert len(cv_results) == 13
    assert (cv_results['Experiment'] == 'Baseline').sum() == 1
    assert selection['Experiment'] != 'Baseline'
    assert {'Macro-F1_mean', 'Macro-F1_std'}.issubset(cv_results.columns)
    candidates = cv_results.loc[cv_results['Experiment'] != 'Baseline']
    expected = candidates.sort_values(
        ['Accuracy_mean', 'Accuracy_std'],
        ascending=[False, True],
        kind='mergesort',
    ).iloc[0]
    assert selection == {
        'Experiment': expected['Experiment'],
        'Model': expected['Model'],
    }
    assert len(predictions) == len(test_indices)
    assert class_report['macro avg']['support'] == len(test_indices)
    assert 'Severe Sleep Debt' in class_report


def test_holdout_metrics_include_baseline_ordinal_score_and_intervals(sample_data):
    train_indices, test_indices = train_test_split(
        sample_data.index,
        test_size=0.25,
        random_state=42,
        stratify=sample_data['sleep_debt_category'],
    )
    y_train = sample_data.loc[train_indices, 'sleep_debt_category']
    y_test = sample_data.loc[test_indices, 'sleep_debt_category']
    baseline_predictions, baseline_report = evaluate_prior_baseline(
        y_train, y_test
    )

    metrics = summarize_predictions(y_test, baseline_predictions)
    intervals = stratified_bootstrap_intervals(
        y_test,
        baseline_predictions,
        n_bootstrap=40,
        random_state=42,
    )

    assert len(baseline_predictions) == len(y_test)
    assert baseline_report['macro avg']['support'] == len(y_test)
    assert 0 <= metrics['Ordinal_MAE'] <= 3
    assert 'Quadratic_Weighted_Kappa' in metrics
    assert intervals == stratified_bootstrap_intervals(
        y_test,
        baseline_predictions,
        n_bootstrap=40,
        random_state=42,
    )
    assert 0 <= intervals['Macro-F1'][0] <= intervals['Macro-F1'][1] <= 1
    assert 'Severe Sleep Debt_Recall' in intervals


def test_selected_model_tuning_uses_training_rows_only(sample_data):
    experiments = get_experiments(sample_data)
    train_indices, test_indices = train_test_split(
        sample_data.index,
        test_size=0.25,
        random_state=42,
        stratify=sample_data['sleep_debt_category'],
    )
    y_train = sample_data.loc[train_indices, 'sleep_debt_category']
    y_test = sample_data.loc[test_indices, 'sleep_debt_category']

    _, predictions, class_report, best_params, cv_score = tune_selected_experiment(
        sample_data,
        experiments,
        {
            'Experiment': 'TN2 - Thoi quen',
            'Model': 'Logistic Regression',
        },
        train_indices,
        test_indices,
        y_train,
        y_test,
        random_state=42,
        n_splits=3,
    )

    assert len(predictions) == len(test_indices)
    assert class_report['macro avg']['support'] == len(test_indices)
    assert set(best_params) == {'model__C'}
    assert 0 <= cv_score <= 1
