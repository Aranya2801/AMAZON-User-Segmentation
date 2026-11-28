from amzseg import classify


def test_shallow_tree_already_recovers_label(clean_df):
    mc = classify.model_comparison(clean_df, folds=3).set_index("model")
    assert mc.loc["tree_depth3", "f1_macro_mean"] > 0.9
    assert mc.loc["majority_class", "f1_macro_mean"] < 0.1


def test_noise_columns_carry_no_label_signal(clean_df):
    abl = classify.ablation(clean_df, folds=3).set_index("dropped")
    # 5 balanced classes -> chance level is ~0.2
    assert abl.loc["only the 10 flat columns", "f1_macro"] < 0.3
