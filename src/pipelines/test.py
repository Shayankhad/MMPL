from ..models.models import RegressorModels
from ..utils import load_config, read_parquet, save_joblib, load_joblib



def test():
    config = load_config()
    x_train = read_parquet("x_train")
    y_train = read_parquet("y_train")
    x_test = read_parquet("x_test")
    y_test = read_parquet("y_test")

    print('\n\n\n\n===============')
    print('x_train:')
    x_train.info()
    print('\n\n\n\n===============')
    print('y_train:')
    y_train.info()
    print('\n\n\n\n===============')
    print('x_test:')
    x_test.info()
    print('\n\n\n\n===============')
    print('y_test:')
    y_test.info()
    
    
    print('\n\n\n\n===============')
    print(x_train.isna().sum().sum())
    print(y_train.isna().sum().sum())
    print(x_test.isna().sum().sum())
    print(y_test.isna().sum().sum())
    # linear_regression = load_joblib("linear_regression")
    # decision_tree_regressor = load_joblib("decision_tree_regressor")
    # random_forest_regressor = load_joblib("random_forest_regressor")
    # rm = RegressorModels()
    # print("linear_regression:\n")
    # rm._print_model_evaluation(linear_regression, x_test=x_test, y_test=y_test)
    # print("decision_tree_regressor:\n")
    # rm._print_model_evaluation(decision_tree_regressor, x_test=x_test, y_test=y_test)
    # print("random_forest_regressor:\n")
    # rm._print_model_evaluation(random_forest_regressor, x_test=x_test, y_test=y_test)