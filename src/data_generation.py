import pandas as pd
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)


def data_generation_10(nRows, fraudRatio, printToFile = False):
    '''Generates data with 10 features.
    
    nRows: number of data row to generate.
    fraudRatio: the anount of the data to be generated to have a positive fraud result.
    printToFile: if True prints data to file fraud_detection_data.csv
    
    returns generated data, feature names and target.'''

# Generate features
    transactionAmount = np.random.exponential(scale=100, size=nRows).round(2)
    customerAge = np.random.randint(18, 80, size=nRows)
    transactionType = np.random.choice(['purchase', 'withdrawal', 'transfer'], size=nRows)
    deviceType = np.random.choice(['mobile', 'desktop', 'ATM'], size=nRows)
    accountBalance = np.random.normal(2000, 1000, size=nRows).clip(min=0).round(2)
    numPrevTransactions = np.random.poisson(5, size=nRows)
    country = np.random.choice(['US', 'UK', 'DE', 'IN', 'NG', 'CN'], size=nRows)
    isForeignTransaction = np.random.choice(['Y', 'N'], size=nRows, p=[0.1, 0.9])
    merchantRiskScore = np.random.uniform(0, 1, size=nRows).round(2)
    timeOfDay = np.random.choice(['morning', 'afternoon', 'evening', 'night'], size=nRows)

# Create DataFrame
    features = ['transaction_amount',
                'customer_age',
                'transaction_type',
                'device_type',
                'account_balance',
                'num_prev_transactions',
                'country',
                'is_foreign_transaction',
                'merchant_risk_score',
                'time_of_day']
    dataFraud = pd.DataFrame({
        'transaction_amount': transactionAmount,
        'customer_age': customerAge,
        'transaction_type': transactionType,
        'device_type': deviceType,
        'account_balance': accountBalance,
        'num_prev_transactions': numPrevTransactions,
        'country': country,
        'is_foreign_transaction': isForeignTransaction,
        'merchant_risk_score': merchantRiskScore,
        'time_of_day': timeOfDay
    })

# Generate fraud probabilities
    prob_fraud = (
        0.001 * dataFraud['transaction_amount'] +
        0.3 * (dataFraud['is_foreign_transaction'] == 'Y').astype(int) +
        0.5 * dataFraud['merchant_risk_score'] +
        np.random.normal(0, 0.05, size=nRows)
    )

# Normalize and apply threshold for fraud label
    prob_fraud = (prob_fraud - prob_fraud.min()) / (prob_fraud.max() - prob_fraud.min())
    threshold = np.quantile(prob_fraud, 1 - fraudRatio)
    dataFraud['is_fraud'] = (prob_fraud > threshold).astype(int)

# Save to CSV
    if printToFile:
        dataFraud.to_csv("fraud_detection_data.csv", index=False)
    return  dataFraud, features, 'is_fraud'




def data_generation_5(nRows, fraudRatio, printToFile = False):
    '''Generates data with 5 features.
    
    nRows: number of data row to generate.
    fraudRatio: the anount of the data to be generated to have a positive fraud result.
    printToFile: if True prints data to file fraud_detection_data.csv
    
    returns generated data, feature names and target.'''


# Generate features
    transactionAmount = np.random.exponential(scale=100, size=nRows).round(2)
    transactionType = np.random.choice(['purchase', 'withdrawal', 'transfer'], size=nRows)
    accountBalance = np.random.normal(2000, 1000, size=nRows).clip(min=0).round(2)
    merchantRiskScore = np.random.uniform(0, 1, size=nRows).round(2)
    timeOfDay = np.random.choice(['morning', 'afternoon', 'evening', 'night'], size=nRows)

# Create DataFrame
    features = ['transaction_amount',
                'transaction_type',
                'account_balance',
                'merchant_risk_score',
                'time_of_day']
    dataFraud = pd.DataFrame({
        'transaction_amount': transactionAmount,
        'transaction_type': transactionType,
        'account_balance': accountBalance,
        'merchant_risk_score': merchantRiskScore,
        'time_of_day': timeOfDay
    })

# Generate fraud probabilities
    prob_fraud = (
        0.001 * dataFraud['transaction_amount'] +
        0.5 * dataFraud['merchant_risk_score'] +
        np.random.normal(0, 0.05, size=nRows)
    )

# Normalize and apply threshold for fraud label
    prob_fraud = (prob_fraud - prob_fraud.min()) / (prob_fraud.max() - prob_fraud.min())
    threshold = np.quantile(prob_fraud, 1 - fraudRatio)
    dataFraud['is_fraud'] = (prob_fraud > threshold).astype(int)

# Save to CSV
    if printToFile:
        dataFraud.to_csv("fraud_detection_data.csv", index=False)
    return  dataFraud, features, 'is_fraud'

def generate_medical_data(n_rows, random_state=None):
    ''' Generate synthetic medical-style data with 10 features.
    Parameters:
    n_rows (int): Number of rows to generate.
    random_state (int, optional): Random seed for reproducibility.

    Returns:
    df (pd.DataFrame): Generated medical dataset.
    feature_names (list): List of feature names.
    '''

    rng = np.random.default_rng(random_state)

    data = {
        "age": rng.integers(18, 90, n_rows),

        "gender": rng.choice(["Male", "Female"], n_rows),

        "bmi": np.round(rng.normal(26, 5, n_rows).clip(15, 45), 2),

        "blood_pressure": rng.integers(90, 180, n_rows),

        "heart_rate": rng.integers(50, 120, n_rows),

        "glucose_level": np.round(
        rng.normal(110, 30, n_rows).clip(60, 300), 2
        ),

        "cholesterol": rng.integers(120, 300, n_rows),

        "body_temperature": np.round(
        rng.normal(36.8, 0.7, n_rows).clip(35, 40), 2
        ),

        "smoking_status": rng.choice(
        ["Never", "Former", "Current"], n_rows
        ),

        "physical_activity": rng.choice(
        ["Low", "Moderate", "High"], n_rows
        )
    }

    df = pd.DataFrame(data)

    # Generate synthetic target variable
    cancer_probability = (
        0.05 + (df["age"] > 60) * 0.10
        + (df["smoking_status"] == "Current") * 0.15
        + (df["smoking_status"] == "Former") * 0.05
    )

    cancer_probability = cancer_probability.clip(0, 0.8)

    df["has_cancer"] = np.where(
    rng.random(n_rows) < cancer_probability,
    "Yes",
    "No"
    )

    # Separate features and target
    feature_names = [
        "age",
        "gender",
        "bmi",
        "blood_pressure",
        "heart_rate",
        "glucose_level",
        "cholesterol",
        "body_temperature",
        "smoking_status",
        "physical_activity"
    ]

    target_name = "has_cancer"

    return df, feature_names, target_name

def generate_medical_data_5(n_rows, random_state=None):
    ''' Generate synthetic medical-style data with 5 features.
    Parameters:
    n_rows (int): Number of rows to generate.
    random_state (int, optional): Random seed for reproducibility.

    Returns:
    df (pd.DataFrame): Generated medical dataset.
    feature_names (list): List of feature names.
    '''
    
    rng = np.random.default_rng(random_state)

    data = {
        "age": rng.integers(18, 90, n_rows),

        "gender": rng.choice(["Male", "Female"], n_rows),

        "bmi": np.round(
            rng.normal(26, 5, n_rows).clip(15, 45), 2
        ),

        "blood_pressure": rng.integers(90, 180, n_rows),

        "smoking_status": rng.choice(
            ["Never", "Former", "Current"], n_rows
        )
    }

    df = pd.DataFrame(data)

    # Generate synthetic target
    cancer_probability = (
        0.05 + (df["age"] > 60) * 0.10
        + (df["smoking_status"] == "Current") * 0.15
        + (df["smoking_status"] == "Former") * 0.05
    )

    cancer_probability = cancer_probability.clip(0, 0.8)

    df["has_cancer"] = np.where(
        rng.random(n_rows) < cancer_probability,
        "Yes",
        "No"
    )

    # Features
    feature_names = [
        "age",
        "gender",
        "bmi",
        "blood_pressure",
        "smoking_status"
    ]

    # Target
    target_name = "has_cancer"

    return df, feature_names, target_name

