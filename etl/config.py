from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "TelcoCustomerChurn.csv"
DB_PATH = ROOT / "data" / "telco.db"
REPORTS_DIR = ROOT / "reports"
SOURCE_URL = "https://www.kaggle.com/datasets/rhonarosecortez/telco-customer-churn"

COLUMN_MAP = {
    "CustomerID": "customer_id",
    "Gender": "gender",
    "Age": "age",
    "Under30": "under_30",
    "SeniorCitizen": "senior_citizen",
    "Married": "married",
    "Dependents": "dependents",
    "NumberofDependents": "number_of_dependents",
    "Country": "country",
    "State": "state",
    "City": "city",
    "ZipCode": "zip_code",
    "Latitude": "latitude",
    "Longitude": "longitude",
    "Population": "population",
    "Quarter": "quarter",
    "ReferredaFriend": "referred_a_friend",
    "Number_of_Referrals": "number_of_referrals",
    "TenureinMonths": "tenure_in_months",
    "Offer": "offer",
    "PhoneService": "phone_service",
    "AvgMonthlyLongDistanceCharges": "avg_monthly_long_distance_charges",
    "MultipleLines": "multiple_lines",
    "InternetService": "internet_service",
    "InternetType": "internet_type",
    "AvgMonthlyGBDownload": "avg_monthly_gb_download",
    "OnlineSecurity": "online_security",
    "OnlineBackup": "online_backup",
    "DeviceProtectionPlan": "device_protection_plan",
    "PremiumTechSupport": "premium_tech_support",
    "StreamingTV": "streaming_tv",
    "StreamingMovies": "streaming_movies",
    "StreamingMusic": "streaming_music",
    "UnlimitedData": "unlimited_data",
    "Contract": "contract",
    "PaperlessBilling": "paperless_billing",
    "PaymentMethod": "payment_method",
    "MonthlyCharge": "monthly_charge",
    "TotalCharges": "total_charges",
    "TotalRefunds": "total_refunds",
    "TotalExtraDataCharges": "total_extra_data_charges",
    "TotalLongDistanceCharges": "total_long_distance_charges",
    "TotalRevenue": "total_revenue",
    "SatisfactionScore": "satisfaction_score",
    "CustomerStatus": "customer_status",
    "ChurnLabel": "churn_label",
    "ChurnScore": "churn_score",
    "CLTV": "cltv",
    "ChurnCategory": "churn_category",
    "ChurnReason": "churn_reason",
}

YES_NO_COLUMNS = [
    "under_30", "senior_citizen", "married", "dependents", "referred_a_friend",
    "phone_service", "multiple_lines", "internet_service", "online_security",
    "online_backup", "device_protection_plan", "premium_tech_support",
    "streaming_tv", "streaming_movies", "streaming_music", "unlimited_data",
    "paperless_billing", "churn_label",
]

INTEGER_COLUMNS = [
    "age", "number_of_dependents", "zip_code", "population", "number_of_referrals",
    "tenure_in_months", "avg_monthly_gb_download", "total_extra_data_charges",
    "satisfaction_score", "churn_score", "cltv",
]

FLOAT_COLUMNS = [
    "latitude", "longitude", "avg_monthly_long_distance_charges", "monthly_charge",
    "total_charges", "total_refunds", "total_long_distance_charges", "total_revenue",
]

RANGE_RULES = {
    "age": (0, 120),
    "tenure_in_months": (0, 120),
    "number_of_referrals": (0, None),
    "number_of_dependents": (0, None),
    "avg_monthly_gb_download": (0, None),
    "avg_monthly_long_distance_charges": (0, None),
    "monthly_charge": (0, None),
    "total_charges": (0, None),
    "total_refunds": (0, None),
    "total_extra_data_charges": (0, None),
    "total_long_distance_charges": (0, None),
    "satisfaction_score": (1, 5),
    "churn_score": (0, 100),
}

ALLOWED_VALUES = {
    "contract": {"Month-to-Month", "One Year", "Two Year"},
    "payment_method": {"Bank Withdrawal", "Credit Card", "Mailed Check"},
    "internet_type": {"DSL", "Fiber Optic", "Cable", "None"},
    "offer": {"None", "Offer A", "Offer B", "Offer C", "Offer D", "Offer E"},
    "customer_status": {"Churned", "Stayed", "Joined"},
}

TABLE_COLUMNS = {
    "customers": [
        "customer_id", "gender", "age", "under_30", "senior_citizen", "married",
        "dependents", "number_of_dependents", "country", "state", "city",
        "zip_code", "latitude", "longitude", "population", "quarter",
    ],
    "services": [
        "customer_id", "referred_a_friend", "number_of_referrals", "tenure_in_months",
        "offer", "phone_service", "avg_monthly_long_distance_charges", "multiple_lines",
        "internet_service", "internet_type", "avg_monthly_gb_download",
        "online_security", "online_backup", "device_protection_plan",
        "premium_tech_support", "streaming_tv", "streaming_movies",
        "streaming_music", "unlimited_data", "contract",
    ],
    "billing": [
        "customer_id", "paperless_billing", "payment_method", "monthly_charge",
        "total_charges", "total_refunds", "total_extra_data_charges",
        "total_long_distance_charges", "total_revenue",
    ],
    "churn_labels": [
        "customer_id", "churn_label", "customer_status", "churn_score", "cltv",
        "satisfaction_score", "churn_category", "churn_reason",
    ],
}

TRAINING_FEATURES = [c for c in TABLE_COLUMNS["services"] if c != "customer_id"] + [
    c for c in TABLE_COLUMNS["billing"] if c != "customer_id"
]
