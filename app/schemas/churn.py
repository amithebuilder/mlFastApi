from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class RegionEnum(str, Enum):
    europe = "europe"
    asia = "asia"
    america = "america"
    africa = "africa"


class DeviceTypeEnum(str, Enum):
    mobile = "mobile"
    desktop = "desktop"
    tablet = "tablet"


class PaymentMethodEnum(str, Enum):
    card = "card"
    paypal = "paypal"
    crypto = "crypto"


class FeatureVectorChurn(BaseModel):
    monthly_fee: float = Field(..., description="Monthly subscription fee", examples=[29.99])
    usage_hours: float = Field(..., description="Hours of service usage last month", examples=[15.5])
    support_requests: int = Field(..., ge=0, description="Number of support requests", examples=[2])
    account_age_months: int = Field(..., ge=0, description="Account age in months", examples=[12])
    failed_payments: int = Field(..., ge=0, description="Number of failed payments", examples=[0])
    region: RegionEnum = Field(..., description="Client region", examples=["europe"])
    device_type: DeviceTypeEnum = Field(..., description="Primary device type", examples=["mobile"])
    payment_method: PaymentMethodEnum = Field(..., description="Payment method", examples=["card"])
    autopay_enabled: Literal[0, 1] = Field(..., description="Autopay enabled (0 or 1)", examples=[1])

    model_config = {"json_schema_extra": {
        "examples": [{
            "monthly_fee": 29.99,
            "usage_hours": 15.5,
            "support_requests": 2,
            "account_age_months": 12,
            "failed_payments": 0,
            "region": "europe",
            "device_type": "mobile",
            "payment_method": "card",
            "autopay_enabled": 1,
        }]
    }}


class DatasetRowChurn(FeatureVectorChurn):
    churn: Literal[0, 1] = Field(..., description="Target: 1 = churned, 0 = stayed", examples=[0])


class PredictionResponseChurn(BaseModel):
    churn: int = Field(..., description="Predicted class: 1 = churn, 0 = stay")
    churn_probability: float = Field(..., description="Probability of churn (class 1)")
    stay_probability: float = Field(..., description="Probability of staying (class 0)")
