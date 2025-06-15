"""
ERENO Synthetic Data Generator - Konfigurationsmodul
Dieses Modul enthält alle Konfigurationsdaten für die Generierung synthetischer Daten.
"""

import math
from typing import Dict, List, Any

# Numerische Features mit statistischen Informationen
USER_PROVIDED_NUMERICAL_FEATURES_INFO = {
    "ismARmsValue": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 3.658494e-06, "std": 0.0002477864, "min": -0.004669723, "25%": -4.181586e-05, "50%": -4.297003e-06, "75%": 3.004743e-05, "max": 0.005637247 },
    "cbStatusDiff": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 0.005921364, "std": 0.09757005, "min": -1.0, "25%": 0.0, "50%": 0.0, "75%": 0.0, "max": 1.0 },
    "isbB": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 0.001392611, "std": 0.07284856, "min": -1.950608, "25%": -0.05337495, "50%": 0.002453677, "75%": 0.05436753, "max": 1.523999 },
    "ismATrapAreaSum": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": -4.157622e-06, "std": 5.176158e-05, "min": -0.0004367459, "25%": -2.396563e-05, "50%": -5.134722e-07, "75%": 2.24307e-05, "max": 0.0005475668 },
    "isbA": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": -0.001207776, "std": 0.1255788, "min": -1.870604, "25%": -0.04997278, "50%": 0.000318206, "75%": 0.05004954, "max": 1.654963 },
    "timeFromLastChange": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 461.8472, "std": 574.7331, "min": -0.6058828, "25%": 0.0, "50%": 0.191, "75%": 1000.0, "max": 4897.983 },
    "ismB": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 7.481443e-05, "std": 0.1540692, "min": -6.631745, "25%": -0.06306833, "50%": -3.216657e-08, "75%": 0.06191908, "max": 6.75993 },
    "ismCTrapAreaSum": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 4.914046e-06, "std": 5.320835e-05, "min": -0.00038932, "25%": -2.250269e-05, "50%": 9.593755e-07, "75%": 2.381678e-05, "max": 0.0004698635 },
    "vsbA": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 0.001155014, "std": 0.06688009, "min": -0.1054063, "25%": -0.06413075, "50%": 0.001016917, "75%": 0.06702141, "max": 0.1117763 },
    "ismBRmsValue": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 0.0, "std": 0.0, "min": 0.0, "25%": 0.0, "50%": 0.0, "75%": 0.0, "max": 0.0 },
    "tDiff": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 0.002051541, "std": 0.0369416, "min": -0.58972, "25%": 0.0, "50%": 0.0, "75%": 0.0, "max": 0.88972 },
    "vsbB": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": -0.001002296, "std": 0.06645986, "min": -0.1024589, "25%": -0.06442648, "50%": -0.0008317743, "75%": 0.06424313, "max": 0.1085952 },
    "isbARmsValue": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 0.008984441, "std": 0.07401, "min": 0.0, "25%": 0.0, "50%": 0.0, "75%": 0.0, "max": 0.993808 },
    "vsmARmsValue": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": -2.711113e-06, "std": 0.0005374711, "min": -0.003985056, "25%": -3.874957e-05, "50%": 7.335759e-09, "75%": 4.431821e-05, "max": 0.03111933 },
    "frameLengthDiff": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": -3.330545, "std": 4.437034, "min": -12.0, "25%": -8.0, "50%": 0.0, "75%": 0.0, "max": 18.0 },
    "isbATrapAreaSum": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 0.0, "std": 0.0, "min": 0.0, "25%": 0.0, "50%": 0.0, "75%": 0.0, "max": 0.0 },
    "isbCRmsValue": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 0.0007883339, "std": 0.02525532, "min": 0.0, "25%": 0.0, "50%": 0.0, "75%": 0.0, "max": 0.860663 },
    "isbBTrapAreaSum": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": -7.961223e-07, "std": 4.052756e-05, "min": -0.0004729163, "25%": -2.299131e-05, "50%": -3.426481e-08, "75%": 2.314064e-05, "max": 0.0001950339 },
    "vsmC": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": -0.0001784435, "std": 0.06496701, "min": -0.1342067, "25%": -0.0627062, "50%": -0.0009534697, "75%": 0.06337743, "max": 0.140898 },
    "vsbATrapAreaSum": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 0.0, "std": 0.0, "min": 0.0, "25%": 0.0, "50%": 0.0, "75%": 0.0, "max": 0.0 },
    "t": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 2269.863, "std": 1311.746, "min": 13.01659, "25%": 1385.017, "50%": 1965.017, "75%": 3466.506, "max": 4991.606 },
    "GooseTimestamp": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 2731.71, "std": 1351.343, "min": 13.01659, "25%": 1674.017, "50%": 2817.797, "75%": 3643.017, "max": 9795.0 },
    "vsmB": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": -0.0009883426, "std": 0.06560798, "min": -0.1167623, "25%": -0.06371424, "50%": -0.0008640672, "75%": 0.06311555, "max": 0.1584373 },
    "isbBRmsValue": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": -1.556766e-05, "std": 0.0005062065, "min": -0.00855757, "25%": -3.684017e-05, "50%": 2.826724e-06, "75%": 5.334953e-05, "max": 0.006733011 },
    "ismA": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 0.005529417, "std": 0.5685083, "min": -9.227407, "25%": -0.06322824, "50%": 1.379111e-06, "75%": 0.06400297, "max": 9.854806 },
    "ismBTrapAreaSum": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 0.0, "std": 0.0, "min": 0.0, "25%": 0.0, "50%": 0.0, "75%": 0.0, "max": 0.0 },
    "StNum": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 2729.316, "std": 6882.812, "min": 0.0, "25%": 1120.0, "50%": 1694.0, "75%": 2989.0, "max": 99999.0 },
    "apduSizeDiff": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": -3.330545, "std": 4.437034, "min": -12.0, "25%": -8.0, "50%": 0.0, "75%": 0.0, "max": 18.0 },
    "vsbCTrapAreaSum": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 0.0, "std": 0.0, "min": 0.0, "25%": 0.0, "50%": 0.0, "75%": 0.0, "max": 0.0 },
    "ismC": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": -0.0007349804, "std": 0.08030243, "min": -0.762501, "25%": -0.06054099, "50%": 0.0001319027, "75%": 0.05904794, "max": 0.735186 },
    "vsmA": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 0.001147303, "std": 0.06514524, "min": -0.1526778, "25%": -0.06155416, "50%": 0.0007007513, "75%": 0.06458186, "max": 0.1231219 },
    "isbCTrapAreaSum": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 0.0, "std": 0.0, "min": 0.0, "25%": 0.0, "50%": 0.0, "75%": 0.0, "max": 0.0 },
    "vsbBRmsValue": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 8.590522e-05, "std": 0.001834539, "min": -0.02229587, "25%": -3.348872e-05, "50%": 4.23582e-09, "75%": 4.169666e-05, "max": 0.04288566 },
    "numDatSetEntries": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 25.0, "std": 0.0, "min": 25.0, "25%": 25.0, "50%": 25.0, "75%": 25.0, "max": 25.0 },
    "APDUSize": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 247.214, "std": 2.547251, "min": 241.0, "25%": 246.0, "50%": 247.0, "75%": 247.0, "max": 271.0 },
    "vsmBRmsValue": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 0.0, "std": 0.0, "min": 0.0, "25%": 0.0, "50%": 0.0, "75%": 0.0, "max": 0.0 },
    "vsmCRmsValue": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 5.78808e-06, "std": 0.0002292889, "min": -0.002891521, "25%": -4.354375e-05, "50%": -5.490794e-06, "75%": 4.422504e-05, "max": 0.00302247 },
    "delay": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": -419.9096, "std": 485.1094, "min": -999.0171, "25%": -976.8585, "50%": 0.01026547, "75%": 0.1347379, "max": 0.9830438 },
    "timestampDiff": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 718.8524, "std": 450.1236, "min": -0.9238281, "25%": 0.158, "50%": 1000.0, "75%": 1000.0, "max": 4896.774 },
    "vsmATrapAreaSum": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": -4.186863e-06, "std": 5.177493e-05, "min": -0.00043236, "25%": -2.344682e-05, "50%": -6.920018e-07, "75%": 2.209999e-05, "max": 0.0005319888 },
    "gooseLen": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 247.214, "std": 2.547251, "min": 241.0, "25%": 246.0, "50%": 247.0, "75%": 247.0, "max": 271.0 },
    "confRev": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 2.285183, "std": 9.111731, "min": 0.0, "25%": 1.0, "50%": 1.0, "75%": 1.0, "max": 99.0 },
    "Time": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 2278.554, "std": 1309.513, "min": 13.0, "25%": 1400.285, "50%": 1986.406, "75%": 3466.691, "max": 4991.999 },
    "vsmCTrapAreaSum": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 4.751663e-06, "std": 5.205734e-05, "min": -0.000371884, "25%": -2.193578e-05, "50%": 1.000928e-06, "75%": 2.336847e-05, "max": 0.0004595812 },
    "SqNum": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 2009.056, "std": 1804.851, "min": 0.0, "25%": 5.0, "50%": 1678.0, "75%": 3941.0, "max": 9999.0 },
    "vsbCRmsValue": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 0.006379373, "std": 0.1279642, "min": 0.0, "25%": 0.0, "50%": 0.0, "75%": 0.0, "max": 4.638806 },
    "vsbC": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": -0.000154449, "std": 0.06642216, "min": -0.102952, "25%": -0.06413711, "50%": -0.0008624399, "75%": 0.06446981, "max": 0.1131892 },
    "ismCRmsValue": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": -4.113264e-06, "std": 0.0002322091, "min": -0.003119861, "25%": -3.294351e-05, "50%": -8.192275e-07, "75%": 3.708245e-05, "max": 0.003017094 },
    "vsbBTrapAreaSum": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 4.751663e-06, "std": 5.205734e-05, "min": -0.000371884, "25%": -2.193578e-05, "50%": 1.000928e-06, "75%": 2.336847e-05, "max": 0.0004595812 },
    "stDiff": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 95.72769, "std": 2467.314, "min": -4662.0, "25%": 0.0, "50%": 0.0, "75%": 0.0, "max": 99497.0 },
    "vsmBTrapAreaSum": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 0.0, "std": 0.0, "min": 0.0, "25%": 0.0, "50%": 0.0, "75%": 0.0, "max": 0.0 },
    "gooseLengthDiff": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": -3.330545, "std": 4.437034, "min": -12.0, "25%": -8.0, "50%": 0.0, "75%": 0.0, "max": 18.0 },
    "vsbARmsValue": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 0.09381247, "std": 0.5258962, "min": 0.0, "25%": 0.0, "50%": 0.0, "75%": 0.0, "max": 6.652763 },
    "frameLen": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 261.214, "std": 2.547251, "min": 255.0, "25%": 260.0, "50%": 261.0, "75%": 261.0, "max": 285.0 },
    "isbC": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": -0.0009954975, "std": 0.07135706, "min": -0.6855766, "25%": -0.05277586, "50%": -0.002950509, "75%": 0.0527404, "max": 0.7203438 },
    "sqDiff": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": -2.319147, "std": 310.4489, "min": -4997.0, "25%": 1.0, "50%": 1.0, "75%": 1.0, "max": 9994.0 },
    "gooseTimeAllowedtoLive": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 12027.36, "std": 7808.443, "min": 0.0, "25%": 11000.0, "50%": 11000.0, "75%": 11000.0, "max": 99998.0 },
    "cbStatus": {"count": 2955738.0, "unique": float('nan'), "top": float('nan'), "freq": float('nan'), "mean": 0.1341208, "std": 0.3407821, "min": 0.0, "25%": 0.0, "50%": 0.0, "75%": 0.0, "max": 1.0 }
}

# Kategoriale Features mit möglichen Werten
CATEGORICAL_FEATURES_INFO = {
    "ethDst": {"values": ["01:a0:f4:08:2f:77", "FF:FF:FF:FF:FF:11", "FF:FF:FF:FF:FF:22", "FF:FF:FF:FF:FF:33", "FF:FF:FF:FF:FF:44", "FF:FF:FF:FF:FF:55", "FF:FF:FF:FF:FF:66", "FF:FF:FF:FF:FF:FF", "FF:FF:FF:FF:FF:77", "FF:FF:FF:FF:FF:AA", "FF:FF:FF:FF:FF:BB", "FF:FF:FF:FF:FF:CC", "FF:FF:FF:FF:FF:DD", "FF:FF:FF:FF:FF:EE", "FF:FF:FF:FF:FF:AB", "FF:FF:FF:FF:FF:AC"]},
    "ethSrc": {"values": ["00:a0:f4:08:2f:77", "FF:FF:FF:FF:FF:11", "FF:FF:FF:FF:FF:22", "FF:FF:FF:FF:FF:33", "FF:FF:FF:FF:FF:44", "FF:FF:FF:FF:FF:55", "FF:FF:FF:FF:FF:66", "FF:FF:FF:FF:FF:FF", "FF:FF:FF:FF:FF:77", "FF:FF:FF:FF:FF:AA", "FF:FF:FF:FF:FF:BB", "FF:FF:FF:FF:FF:CC", "FF:FF:FF:FF:FF:DD", "FF:FF:FF:FF:FF:EE", "FF:FF:FF:FF:FF:AB", "FF:FF:FF:FF:FF:AC"]},
    "ethType": {"values": ["0x000077b7", "0x000088b8"]},
    "gooseAppid": {"values": ["0x00003002", "0x00003001", "N/A"]},
    "TPID": {"values": ["0x7101", "0x8100", "N/A"]},
    "gocbRef": {"values": ["LD/LLN0$IntLockB", "LD/LLN0$GO$gcbA", "N/A"]},
    "datSet": {"values": ["LD/LLN0$IntLockA", "AA1C1Q01A1LD0/LLN0$InterlockingC", "N/A"]},
    "goID": {"values": ["InterlockingF", "InterlockingA", "N/A"]},
    "test": {"values": ["TRUE", "FALSE"]},
    "ndsCom": {"values": ["TRUE", "FALSE"]},
    "protocol": {"values": ["SV", "GOOSE"]},
}

# Klassenlabels
CLASS_LABELS = [
    "normal", "random_replay", "inverse_replay", "masquerade_fake_fault",
    "masquerade_fake_normal", "injection", "high_StNum", "poisoned_high_rate"
]

# Features die als Ganzzahlen behandelt werden sollen
INTEGER_FEATURE_NAMES = [
    "cbStatusDiff", "frameLengthDiff", "StNum", "apduSizeDiff",
    "numDatSetEntries", "APDUSize", "confRev", "SqNum", "stDiff",
    "gooseLengthDiff", "frameLen", "sqDiff", "gooseTimeAllowedtoLive", "cbStatus",
    "gooseLen" 
]

def get_all_feature_names() -> List[str]:
    """Gibt alle Feature-Namen zurück (numerisch + kategorial)."""
    numerical_features = list(USER_PROVIDED_NUMERICAL_FEATURES_INFO.keys())
    categorical_features = list(CATEGORICAL_FEATURES_INFO.keys())
    return numerical_features + categorical_features

def is_integer_feature(feature_name: str) -> bool:
    """Prüft ob ein Feature als Integer behandelt werden soll."""
    return feature_name in INTEGER_FEATURE_NAMES

def get_feature_bounds(feature_name: str) -> tuple:
    """Gibt Min/Max-Werte für ein numerisches Feature zurück."""
    if feature_name in USER_PROVIDED_NUMERICAL_FEATURES_INFO:
        stats = USER_PROVIDED_NUMERICAL_FEATURES_INFO[feature_name]
        return stats["min"], stats["max"]
    return None, None

