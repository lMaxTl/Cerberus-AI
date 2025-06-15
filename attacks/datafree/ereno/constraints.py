"""
ERENO Synthetic Data Generator - Constraint Engine
Dieses Modul implementiert die Constraint-Anwendung für realistische Datengenerierung.
"""

import random
import numpy as np
from typing import Dict, Any

from attacks.datafree.ereno.config import get_feature_bounds


def apply_inter_feature_constraints(sample: Dict[str, Any], 
                                  target_class_label: str, 
                                  numerical_feature_stats: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    """
    Wendet Inter-Feature-Constraints auf ein Sample an.
    
    Args:
        sample: Das zu modifizierende Sample
        target_class_label: Das Ziel-Klassenlabel
        numerical_feature_stats: Statistische Informationen für numerische Features
        
    Returns:
        Das modifizierte Sample
    """
    # Kopiere das Sample um Seiteneffekte zu vermeiden
    modified_sample = sample.copy()
    
    # Protokoll-spezifische Constraints anwenden
    modified_sample = apply_protocol_constraints(modified_sample, numerical_feature_stats)
    
    # Klassen-spezifische Constraints anwenden
    modified_sample = apply_class_specific_constraints(modified_sample, target_class_label, numerical_feature_stats)
    
    # Logische Konsistenz-Constraints anwenden
    modified_sample = apply_logical_consistency_constraints(modified_sample, numerical_feature_stats)
    
    # Zeitstempel-Constraints anwenden
    modified_sample = apply_timestamp_constraints(modified_sample, numerical_feature_stats)
    
    # Längen-Constraints anwenden
    modified_sample = apply_length_constraints(modified_sample, numerical_feature_stats)
    
    return modified_sample


def apply_protocol_constraints(sample: Dict[str, Any], 
                             numerical_feature_stats: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    """
    Wendet protokoll-spezifische Constraints an (SV vs GOOSE).
    """
    protocol = sample.get("protocol", "GOOSE")  # Default zu GOOSE
    
    if protocol == "SV":
        # SV-spezifische Constraints
        sample["gooseAppid"] = "0x00003002"
        sample["TPID"] = "0x7101"
        sample["gocbRef"] = "LD/LLN0$IntLockB"
        sample["datSet"] = "AA1C1Q01A1LD0/LLN0$InterlockingC"
        sample["goID"] = "InterlockingF"
        sample["ethType"] = "0x000077b7"
        sample["numDatSetEntries"] = 25
        sample["test"] = "TRUE"
        sample["ndsCom"] = "TRUE"
        
    elif protocol == "GOOSE":
        # GOOSE-spezifische Constraints
        sample["test"] = "FALSE"
        sample["ndsCom"] = "FALSE"
        sample["TPID"] = "0x8100"  
        sample["numDatSetEntries"] = 25
        sample["gooseAppid"] = "0x00003001"
        sample["gocbRef"] = "LD/LLN0$GO$gcbA"
        sample["datSet"] = "LD/LLN0$IntLockA"
        sample["goID"] = "InterlockingA"
    
    return sample


def apply_class_specific_constraints(sample: Dict[str, Any], 
                                   target_class_label: str,
                                   numerical_feature_stats: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    """
    Wendet klassen-spezifische Constraints an.
    """
    if target_class_label == "high_StNum":
        # Für high_StNum Angriff: StNum sollte ungewöhnlich hoch sein
        if "StNum" in numerical_feature_stats:
            stats = numerical_feature_stats["StNum"]
            # Setze StNum auf einen Wert im oberen Bereich
            high_value = stats["75%"] + (stats["max"] - stats["75%"]) * random.random()
            sample["StNum"] = int(min(high_value, stats["max"]))
    
    elif target_class_label == "poisoned_high_rate":
        # Für poisoned_high_rate: Zeitstempel-Differenzen sollten klein sein
        if "timestampDiff" in numerical_feature_stats:
            stats = numerical_feature_stats["timestampDiff"]
            # Kleine Zeitstempel-Differenz für hohe Rate
            sample["timestampDiff"] = random.uniform(stats["min"], stats["25%"])
    
    elif target_class_label == "injection":
        # Für Injection-Angriffe: Ungewöhnliche Sequenznummern
        if "SqNum" in numerical_feature_stats:
            stats = numerical_feature_stats["SqNum"]
            # Zufällige Sequenznummer im gesamten Bereich
            sample["SqNum"] = int(random.uniform(stats["min"], stats["max"]))
    
    elif target_class_label in ["masquerade_fake_fault", "masquerade_fake_normal"]:
        # Für Masquerade-Angriffe: cbStatus manipulieren
        if target_class_label == "masquerade_fake_fault":
            sample["cbStatus"] = 1  # Fault simulieren
            sample["cbStatusDiff"] = 1  # Statusänderung
        else:
            sample["cbStatus"] = 0  # Normal simulieren
            sample["cbStatusDiff"] = 0
    
    return sample


def apply_logical_consistency_constraints(sample: Dict[str, Any],
                                        numerical_feature_stats: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    """
    Wendet logische Konsistenz-Constraints an.
    """
    # APDUSize und gooseLen sollten konsistent sein
    if "APDUSize" in sample and "gooseLen" in sample:
        # gooseLen sollte etwa gleich APDUSize sein (basierend auf Statistiken)
        sample["gooseLen"] = sample["APDUSize"]
    
    # frameLen sollte größer als APDUSize sein (Ethernet-Header)
    if "frameLen" in sample and "APDUSize" in sample:
        sample["frameLen"] = sample["APDUSize"] + 14  # Ethernet-Header
    
    # Diff-Felder sollten konsistent sein
    if "frameLengthDiff" in sample and "apduSizeDiff" in sample:
        sample["frameLengthDiff"] = sample["apduSizeDiff"]
    
    if "gooseLengthDiff" in sample and "apduSizeDiff" in sample:
        sample["gooseLengthDiff"] = sample["apduSizeDiff"]
    
    return sample


def apply_timestamp_constraints(sample: Dict[str, Any],
                              numerical_feature_stats: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    """
    Wendet Zeitstempel-Konsistenz-Constraints an.
    """
    # Stelle sicher, dass GooseTimestamp >= t
    if "GooseTimestamp" in sample and "t" in sample:
        if sample["GooseTimestamp"] < sample["t"]:
            sample["GooseTimestamp"] = sample["t"] + random.uniform(0, 100)
    
    # Time sollte nahe bei t sein
    if "Time" in sample and "t" in sample:
        # Time ist oft sehr nahe bei t
        time_diff = random.uniform(-1, 1)
        sample["Time"] = sample["t"] + time_diff
    
    # tDiff sollte die Differenz zwischen aufeinanderfolgenden Zeitstempeln sein
    if "tDiff" in sample:
        # Für realistische tDiff-Werte basierend auf Statistiken
        if "timestampDiff" in sample:
            # tDiff sollte kleiner als timestampDiff sein
            sample["tDiff"] = min(abs(sample["timestampDiff"]) * 0.1, 
                                abs(sample.get("tDiff", 0)))
    
    return sample


def apply_length_constraints(sample: Dict[str, Any],
                           numerical_feature_stats: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    """
    Wendet Längen-Konsistenz-Constraints an.
    """
    # Stelle sicher, dass alle Längen-Felder realistische Werte haben
    length_fields = ["APDUSize", "gooseLen", "frameLen"]
    
    for field in length_fields:
        if field in sample and field in numerical_feature_stats:
            stats = numerical_feature_stats[field]
            # Clipping auf gültige Bereiche
            sample[field] = max(stats["min"], min(sample[field], stats["max"]))
            # Als Integer behandeln
            sample[field] = int(sample[field])
    
    return sample


def validate_constraints(sample: Dict[str, Any],
                        numerical_feature_stats: Dict[str, Dict[str, float]]) -> bool:
    """
    Validiert, ob alle Constraints erfüllt sind.
    
    Args:
        sample: Zu validierendes Sample
        numerical_feature_stats: Statistische Informationen
        
    Returns:
        True wenn alle Constraints erfüllt sind
    """
    # Protokoll-Konsistenz prüfen
    protocol = sample.get("protocol", "GOOSE")
    
    if protocol == "SV":
        # SV sollte keine GOOSE-spezifischen Werte haben
        goose_fields = ["gooseAppid", "gocbRef", "datSet", "goID"]
        for field in goose_fields:
            if sample.get(field) != "N/A":
                return False
    
    # Numerische Grenzen prüfen
    for field, value in sample.items():
        if field in numerical_feature_stats:
            stats = numerical_feature_stats[field]
            if not (stats["min"] <= value <= stats["max"]):
                return False
    
    # Logische Konsistenz prüfen
    if "frameLen" in sample and "APDUSize" in sample:
        if sample["frameLen"] < sample["APDUSize"]:
            return False
    
    if "GooseTimestamp" in sample and "t" in sample:
        if sample["GooseTimestamp"] < sample["t"]:
            return False
    
    return True

