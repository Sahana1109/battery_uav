"""Installable UAV Li-Ion Battery IVHM Package (uav_battery_ivhm)."""

from uav_battery_ivhm.anomaly_xai import AnomalyXAIProcessor
from uav_battery_ivhm.daq_reader import DAQFrame, DAQReader, decode_fault_reg
from uav_battery_ivhm.engine import IVHMEngine
from uav_battery_ivhm.feature_extractor import ExtractedFeatures, FeatureExtractor
from uav_battery_ivhm.profiler import LatencyProfiler, profile_engine
from uav_battery_ivhm.rul_particle_filter import ParticleFilterRUL
from uav_battery_ivhm.soc_ekf import EKFSoCEstimator, PackEKFManager, TwoRCECM
from uav_battery_ivhm.soh_predictor import HybridSoHPredictor, HybridSoHTCN

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DAQFrame",
    "DAQReader",
    "decode_fault_reg",
    "ExtractedFeatures",
    "FeatureExtractor",
    "TwoRCECM",
    "EKFSoCEstimator",
    "PackEKFManager",
    "HybridSoHTCN",
    "HybridSoHPredictor",
    "AnomalyXAIProcessor",
    "ParticleFilterRUL",
    "IVHMEngine",
    "LatencyProfiler",
    "profile_engine",
]
