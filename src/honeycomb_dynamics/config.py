from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
import warnings


@dataclass
class LatticeConfig:
    nx: int = 16
    ny: int = 16
    a0: float = 1.0
    boundary: str = "periodic"


@dataclass
class ModelConfig:
    model_version: str = "patchy_1_2_angle_v3"
    k_s: float = 10.0
    k_p: float = 1.0
    epsilon_11: float = 1.0
    epsilon_22: float = 1.5
    epsilon_12: float = 0.25
    kappa_mix: float = 0.0
    sigma_1: float = 0.25
    sigma_2: float = 0.25
    r0: float = 1.0
    r11: float = 1.10
    r22: float = 0.90
    enforce_physical_ordering: bool = True
    min_bond_length: float = 1.0e-8


@dataclass
class AngleTypeConfig:
    theta0_deg: float = 120.0
    k_angle: float = 0.0


@dataclass
class AngleFallbackConfig:
    policy: str = "uniform"
    theta0_deg: float = 120.0
    k_angle: float = 0.0


@dataclass
class DynamicSoftAngleConfig:
    beta: float = 12.0
    w_reference: float = 0.5
    include_weight_derivatives: bool = True


@dataclass
class ThreeBodyAngleConfig:
    enabled: bool = True
    mode: str = "uniform"
    form: str = "cosine_harmonic"
    theta0_deg: float = 120.0
    k_angle: float = 0.0
    bond_type_source: str = "target_bond_type"
    angle_22_22: AngleTypeConfig = field(default_factory=AngleTypeConfig)
    angle_11_22: AngleTypeConfig = field(default_factory=AngleTypeConfig)
    fallback: AngleFallbackConfig = field(default_factory=AngleFallbackConfig)
    dynamic_soft: DynamicSoftAngleConfig = field(default_factory=DynamicSoftAngleConfig)
    collect_angle_histogram: bool = True
    collect_typed_angle_diagnostics: bool = False


@dataclass
class DynamicsConfig:
    gamma_T: float = 1.0
    gamma_R: float = 10.0
    kBT: float = 0.01
    dt: float = 1.0e-4
    n_steps: int = 1000
    seed: int = 12345
    integrator: str = "euler_maruyama"
    wrap_angles: bool = True


@dataclass
class InitialConditionConfig:
    displacement_mode: str = "gaussian"
    displacement_std: float = 1.0e-3
    displacement_amplitude: float = 1.0e-3
    orientation_mode: str = "random_uniform"
    theta_mean: float = 0.0
    theta_std: float = 0.05
    theta0: float = 0.0
    theta_noise: float = 0.0
    long_bond_direction: int = 0
    plaquette_color: int = 0
    staggered_columnar_variant: int = 0
    staggered_columnar_phase: int = 0
    kinked_columnar_variant: int = 0
    kinked_columnar_phase: int = 0
    matching_seed: int = 12345
    matching_start_direction: int = 0
    matching_attempts: int = 100000
    matching_target_flips: int = 10000
    orientation_noise: float = 0.0
    checkpoint_path: str | None = None


@dataclass
class RelaxationStageConfig:
    name: str = "positions_only"
    freeze_theta: bool = True
    max_steps: int = 1000
    dt_initial: float = 1.0e-4
    dt_min: float = 1.0e-10
    dt_max: float = 1.0e-2
    adaptive_backtracking: bool = True


@dataclass
class RelaxationConfig:
    force_tolerance: float = 1.0e-7
    torque_tolerance: float = 1.0e-7
    energy_window_tolerance: float = 1.0e-10
    stages: list[RelaxationStageConfig] = field(
        default_factory=lambda: [
            RelaxationStageConfig(name="positions_only", freeze_theta=True, max_steps=1000),
            RelaxationStageConfig(name="full_relaxation", freeze_theta=False, max_steps=1000),
        ]
    )


@dataclass
class HexOrderConfig:
    threshold_W22: float = 0.8
    threshold_W11: float = 0.8
    threshold_Phex: float = 0.7


@dataclass
class LoopAnalysisConfig:
    threshold_W22: float = 0.8
    require_channel_dominance: bool = True
    thresholds_for_robustness: list[float] = field(default_factory=lambda: [0.6, 0.7, 0.8, 0.9])


@dataclass
class OutputConfig:
    path: str = "results/run.h5"
    save_every: int = 100
    diagnostics_every: int = 10
    checkpoint_every: int = 500
    compression: str | None = "gzip"
    compression_level: int = 4
    store_force_torque: bool = False
    resume: bool = False
    progress_every: int = 0
    open_visualization_after_run: bool = False


@dataclass
class PerformanceConfig:
    backend: str = "numpy"
    dtype: str = "float64"
    num_threads: int = 1
    fastmath: bool = False


@dataclass
class AnalysisConfig:
    structure_factor_every: int = 100
    coarse_grain_sublattices: bool = True
    radial_average_bins: int = 256
    pattern_detection: bool = True


@dataclass
class SimulationConfig:
    lattice: LatticeConfig = field(default_factory=LatticeConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    three_body_angle: ThreeBodyAngleConfig = field(default_factory=ThreeBodyAngleConfig)
    dynamics: DynamicsConfig = field(default_factory=DynamicsConfig)
    initial_condition: InitialConditionConfig = field(default_factory=InitialConditionConfig)
    relaxation: RelaxationConfig = field(default_factory=RelaxationConfig)
    hex_order: HexOrderConfig = field(default_factory=HexOrderConfig)
    loop_analysis: LoopAnalysisConfig = field(default_factory=LoopAnalysisConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)

    def validate(self) -> None:
        if self.lattice.nx <= 0 or self.lattice.ny <= 0:
            raise ValueError("lattice.nx and lattice.ny must be positive")
        if self.lattice.a0 <= 0:
            raise ValueError("lattice.a0 must be positive")
        if self.lattice.boundary not in {"periodic", "open"}:
            raise ValueError("lattice.boundary must be periodic or open")
        if self.three_body_angle.mode == "uniform":
            if self.model.model_version not in {"patchy_1_2_angle_v3", "patchy_1_2_typed_angle_v4"}:
                raise ValueError("uniform model_version must be patchy_1_2_angle_v3 or patchy_1_2_typed_angle_v4")
        elif self.model.model_version != "patchy_1_2_typed_angle_v4":
            raise ValueError("typed angle modes require model.model_version patchy_1_2_typed_angle_v4")
        if self.model.k_s <= 0:
            raise ValueError("model.k_s must be positive")
        if self.model.k_p < 0:
            raise ValueError("model.k_p must be non-negative")
        if not (self.model.epsilon_22 > self.model.epsilon_11 > 0):
            raise ValueError("require model.epsilon_22 > model.epsilon_11 > 0")
        if self.model.epsilon_12 < 0 or self.model.kappa_mix < 0:
            raise ValueError("model.epsilon_12 and model.kappa_mix must be non-negative")
        if self.model.sigma_1 <= 0 or self.model.sigma_2 <= 0:
            raise ValueError("model.sigma_1 and model.sigma_2 must be positive")
        if self.model.r0 <= 0 or self.model.min_bond_length <= 0:
            raise ValueError("model.r0 and model.min_bond_length must be positive")
        if self.model.enforce_physical_ordering and not (
            self.model.r11 > self.lattice.a0 > self.model.r22 > 0
        ):
            raise ValueError("require model.r11 > lattice.a0 > model.r22 > 0")
        if self.three_body_angle.form != "cosine_harmonic":
            raise ValueError("three_body_angle.form must be cosine_harmonic")
        if self.three_body_angle.mode not in {"uniform", "bond_type_static", "bond_type_dynamic_soft"}:
            raise ValueError("three_body_angle.mode must be uniform, bond_type_static, or bond_type_dynamic_soft")
        if self.three_body_angle.k_angle < 0:
            raise ValueError("three_body_angle.k_angle must be non-negative")
        if not (0.0 < self.three_body_angle.theta0_deg < 180.0):
            raise ValueError("three_body_angle.theta0_deg must be between 0 and 180")
        for label, item in (
            ("angle_22_22", self.three_body_angle.angle_22_22),
            ("angle_11_22", self.three_body_angle.angle_11_22),
            ("fallback", self.three_body_angle.fallback),
        ):
            if item.k_angle < 0:
                raise ValueError(f"three_body_angle.{label}.k_angle must be non-negative")
            if not (0.0 < item.theta0_deg < 180.0):
                raise ValueError(f"three_body_angle.{label}.theta0_deg must be between 0 and 180")
        if self.three_body_angle.fallback.policy not in {"uniform", "error"}:
            raise ValueError("three_body_angle.fallback.policy must be uniform or error")
        if self.three_body_angle.mode == "bond_type_static" and self.three_body_angle.bond_type_source != "target_bond_type":
            raise ValueError("three_body_angle.bond_type_source must be target_bond_type")
        if self.three_body_angle.dynamic_soft.beta <= 0.0:
            raise ValueError("three_body_angle.dynamic_soft.beta must be positive")
        if not (0.0 <= self.three_body_angle.dynamic_soft.w_reference <= 1.0):
            raise ValueError("three_body_angle.dynamic_soft.w_reference must be between 0 and 1")
        if self.three_body_angle.mode == "bond_type_dynamic_soft" and not self.three_body_angle.dynamic_soft.include_weight_derivatives:
            raise ValueError("dynamic soft angle mode requires include_weight_derivatives=true")
        if self.three_body_angle.theta0_deg != 120.0:
            warnings.warn(
                "three_body_angle.theta0_deg differs from 120; this is outside the default honeycomb model",
                RuntimeWarning,
                stacklevel=2,
            )
        if self.dynamics.gamma_T <= 0 or self.dynamics.gamma_R <= 0:
            raise ValueError("friction coefficients must be positive")
        if self.dynamics.kBT < 0 or self.dynamics.dt <= 0 or self.dynamics.n_steps < 0:
            raise ValueError("invalid dynamics time, step count, or temperature")
        if (
            self.output.save_every <= 0
            or self.output.diagnostics_every <= 0
            or self.output.checkpoint_every <= 0
            or self.analysis.structure_factor_every <= 0
        ):
            raise ValueError("output and analysis intervals must be positive")
        if self.performance.backend not in {"numpy", "numba"}:
            raise ValueError("performance.backend must be numpy or numba")
        if self.performance.dtype not in {"float64", "float32"}:
            raise ValueError("performance.dtype must be float64 or float32")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_yaml(self) -> str:
        import yaml

        return yaml.safe_dump(self.to_dict(), sort_keys=False)


def _merge_dataclass(cls: type, data: dict[str, Any] | None):
    obj = cls()
    old_model_keys = {"K", "V0", "r_small", "r_large", "sigma"}
    if data:
        for key, value in data.items():
            if not hasattr(obj, key):
                if cls is ModelConfig and key in old_model_keys:
                    raise ValueError(
                        f"old model field model.{key} is not accepted; migrate to patchy_1_2_angle_v3 fields"
                    )
                raise ValueError(f"unknown config key {cls.__name__}.{key}")
            setattr(obj, key, value)
    return obj


def _merge_relaxation(data: dict[str, Any] | None) -> RelaxationConfig:
    obj = RelaxationConfig()
    if not data:
        return obj
    for key, value in data.items():
        if key == "stages":
            obj.stages = [_merge_dataclass(RelaxationStageConfig, item) for item in value]
        elif hasattr(obj, key):
            setattr(obj, key, value)
        else:
            raise ValueError(f"unknown config key RelaxationConfig.{key}")
    return obj


def _merge_three_body_angle(data: dict[str, Any] | None) -> ThreeBodyAngleConfig:
    obj = ThreeBodyAngleConfig()
    if not data:
        obj.angle_22_22 = AngleTypeConfig(theta0_deg=obj.theta0_deg, k_angle=obj.k_angle)
        obj.angle_11_22 = AngleTypeConfig(theta0_deg=obj.theta0_deg, k_angle=obj.k_angle)
        obj.fallback = AngleFallbackConfig(theta0_deg=obj.theta0_deg, k_angle=obj.k_angle)
        return obj
    for key, value in data.items():
        if key == "angle_22_22":
            obj.angle_22_22 = _merge_dataclass(AngleTypeConfig, value)
        elif key == "angle_11_22":
            obj.angle_11_22 = _merge_dataclass(AngleTypeConfig, value)
        elif key == "fallback":
            obj.fallback = _merge_dataclass(AngleFallbackConfig, value)
        elif key == "dynamic_soft":
            obj.dynamic_soft = _merge_dataclass(DynamicSoftAngleConfig, value)
        elif hasattr(obj, key):
            setattr(obj, key, value)
        else:
            raise ValueError(f"unknown config key ThreeBodyAngleConfig.{key}")
    if "angle_22_22" not in data:
        obj.angle_22_22 = AngleTypeConfig(theta0_deg=obj.theta0_deg, k_angle=obj.k_angle)
    if "angle_11_22" not in data:
        obj.angle_11_22 = AngleTypeConfig(theta0_deg=obj.theta0_deg, k_angle=obj.k_angle)
    if "fallback" not in data:
        obj.fallback = AngleFallbackConfig(theta0_deg=obj.theta0_deg, k_angle=obj.k_angle)
    return obj


def config_from_dict(data: dict[str, Any]) -> SimulationConfig:
    cfg = SimulationConfig(
        lattice=_merge_dataclass(LatticeConfig, data.get("lattice")),
        model=_merge_dataclass(ModelConfig, data.get("model")),
        three_body_angle=_merge_three_body_angle(data.get("three_body_angle")),
        dynamics=_merge_dataclass(DynamicsConfig, data.get("dynamics")),
        initial_condition=_merge_dataclass(InitialConditionConfig, data.get("initial_condition")),
        relaxation=_merge_relaxation(data.get("relaxation")),
        hex_order=_merge_dataclass(HexOrderConfig, data.get("hex_order")),
        loop_analysis=_merge_dataclass(LoopAnalysisConfig, data.get("loop_analysis")),
        output=_merge_dataclass(OutputConfig, data.get("output")),
        performance=_merge_dataclass(PerformanceConfig, data.get("performance")),
        analysis=_merge_dataclass(AnalysisConfig, data.get("analysis")),
    )
    cfg.validate()
    return cfg


def load_config(path: str | Path) -> SimulationConfig:
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return config_from_dict(data)
