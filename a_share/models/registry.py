"""Model and strategy registry for the QuantDesk model lab.

New models are added here (or via a plugin module that imports this registry)
and are automatically discovered by the CLI, runner and workbench UI.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

LABEL_5D = ["Ref($close, -6)/Ref($close, -1) - 1"]

RANK_FEATURES: list[dict[str, Any]] = [
    {"class": "CSRankNorm", "kwargs": {"fields_group": "feature"}},
]
RANK_LABEL: list[dict[str, Any]] = [
    {"class": "DropnaLabel"},
    {"class": "CSRankNorm", "kwargs": {"fields_group": "feature"}},
    {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}},
]
TS_FEATURES: list[dict[str, Any]] = [
    {
        "class": "FilterCol",
        "kwargs": {
            "fields_group": "feature",
            "col_list": [
                "RESI5", "WVMA5", "RSQR5", "KLEN", "RSQR10", "CORD5", "CORR10",
                "ROC60", "RESI10", "VSTD5", "RSQR60", "CORR60", "WVMA60", "STD5",
                "RSQR20", "CORD60", "CORD10", "CORR20", "KLOW", "ROC20",
            ],
        },
    },
    {"class": "RobustZScoreNorm", "kwargs": {"fields_group": "feature", "clip_outlier": True}},
    {"class": "Fillna", "kwargs": {"fields_group": "feature"}},
]
TS_LABEL: list[dict[str, Any]] = [
    {"class": "DropnaLabel"},
    {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}},
]


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    family: str
    description: str
    dataset: str = "DatasetH"
    handler: str = "Alpha158"
    step_len: int | None = None
    model: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    preferences: list[str] = field(default_factory=list)
    gpu: bool = False

    def ui_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "name": self.name, "family": self.family,
            "description": self.description, "dataset": self.dataset,
            "handler": self.handler, "step_len": self.step_len,
            "params": self.params, "references": self.preferences, "gpu": self.gpu,
        }


_LGBM_KWARGS: dict[str, Any] = {
    "loss": "mse", "learning_rate": 0.05, "num_leaves": 31, "max_depth": 8,
    "min_data_in_leaf": 100, "lambda_l1": 10.0, "lambda_l2": 100.0,
    "feature_fraction": 0.8, "bagging_fraction": 0.8,
    "num_boost_round": 500, "early_stopping_rounds": 100, "verbose_eval": 100,
    "num_threads": 8,
}
_XGB_KWARGS: dict[str, Any] = {
    "eval_metric": "rmse", "eta": 0.05, "max_depth": 8, "min_child_weight": 20,
    "subsample": 0.85, "colsample_bytree": 0.85, "tree_method": "hist",
    "device": "cuda", "nthread": 8,
}
_CAT_KWARGS: dict[str, Any] = {
    "depth": 8, "learning_rate": 0.05, "l2_leaf_reg": 5.0,
    "devices": "0", "thread_count": 8, "allow_writing_files": False,
}

MODEL_SPECS: dict[str, ModelSpec] = {
    "lgbm_alpha158": ModelSpec(
        id="lgbm_alpha158", name="LightGBM · Alpha158", family="梯度提升树",
        description="当前生产基线。5 日标签 + 截面 rank 归一化，CPU 训练稳定。",
        model={"class": "LGBModel", "module_path": "qlib.contrib.model.gbdt", "kwargs": _LGBM_KWARGS},
        params={"learning_rate": 0.05, "num_leaves": 31, "max_depth": 8, "num_boost_round": 500},
        preferences=["https://github.com/microsoft/qlib"],
    ),
    "xgb_alpha158": ModelSpec(
        id="xgb_alpha158", name="XGBoost · Alpha158", family="梯度提升树",
        description="经典强基线，使用 GPU hist 加速；与 LightGBM 形成异构误差分散。",
        model={"class": "XGBModel", "module_path": "qlib.contrib.model.xgboost", "kwargs": _XGB_KWARGS},
        params={"eta": 0.05, "max_depth": 8, "subsample": 0.85, "colsample_bytree": 0.85},
        preferences=["https://github.com/dmlc/xgboost"],
        gpu=True,
    ),
    "catboost_alpha158": ModelSpec(
        id="catboost_alpha158", name="CatBoost · Alpha158", family="梯度提升树",
        description="对称树 + 有序提升，自动使用本机 NVIDIA GPU。",
        model={"class": "CatBoostModel", "module_path": "qlib.contrib.model.catboost_model", "kwargs": _CAT_KWARGS},
        params={"depth": 8, "learning_rate": 0.05, "l2_leaf_reg": 5.0},
        preferences=["https://github.com/catboost/catboost"],
        gpu=True,
    ),
    "linear_alpha158": ModelSpec(
        id="linear_alpha158", name="Ridge 线性因子", family="线性模型",
        description="低方差基准，用于判断非线性模型是否真的带来增量。",
        model={"class": "LinearModel", "module_path": "qlib.contrib.model.linear",
               "kwargs": {"estimator": "ridge", "alpha": 10.0, "fit_intercept": False}},
        params={"alpha": 10.0},
        preferences=["https://github.com/microsoft/qlib"],
    ),
    "gru_alpha158_ts": ModelSpec(
        id="gru_alpha158_ts", name="GRU · 20 日序列", family="循环神经网络",
        description="基于 20 个交易日 Alpha158 子集的时序编码，GPU 训练。",
        dataset="TSDatasetH", handler="Alpha158", step_len=20,
        model={"class": "GRU", "module_path": "qlib.contrib.model.pytorch_gru_ts",
               "kwargs": {"d_feat": 20, "hidden_size": 64, "num_layers": 2, "dropout": 0.1,
                          "n_epochs": 80, "lr": 0.001, "batch_size": 2048, "early_stop": 10,
                          "metric": "loss", "loss": "mse", "n_jobs": 0, "GPU": 0, "seed": 42}},
        params={"hidden_size": 64, "num_layers": 2, "n_epochs": 80, "lr": 0.001, "batch_size": 2048},
        preferences=["https://arxiv.org/abs/1412.3555"],
        gpu=True,
    ),
    "transformer_alpha158_ts": ModelSpec(
        id="transformer_alpha158_ts", name="Transformer · 20 日序列", family="时序 Transformer",
        description="经典自注意力时序编码器，作为前沿模型的对照。",
        dataset="TSDatasetH", handler="Alpha158", step_len=20,
        model={"class": "TransformerModel", "module_path": "qlib.contrib.model.pytorch_transformer_ts",
               "kwargs": {"d_feat": 20, "d_model": 64, "nhead": 2, "num_layers": 2, "dropout": 0.1,
                          "n_epochs": 80, "lr": 0.001, "batch_size": 2048, "early_stop": 10,
                          "metric": "loss", "loss": "mse", "n_jobs": 0, "GPU": 0, "seed": 42}},
        params={"d_model": 64, "nhead": 2, "num_layers": 2, "n_epochs": 80, "lr": 0.001, "batch_size": 2048},
        preferences=["https://arxiv.org/abs/1706.03762"],
        gpu=True,
    ),
    "mgt_dee": ModelSpec(
        id="mgt_dee", name="MGT-DEE · 市场引导异构集成", family="前沿架构",
        description="市场状态门控 + 时间注意力 + 线性/MLP/Transformer 异构专家，按验证损失学习误差权重。",
        dataset="TSDatasetH", handler="Alpha158", step_len=20,
        model={"class": "MGTDEEModel", "module_path": "a_share.models.mgt_dee",
               "kwargs": {"d_feat": 20, "step_len": 20, "hidden_size": 64, "nhead": 4,
                          "num_layers": 2, "dropout": 0.1, "n_epochs": 80, "lr": 0.001,
                          "batch_size": 2048, "early_stop": 10, "long_bias": 0.5,
                          "n_jobs": 0, "GPU": 0, "seed": 42}},
        params={"hidden_size": 64, "nhead": 4, "num_layers": 2, "dropout": 0.1,
                "n_epochs": 80, "lr": 0.001, "batch_size": 2048, "long_bias": 0.5},
        preferences=[
            "MASTER, AAAI 2024: https://arxiv.org/abs/2312.15235",
            "DEE, ICAIF 2026: https://arxiv.org/abs/2611.12389",
            "iTransformer: https://arxiv.org/abs/2310.06625",
            "R&D-Agent(Q), NeurIPS 2025: https://arxiv.org/abs/2505.15155",
        ],
        gpu=True,
    ),
}

STRATEGIES: dict[str, dict[str, Any]] = {
    "topk50_drop5": {"name": "Top50 / Drop5", "topk": 50, "n_drop": 5, "time_per_step": "day"},
    "topk30_drop3": {"name": "Top30 / Drop3", "topk": 30, "n_drop": 3, "time_per_step": "day"},
    "topk100_drop10": {"name": "Top100 / Drop10", "topk": 100, "n_drop": 10, "time_per_step": "day"},
    "weekly_topk50": {"name": "周频 Top50 / Drop5", "topk": 50, "n_drop": 5, "time_per_step": "week"},
}


def get_spec(model_id: str) -> ModelSpec:
    if model_id not in MODEL_SPECS:
        raise ValueError(f"未知模型: {model_id}；可选: {', '.join(MODEL_SPECS)}")
    return MODEL_SPECS[model_id]


def list_models() -> list[dict[str, Any]]:
    return [s.ui_dict() for s in MODEL_SPECS.values()]


def list_strategies() -> list[dict[str, Any]]:
    return [{"id": k, **v} for k, v in STRATEGIES.items()]


def handler_kwargs(spec: ModelSpec) -> dict[str, Any]:
    if spec.dataset == "TSDatasetH":
        return {
            "infer_processors": TS_FEATURES,
            "learn_processors": TS_LABEL,
            "label": LABEL_5D,
        }
    return {
        "infer_processors": RANK_FEATURES,
        "learn_processors": RANK_LABEL,
        "label": LABEL_5D,
    }
