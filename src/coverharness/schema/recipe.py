#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/schema/recipe.py - Pydantic v2 声明式 Recipe 数据契约与向后兼容校验接口
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class RecipeValidationError(ValueError):
    """Recipe 缺少必填字段或参数非法时抛出。"""


class SpanOverride(BaseModel):
    model_config = ConfigDict(extra="allow")

    start_sec: float
    end_sec: float
    engine: Optional[str] = None
    pitch: Optional[int] = None
    params: Dict[str, Any] = Field(default_factory=dict)
    nodes: Dict[str, Any] = Field(default_factory=dict)
    crossfade_ms: float = 120.0
    pad_sec: float = 0.5

    @model_validator(mode="after")
    def _validate_interval(self) -> "SpanOverride":
        if self.start_sec < 0.0:
            raise ValueError(f"start_sec 必须 >= 0，实测 {self.start_sec}")
        if self.end_sec <= self.start_sec:
            raise ValueError(f"end_sec ({self.end_sec}) 必须 > start_sec ({self.start_sec})")
        return self


class ConvertConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    engine: str
    pitch: int
    inst_pitch: int = 0
    dereverb_blend: float = 0.85
    pre_gate_enabled: bool = False
    convert_harmony: bool = False
    params: Dict[str, Any] = Field(default_factory=dict)
    section_overrides: Dict[str, Any] = Field(default_factory=dict)
    span_overrides: List[SpanOverride] = Field(default_factory=list)
    phrase_overrides: Dict[str, Dict[str, Any]] = Field(default_factory=dict)


class MixConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    vocal_chain: List[Dict[str, Any]]
    balance: Dict[str, Any]
    master: Dict[str, Any]
    use_pure_instrumental: bool = False
    harmony: Dict[str, Any] = Field(default_factory=dict)
    section_overrides: Dict[str, Any] = Field(default_factory=dict)
    span_overrides: List[SpanOverride] = Field(default_factory=list)
    phrase_overrides: Dict[str, Dict[str, Any]] = Field(default_factory=dict)


class AuditConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    vocal_auditors: List[str]
    mix_auditors: List[str]


class RecipeV2(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: str = "4.0"
    character: str
    song_title: str = ""
    rationale: str = ""
    convert: Optional[ConvertConfig] = None
    mix: Optional[MixConfig] = None
    audit: Optional[AuditConfig] = None


def load_recipe(recipe_path: Path) -> Dict[str, Any]:
    path = Path(recipe_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Recipe 文件不存在: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise RecipeValidationError("Recipe 根节点必须为 JSON 对象")
    return data


def save_recipe(recipe: Dict[str, Any] | RecipeV2, recipe_path: Path) -> Path:
    path = Path(recipe_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = recipe.model_dump(mode="json") if isinstance(recipe, RecipeV2) else recipe
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _validate_phrase_overrides(raw: Any, section_name: str) -> None:
    if raw is None:
        return
    if not isinstance(raw, dict):
        raise RecipeValidationError(f"Recipe.{section_name}.phrase_overrides 必须为字典")
    for phrase_id, ov in raw.items():
        if not isinstance(ov, dict):
            raise RecipeValidationError(f"Recipe.{section_name}.phrase_overrides['{phrase_id}'] 必须为字典")


def validate_convert_recipe(recipe: Dict[str, Any] | RecipeV2) -> None:
    data = recipe.model_dump() if isinstance(recipe, RecipeV2) else recipe
    if not isinstance(data, dict):
        raise RecipeValidationError("Recipe 根节点必须为 JSON 对象")
    if not data.get("character"):
        raise RecipeValidationError("Recipe 缺少必填字段: character")
    convert = data.get("convert")
    if not isinstance(convert, dict):
        raise RecipeValidationError("Recipe 缺少必填对象: convert")
    if not convert.get("engine"):
        raise RecipeValidationError("Recipe.convert 缺少必填字段: engine (例如 rvc_v2 或 seed_vc)")
    if "pitch" not in convert or isinstance(convert["pitch"], bool) or not isinstance(convert["pitch"], int):
        raise RecipeValidationError("Recipe.convert 缺少整数必填字段: pitch")
    if "params" not in convert or not isinstance(convert["params"], dict):
        raise RecipeValidationError("Recipe.convert 缺少必填参数字典: params（禁止隐式黑盒默认）")
    span_ov = convert.get("span_overrides")
    if span_ov is not None:
        if not isinstance(span_ov, list):
            raise RecipeValidationError("Recipe.convert.span_overrides 必须为区间字典列表")
        for idx, sp in enumerate(span_ov):
            if not isinstance(sp, dict) or "start_sec" not in sp or "end_sec" not in sp:
                raise RecipeValidationError(f"Recipe.convert.span_overrides[{idx}] 缺少 start_sec / end_sec")
            try:
                SpanOverride.model_validate(sp)
            except ValidationError as exc:
                raise RecipeValidationError(f"Recipe.convert.span_overrides[{idx}] 时间区间非法: {exc}") from exc
    _validate_phrase_overrides(convert.get("phrase_overrides"), "convert")
    try:
        ConvertConfig.model_validate(convert)
    except ValidationError as exc:
        raise RecipeValidationError(f"Recipe.convert 校验失败: {exc}") from exc


def validate_mix_recipe(recipe: Dict[str, Any] | RecipeV2) -> None:
    data = recipe.model_dump() if isinstance(recipe, RecipeV2) else recipe
    if not isinstance(data, dict):
        raise RecipeValidationError("Recipe 根节点必须为 JSON 对象")
    mix = data.get("mix")
    if not isinstance(mix, dict):
        raise RecipeValidationError("Recipe 缺少必填对象: mix")
    vocal_chain = mix.get("vocal_chain")
    if not isinstance(vocal_chain, list) or not vocal_chain:
        raise RecipeValidationError("Recipe.mix.vocal_chain 必须为非空 DSP 节点列表")
    for idx, node in enumerate(vocal_chain):
        if not isinstance(node, dict) or not node.get("node"):
            raise RecipeValidationError(f"Recipe.mix.vocal_chain[{idx}] 缺少 'node' 插件名")
    for req_key in ("balance", "master"):
        if not isinstance(mix.get(req_key), dict):
            raise RecipeValidationError(f"Recipe.mix 缺少必填配置对象: {req_key}")
    mix_spans = mix.get("span_overrides")
    if mix_spans is not None:
        if not isinstance(mix_spans, list):
            raise RecipeValidationError("Recipe.mix.span_overrides 必须为区间字典列表")
        for idx, sp in enumerate(mix_spans):
            if not isinstance(sp, dict) or "start_sec" not in sp or "end_sec" not in sp or not isinstance(sp.get("nodes"), dict):
                raise RecipeValidationError(f"Recipe.mix.span_overrides[{idx}] 必须包含 start_sec / end_sec / nodes")
            try:
                SpanOverride.model_validate(sp)
            except ValidationError as exc:
                raise RecipeValidationError(f"Recipe.mix.span_overrides[{idx}] 时间区间非法: {exc}") from exc
    _validate_phrase_overrides(mix.get("phrase_overrides"), "mix")
    try:
        MixConfig.model_validate(mix)
    except ValidationError as exc:
        raise RecipeValidationError(f"Recipe.mix 校验失败: {exc}") from exc


def build_recipe_template(character: str, engine: str = "rvc_v2") -> Dict[str, Any]:
    """生成一份完整的 Recipe 结构模板，供 AI Agent 根据 song_profile.json 填充具体数值。"""
    if engine == "seed_vc":
        convert_params: Dict[str, Any] = {
            "ref_key": "default",
            "auto_ref_routing": False,
            "use_scientific_bridge": True,
            "style_blend_alpha": 0.45,
            "f0_smooth_cutoff_hz": 10.0,
            "f0_glitch_semitones": 1.5,
            "overlap_frame_len": 32,
            "crossfade_sec": 0.14,
            "max_ref_sec": 10.0,
            "diffusion_steps": 40,
            "cfg_rate": 0.65,
            "rms_mix_rate": 0.20,
            "gate_open_threshold": 0.012,
            "gate_close_threshold": 0.006,
            "gate_pre_hold_ms": 35.0,
            "gate_post_hold_ms": 110.0,
            "gate_fade_ms": 30.0,
            "vad_threshold": 0.008,
        }
    elif engine == "hybrid_router":
        convert_params = {
            "default_engine": "rvc_v2",
            "default_params": {
                "index_rate": 0.50,
                "protect": 0.42,
                "volume_envelope": 0.20,
                "f0_method": "rmvpe",
            },
            "section_engines": {
                "sparse": {
                    "engine": "seed_vc",
                    "params": {
                        "ref_key": "soft",
                        "diffusion_steps": 40,
                        "cfg_rate": 0.55,
                        "rms_mix_rate": 0.20,
                    },
                },
                "dense": {
                    "engine": "rvc_v2",
                    "params": {
                        "index_rate": 0.50,
                        "protect": 0.42,
                        "volume_envelope": 0.20,
                        "f0_method": "rmvpe",
                    },
                },
            },
        }
    else:
        convert_params = {
            "index_rate": 0.50,
            "protect": 0.42,
            "volume_envelope": 0.20,
            "f0_method": "rmvpe",
            "formant_shifting": False,
            "formant_qfrency": 1.0,
            "formant_timbre": 1.0,
        }

    return {
        "schema_version": "4.0",
        "character": character,
        "song_title": "",
        "rationale": "由 AI Agent 根据 song_profile.json 与角色声学档案定制",
        "convert": {
            "engine": engine,
            "pitch": 0,
            "inst_pitch": 0,
            "dereverb_blend": 0.85,
            "pre_gate_enabled": False,
            "convert_harmony": False,
            "params": convert_params,
            "section_overrides": {},
            "span_overrides": [],
            "phrase_overrides": {},
        },
        "mix": {
            "use_pure_instrumental": False,
            "vocal_chain": [
                {
                    "node": "source_soft_gate",
                    "enabled": True,
                    "params": {
                        "open_threshold": 0.008,
                        "close_threshold": 0.004,
                        "pre_hold_ms": 40.0,
                        "post_hold_ms": 150.0,
                        "fade_ms": 35.0,
                    },
                },
                {
                    "node": "vocal_rider",
                    "enabled": True,
                    "params": {
                        "target_rms_db": -18.5,
                        "max_boost_db": 2.0,
                        "max_cut_db": -3.5,
                        "active_threshold": 0.015,
                    },
                },
                {
                    "node": "tube_warmth",
                    "enabled": True,
                    "params": {
                        "drive": 1.6,
                        "bias": 0.07,
                        "mix": 0.18,
                        "lp_hz": 7800.0,
                    },
                },
                {
                    "node": "unvoiced_consonant_clarity",
                    "enabled": False,
                    "params": {
                        "clarity_low_hz": 3200.0,
                        "clarity_high_hz": 8800.0,
                        "max_boost_db": 3.5,
                        "reinject_mix": 0.16,
                    },
                },
                {
                    "node": "dynamic_resonance_tamer",
                    "enabled": True,
                    "params": {
                        "low_hz": 2000.0,
                        "high_hz": 6200.0,
                        "threshold_db": 4.5,
                        "depth": 0.55,
                        "max_reduction_db": -3.5,
                        "attack_ms": 8.0,
                        "release_ms": 65.0,
                    },
                },
                {
                    "node": "dynamic_deesser",
                    "enabled": True,
                    "params": {
                        "center_hz": "auto",
                        "bandwidth_hz": 2800.0,
                        "threshold_mode": "hybrid",
                        "threshold_db": -22.0,
                        "relative_threshold_db": -11.5,
                        "noise_floor_db": -52.0,
                        "ratio": 3.0,
                        "max_reduction_db": -4.5,
                        "attack_ms": 2.5,
                        "release_ms": 45.0,
                    },
                },
                {
                    "node": "vocal_eq_dynamics",
                    "enabled": True,
                    "params": {
                        "highpass_hz": 85.0,
                        "warm_hz": 240.0,
                        "warm_q": 1.1,
                        "warm_db": 0.0,
                        "presence_hz": 3600.0,
                        "presence_q": 1.3,
                        "presence_db": 0.0,
                        "air_hz": 10000.0,
                        "air_db": 0.0,
                        "deesser_intensity": 0.0,
                        "comp_mode": "soft",
                        "comp1_threshold_db": -16.0,
                        "comp1_ratio": 2.5,
                        "comp1_makeup_db": 0.5,
                        "comp2_threshold_db": -22.0,
                        "comp2_ratio": 1.6,
                        "comp2_makeup_db": 0.5,
                        "output_gain_db": 0.0,
                    },
                },
                {
                    "node": "parallel_vocal_crush",
                    "enabled": False,
                    "params": {
                        "hp_hz": 180.0,
                        "lp_hz": 1600.0,
                        "threshold_db": -24.0,
                        "ratio": 6.0,
                        "attack_ms": 4.0,
                        "release_ms": 85.0,
                        "drive": 1.25,
                        "bias": 0.05,
                        "oversample": 2,
                        "makeup_db": 6.0,
                        "mix": 0.12,
                    },
                },
                {
                    "node": "vocal_stereo_doubler",
                    "enabled": False,
                    "params": {
                        "wet_level": 0.16,
                        "delay_left_ms": 13.5,
                        "delay_right_ms": 21.5,
                        "mod_rate_hz": 0.38,
                        "mod_depth_ms": 1.1,
                        "hp_hz": 280.0,
                        "lp_hz": 4800.0,
                        "mid_keep": 0.10,
                        "duck_enabled": True,
                        "duck_depth_db": 2.5,
                    },
                },
                {
                    "node": "stereo_delay_send",
                    "enabled": False,
                    "params": {
                        "delay_ms": "auto_bpm_1_8",
                        "feedback": 0.18,
                        "wet_level": 0.06,
                        "hp_hz": 300.0,
                        "lp_hz": 3800.0,
                        "duck_enabled": True,
                        "duck_depth_db": 2.8,
                    },
                },
                {
                    "node": "studio_reverb_send",
                    "enabled": True,
                    "params": {
                        "engine": "convolution",
                        "ir_preset": "vocal_plate",
                        "room_size": 0.60,
                        "damping": 0.65,
                        "width": 0.88,
                        "wet_level": 0.18,
                        "pre_delay_ms": "auto_bpm_1_32",
                        "hp_hz": 220.0,
                        "lp_hz": 5200.0,
                        "wet_mid_cut_db": 2.0,
                        "duck_enabled": True,
                        "duck_depth_db": 2.5,
                        "duck_release_ms": 220.0,
                    },
                },
            ],
            "section_overrides": {},
            "span_overrides": [],
            "phrase_overrides": {},
            "harmony": {
                "source": "auto",
                "gain_db": -8.0,
                "hp_hz": 160.0,
                "lp_hz": 10000.0,
                "mid_scale": 0.85,
                "side_scale": 1.25,
                "pitch_shift_with_inst": True,
            },
            "balance": {
                "vocal_gain_db": 0.5,
                "inst_gain_db": -0.5,
                "harmony_gain_db": -8.0,
                "preserve_drums": False,
                "inst_pitch_backend": "pedalboard",
                "sidechain_enabled": True,
                "sidechain_mode": "multiband_ms",
                "num_bands": 28,
                "lo_hz": 280.0,
                "hi_hz": 7500.0,
                "max_duck_db": 2.6,
                "side_duck_db": 1.4,
                "side_lo_hz": 1800.0,
                "side_hi_hz": 7500.0,
                "sidechain_threshold": 0.04,
                "sidechain_ratio": 1.8,
                "sidechain_attack_ms": 18.0,
                "sidechain_release_ms": 200.0,
                "vi_match_enabled": False,
                "vi_brightness_offset_db": 0.0,
                "vi_max_adj_db": 3.5,
            },
            "master": {
                "mode": "linear_true_peak",
                "target_lufs": -14.0,
                "target_tp": -1.0,
                "target_lra": 14.0,
                "glue_comp_enabled": True,
                "glue_ratio": 1.6,
                "export_flac": True,
                "output_suffix": "",
            },
        },
        "audit": {
            "vocal_auditors": [
                "vocal_artifact_auditor",
                "vocal_roughness_auditor",
                "pitch_f0_auditor",
                "speaker_similarity_auditor",
            ],
            "mix_auditors": [
                "mix_reference_auditor",
                "post_dsp_speaker_similarity_auditor",
            ],
        },
    }
