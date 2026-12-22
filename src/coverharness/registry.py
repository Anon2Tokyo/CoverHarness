#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/registry.py - 七大可插拔组件注册表与 entry_points 自动发现
"""

from __future__ import annotations

import importlib.metadata
import logging
from typing import Callable, Dict, Generic, List, Optional, Type, TypeVar

T = TypeVar("T")

logger = logging.getLogger(__name__)


class PluginRegistry(Generic[T]):
    """支持 @registry.register('name') 动态注册、按名解析与 entry_points 自动发现的注册表。"""

    def __init__(self, category: str) -> None:
        self.category = category
        self._items: Dict[str, Type[T]] = {}

    def has(self, name: str) -> bool:
        return name.strip().lower() in self._items

    def unregister(self, name: str) -> Optional[Type[T]]:
        key = name.strip().lower()
        return self._items.pop(key, None)

    def register_class(self, name: str, cls: Type[T], overwrite: bool = False) -> Type[T]:
        key = name.strip().lower()
        if not key:
            raise ValueError(f"[{self.category}] 插件名不能为空")
        if key in self._items and self._items[key] is not cls and not overwrite:
            raise ValueError(
                f"[{self.category}] 插件 '{key}' 已注册为 {self._items[key].__name__}，禁止重复覆盖"
            )
        setattr(cls, "plugin_name", key)
        self._items[key] = cls
        return cls

    def register(self, name: str, overwrite: bool = False) -> Callable[[Type[T]], Type[T]]:
        key = name.strip().lower()
        if not key:
            raise ValueError(f"[{self.category}] 插件名不能为空")

        def decorator(cls: Type[T]) -> Type[T]:
            return self.register_class(key, cls, overwrite=overwrite)

        return decorator

    def get(self, name: str) -> Type[T]:
        key = name.strip().lower()
        if key not in self._items:
            available = ", ".join(sorted(self._items.keys())) or "(无)"
            raise KeyError(
                f"[{self.category}] 未找到插件 '{name}'。当前已注册插件: {available}"
            )
        return self._items[key]

    def create(self, name: str, *args, **kwargs) -> T:
        cls = self.get(name)
        return cls(*args, **kwargs)

    def names(self) -> List[str]:
        return sorted(self._items.keys())

    def describe_all(self) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for k in sorted(self._items.keys()):
            cls = self._items[k]
            doc = (getattr(cls, "description", None) or (cls.__doc__ or "")).strip().splitlines()
            out[k] = doc[0].strip() if doc else ""
        return out

    def load_entry_points(self, group: Optional[str] = None) -> List[str]:
        """从 importlib.metadata.entry_points 自动发现并幂等注册外部插件。"""
        target_group = group or f"coverharness.{self.category}"
        try:
            eps = importlib.metadata.entry_points(group=target_group)
        except Exception as exc:
            logger.warning("[%s] 读取 entry_points (group=%s) 失败: %s", self.category, target_group, exc)
            return []

        loaded: List[str] = []
        for ep in eps:
            ep_name = str(getattr(ep, "name", "")).strip()
            ep_key = ep_name.lower()
            before_keys = set(self._items.keys())
            try:
                obj = ep.load()
                new_keys = sorted(set(self._items.keys()) - before_keys)
                if new_keys:
                    for key in new_keys:
                        if key not in loaded:
                            loaded.append(key)

                if isinstance(obj, type):
                    if ep_key not in self._items:
                        self.register_class(ep_key, obj)
                        if ep_key not in loaded:
                            loaded.append(ep_key)
                    elif self._items[ep_key] is not obj:
                        # 交由 register_class 按默认 overwrite=False 报告冲突警告
                        self.register_class(ep_key, obj)
            except Exception as exc:
                logger.warning(
                    "[%s] 加载 entry_point '%s' (group=%s) 失败: %s",
                    self.category,
                    ep_name or "?",
                    target_group,
                    exc,
                )
        return loaded


RUNTIME_BACKENDS: PluginRegistry = PluginRegistry("runtime_backends")
SEPARATORS: PluginRegistry = PluginRegistry("separators")
ANALYZERS: PluginRegistry = PluginRegistry("analyzers")
CONVERTERS: PluginRegistry = PluginRegistry("converters")
DSP_NODES: PluginRegistry = PluginRegistry("dsp_nodes")
AUDITORS: PluginRegistry = PluginRegistry("auditors")
JUDGES: PluginRegistry = PluginRegistry("judges")

ALL_REGISTRIES: Dict[str, PluginRegistry] = {
    "runtime_backends": RUNTIME_BACKENDS,
    "separators": SEPARATORS,
    "analyzers": ANALYZERS,
    "converters": CONVERTERS,
    "dsp_nodes": DSP_NODES,
    "auditors": AUDITORS,
    "judges": JUDGES,
}


def discover_all_entry_points() -> Dict[str, List[str]]:
    """遍历全部 7 大插件注册表并触发 entry_points 发现。"""
    return {category: registry.load_entry_points() for category, registry in ALL_REGISTRIES.items()}
