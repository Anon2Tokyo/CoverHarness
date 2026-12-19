#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/registry.py - 通用可插拔组件注册表
"""

from typing import Callable, Dict, Generic, List, Type, TypeVar

T = TypeVar("T")


class PluginRegistry(Generic[T]):
    """支持通过 @registry.register('name') 动态注册与按名解析的插件注册表。"""

    def __init__(self, category: str) -> None:
        self.category = category
        self._items: Dict[str, Type[T]] = {}

    def register(self, name: str) -> Callable[[Type[T]], Type[T]]:
        key = name.strip().lower()
        if not key:
            raise ValueError(f"[{self.category}] 插件名不能为空")

        def decorator(cls: Type[T]) -> Type[T]:
            if key in self._items and self._items[key] is not cls:
                raise ValueError(
                    f"[{self.category}] 插件 '{key}' 已注册为 {self._items[key].__name__}，禁止重复覆盖"
                )
            setattr(cls, "plugin_name", key)
            self._items[key] = cls
            return cls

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


SEPARATORS: PluginRegistry = PluginRegistry("separators")
ANALYZERS: PluginRegistry = PluginRegistry("analyzers")
CONVERTERS: PluginRegistry = PluginRegistry("converters")
DSP_NODES: PluginRegistry = PluginRegistry("dsp_nodes")
AUDITORS: PluginRegistry = PluginRegistry("auditors")
