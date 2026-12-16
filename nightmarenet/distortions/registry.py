"""Distortion plugin registry.

Allows registration of custom distortion engines for extensibility.
Built-in engines: dream, nightmare.

Supports:
- Entry point discovery for third-party packages
- Decorator-based registration for single-file plugins
- File-based custom engine loading

Usage:
    from nightmarenet.distortions.registry import DistortionRegistry

    registry = DistortionRegistry()
    registry.register("custom_dream", my_distortion_fn)
    result = registry.apply("custom_dream", text, strength=0.5)
"""

import importlib.metadata
import inspect
import logging
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

try:
    from typing import TypeAlias
except ImportError:
    from typing_extensions import TypeAlias

try:
    import torch
except ImportError:
    torch = None

from nightmarenet.distortions.base import BaseDistortion

DistortionFn = Callable[[str, float, Optional[int]], str]

if TYPE_CHECKING:
    import torch as _torch

    VisionDistortionFn = Callable[[_torch.Tensor, float, Optional[int]], _torch.Tensor]
    VisionApplyReturn: TypeAlias = _torch.Tensor
else:
    VisionDistortionFn = Callable[..., Any]
    VisionApplyReturn: TypeAlias = Any

logger = logging.getLogger(__name__)


class DistortionRegistry:
    """Plugin registry for distortion engines.

    Engines are identified by name and stored with optional metadata. Built-ins,
    valid installed entry-point plugins, and explicitly registered custom
    engines are available through the same interface. :attr:`engine_names`
    returns registered keys in alphabetical order. Listing methods iterate in
    that key order, then merge metadata after the generated ``name`` field, so
    metadata can override the displayed name without changing the ordering.

    Registered callables should accept ``(text, strength, seed)`` and return a
    string. :meth:`apply` can also forward extra keyword arguments supported by
    the callable.
    """

    def __init__(self) -> None:
        self._engines: Dict[str, DistortionFn] = {}
        self._metadata: Dict[str, Dict[str, Any]] = {}
        self._register_builtins()
        self._discover_plugins()

    def _register_builtins(self) -> None:
        from nightmarenet.distortions import dream as dream_mod
        from nightmarenet.distortions import homoglyph as homoglyph_mod
        from nightmarenet.distortions import nightmare as nightmare_mod
        from nightmarenet.distortions.multilingual.typo_engine import keyboard_typo

        self.register(
            "dream",
            dream_mod.distort,
            metadata={
                "phase": "dream",
                "description": "Mild stochastic augmentation",
                "source": "builtin",
            },
        )
        self.register(
            "nightmare",
            nightmare_mod.distort,
            metadata={
                "phase": "nightmare",
                "description": "Adversarial perturbation",
                "source": "builtin",
            },
        )
        self.register(
            "homoglyph",
            homoglyph_mod.distort,
            metadata={
                "phase": "nightmare",
                "description": "Homoglyph and keyboard typo substitution",
                "source": "builtin",
            },
        )
        self.register(
            "keyboard_typo",
            keyboard_typo,
            metadata={
                "phase": "dream",
                "description": "Layout-aware multilingual keyboard typos",
                "source": "builtin",
            },
        )

    def _discover_plugins(self) -> None:
        """Discover and load third-party distortion plugins via entry points."""
        try:
            eps = importlib.metadata.entry_points(group="nightmarenet.distortions")
        except TypeError:
            # Python < 3.10 compatibility
            try:
                all_eps = importlib.metadata.entry_points()
                eps = all_eps.get("nightmarenet.distortions", [])  # type: ignore[attr-defined, assignment]
            except Exception:
                eps = []  # type: ignore[assignment]

        for ep in eps:
            try:
                cls = ep.load()
                instance = cls()
                if isinstance(instance, BaseDistortion) and instance.validate():
                    self.register(
                        instance.name,
                        instance.distort,
                        metadata={
                            "phase": instance.phase,
                            "description": instance.description,
                            "source": "plugin",
                            "package": ep.dist.name
                            if hasattr(ep, "dist") and ep.dist
                            else "unknown",
                        },
                    )
                    logger.info(f"Loaded distortion plugin '{ep.name}' from {ep.value}")
            except Exception as e:
                logger.warning(f"Failed to load distortion plugin '{ep.name}': {e}")

    def register(
        self,
        name: str,
        fn: DistortionFn,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Register or replace a named text distortion engine.

        Args:
            name: Name used to look up the engine. Registering an existing name
                replaces its callable and metadata.
            fn: Callable with the expected ``(text, strength, seed) -> str``
                interface.
            metadata: Optional descriptive fields stored with the engine.
                Missing or empty metadata is stored as an empty mapping.

        Returns:
            None.

        Raises:
            TypeError: If ``fn`` is not callable.
        """
        if not callable(fn):
            raise TypeError(f"Distortion function must be callable, got {type(fn)}")
        self._engines[name] = fn
        self._metadata[name] = metadata or {}

    def unregister(self, name: str) -> None:
        """Remove a text engine and its metadata if it is registered.

        Args:
            name: Engine name to remove.

        Returns:
            None. Missing names are ignored.
        """
        self._engines.pop(name, None)
        self._metadata.pop(name, None)

    def apply(
        self,
        name: str,
        text: str,
        strength: float = 0.3,
        seed: Optional[int] = None,
        **kwargs: Any,
    ) -> str:
        """Apply a named distortion to text.

        Extra keyword arguments (such as ``language`` or ``keyboard_layout``)
        are filtered to parameters present in the registered callable's
        signature before forwarding. The callable itself determines whether the
        supplied text, strength, seed, and accepted extra values are valid.

        Args:
            name: Registered engine name.
            text: Input text passed as the first positional argument.
            strength: Distortion intensity, passed as the second positional
                argument. Defaults to ``0.3``.
            seed: Optional random seed, passed as the third positional
                argument. Defaults to ``None``.
            **kwargs: Optional engine-specific keyword arguments. Only keys
                named in the callable signature are forwarded.

        Returns:
            The string returned by the registered engine.

        Raises:
            KeyError: If ``name`` is not registered. The message lists the
                available engine names.
            ValueError: If keyword arguments are supplied but the callable's
                signature cannot be inspected.
            TypeError: If invocation fails due to incompatible arguments.
                Exceptions raised by the engine propagate to the caller.
        """
        if name not in self._engines:
            available = ", ".join(sorted(self._engines.keys()))
            raise KeyError(f"Unknown distortion '{name}'. Available: {available}")
        fn = self._engines[name]
        if kwargs:
            sig = inspect.signature(fn)
            supported = set(sig.parameters.keys())
            filtered = {k: v for k, v in kwargs.items() if k in supported}
            return fn(text, strength, seed, **filtered)
        return fn(text, strength, seed)

    def list_engines(self) -> List[Dict[str, Any]]:
        """Return registered text engines with metadata.

        Returns:
            A list of mappings sorted by registered engine key. Each mapping
            contains the generated ``name`` and engine metadata; metadata is
            merged afterward and may override the displayed ``name`` value.
        """
        return [
            {"name": name, **self._metadata.get(name, {})} for name in sorted(self._engines.keys())
        ]

    def list_engines_by_source(self) -> Dict[str, List[Dict[str, Any]]]:
        """Return registered engines grouped by their metadata source.

        Returns:
            A mapping initialized with ``builtin``, ``plugin``, and ``custom``
            lists. Each list contains mappings in registered-key alphabetical
            order. The generated ``name`` is merged with metadata afterward, so
            metadata may override the displayed name. Engines with no source
            metadata are grouped under ``custom``; other source keys are added
            as needed.
        """
        result: Dict[str, List[Dict[str, Any]]] = {"builtin": [], "plugin": [], "custom": []}
        for name in sorted(self._engines.keys()):
            source = self._metadata.get(name, {}).get("source", "custom")
            result.setdefault(source, []).append({"name": name, **self._metadata.get(name, {})})
        return result

    def get_engine_metadata(self, name: str) -> Dict[str, Any]:
        """Return metadata for a text engine.

        Args:
            name: Engine name.

        Returns:
            Its metadata mapping, or an empty mapping if the name is unknown.
        """
        return self._metadata.get(name, {})

    def register_decorator(
        self,
        name: str,
        phase: str = "custom",
        description: str = "",
    ):
        """Decorator for registering distortion functions.

        Args:
            name: Name under which to register the decorated callable.
            phase: Phase label stored in the engine metadata. Defaults to
                ``"custom"``.
            description: Human-readable description stored in metadata.

        Returns:
            A decorator that registers and returns the original callable.

        Raises:
            TypeError: When the decorated value is not callable, as raised by
                :meth:`register`.

        Usage:
            @registry.register_decorator(
                'my_distortion', phase='nightmare', description='My custom distortion'
            )
            def my_distortion(text: str, strength: float, seed: int = None) -> str:
                return text
        """

        def decorator(fn: DistortionFn) -> DistortionFn:
            self.register(
                name,
                fn,
                metadata={
                    "phase": phase,
                    "description": description,
                    "source": "custom",
                },
            )
            return fn

        return decorator

    @property
    def engine_names(self) -> List[str]:
        """Return all registered text engine names in alphabetical order."""
        return sorted(self._engines.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._engines

    def __len__(self) -> int:
        return len(self._engines)


_default_registry: Optional[DistortionRegistry] = None


def get_registry() -> DistortionRegistry:
    """Get the global distortion registry (lazy singleton)."""
    global _default_registry
    if _default_registry is None:
        _default_registry = DistortionRegistry()
    return _default_registry


class VisionDistortionRegistry:
    """Plugin registry for vision distortion engines.

    Engines are identified by name and stored with optional metadata. Built-ins,
    valid installed vision entry-point plugins, and explicitly registered
    custom engines share this interface. :attr:`engine_names` returns
    registered keys in alphabetical order. Listing methods iterate in that
    key order, then merge metadata after the generated ``name`` field, so
    metadata can override the displayed name without changing the ordering.

    Registered callables should accept ``(image, strength, seed)`` and return a
    tensor. Unlike the text registry, vision :meth:`apply` does not accept
    engine-specific keyword arguments.
    """

    def __init__(self) -> None:
        self._engines: Dict[str, VisionDistortionFn] = {}
        self._metadata: Dict[str, Dict[str, Any]] = {}
        self._register_builtins()
        self._discover_plugins()

    def _register_builtins(self) -> None:
        from nightmarenet.distortions.vision.dream import (
            ColorJitter,
            GaussianBlur,
            GeometricTransform,
            JPEGCompression,
        )
        from nightmarenet.distortions.vision.gaussian_noise import GaussianNoise
        from nightmarenet.distortions.vision.nightmare import (
            FGSM,
            PGD,
            AdversarialPatch,
            PixelPerturbation,
        )

        noise_engine = GaussianNoise()
        self.register(
            noise_engine.name,
            noise_engine.distort,
            metadata={
                "phase": noise_engine.phase,
                "description": noise_engine.description,
                "source": "builtin",
            },
        )

        for engine in [
            ColorJitter(),
            GeometricTransform(),
            GaussianBlur(),
            JPEGCompression(),
            FGSM(),
            PGD(),
            AdversarialPatch(),
            PixelPerturbation(),
        ]:
            self.register(
                engine.name,
                engine.distort,
                metadata={
                    "phase": engine.phase,
                    "description": engine.description,
                    "source": "builtin",
                },
            )

    def _discover_plugins(self) -> None:
        """Discover and load third-party vision distortion plugins via entry points."""
        try:
            eps = importlib.metadata.entry_points(group="nightmarenet.distortions.vision")
        except TypeError:
            try:
                all_eps = importlib.metadata.entry_points()
                eps = all_eps.get("nightmarenet.distortions.vision", [])  # type: ignore[attr-defined, assignment]
            except Exception:
                eps = []  # type: ignore[assignment]

        from nightmarenet.distortions.vision.base import ImageDistortion

        for ep in eps:
            try:
                cls = ep.load()
                instance = cls()
                if isinstance(instance, ImageDistortion) and instance.validate():
                    self.register(
                        instance.name,
                        instance.distort,
                        metadata={
                            "phase": instance.phase,
                            "description": instance.description,
                            "source": "plugin",
                            "package": ep.dist.name
                            if hasattr(ep, "dist") and ep.dist
                            else "unknown",
                        },
                    )
                    logger.info("Loaded vision distortion plugin '%s' from %s", ep.name, ep.value)
            except Exception as e:
                logger.warning("Failed to load vision distortion plugin '%s': %s", ep.name, e)

    def register(
        self,
        name: str,
        fn: VisionDistortionFn,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Register or replace a named vision distortion engine.

        Args:
            name: Name used to look up the engine. Registering an existing name
                replaces its callable and metadata.
            fn: Callable with the expected ``(image, strength, seed) -> tensor``
                interface.
            metadata: Optional descriptive fields stored with the engine.
                Missing or empty metadata is stored as an empty mapping.

        Returns:
            None.

        Raises:
            TypeError: If ``fn`` is not callable.
        """
        if not callable(fn):
            raise TypeError(f"Distortion function must be callable, got {type(fn)}")
        self._engines[name] = fn
        self._metadata[name] = metadata or {}

    def unregister(self, name: str) -> None:
        """Remove a vision engine and its metadata if it is registered.

        Args:
            name: Engine name to remove.

        Returns:
            None. Missing names are ignored.
        """
        self._engines.pop(name, None)
        self._metadata.pop(name, None)

    def apply(
        self,
        name: str,
        image: torch.Tensor,
        strength: float = 0.3,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """Apply a named vision distortion to an image tensor.

        Args:
            name: Registered vision engine name.
            image: Input image tensor passed as the first positional argument.
            strength: Distortion intensity, passed as the second positional
                argument. Defaults to ``0.3``.
            seed: Optional random seed, passed as the third positional
                argument. Defaults to ``None``.

        Returns:
            The tensor returned by the registered engine.

        Raises:
            KeyError: If ``name`` is not registered. The message lists the
                available vision engine names.
            Exception: Any exception raised by the registered engine
                propagates to the caller.
        """
        if name not in self._engines:
            available = ", ".join(sorted(self._engines.keys()))
            raise KeyError(f"Unknown vision distortion '{name}'. Available: {available}")
        return self._engines[name](image, strength, seed)

    def list_engines(self) -> List[Dict[str, Any]]:
        """Return registered vision engines with metadata.

        Returns:
            A list of mappings sorted by registered engine key. Each mapping
            contains the generated ``name`` and engine metadata; metadata is
            merged afterward and may override the displayed ``name`` value.
        """
        return [
            {"name": name, **self._metadata.get(name, {})} for name in sorted(self._engines.keys())
        ]

    def list_engines_by_source(self) -> Dict[str, List[Dict[str, Any]]]:
        """Return registered engines grouped by their metadata source.

        Returns:
            A mapping initialized with ``builtin``, ``plugin``, and ``custom``
            lists. Each list contains mappings in registered-key alphabetical
            order. The generated ``name`` is merged with metadata afterward, so
            metadata may override the displayed name. Engines with no source
            metadata are grouped under ``custom``; other source keys are added
            as needed.
        """
        result: Dict[str, List[Dict[str, Any]]] = {"builtin": [], "plugin": [], "custom": []}
        for name in sorted(self._engines.keys()):
            source = self._metadata.get(name, {}).get("source", "custom")
            result.setdefault(source, []).append({"name": name, **self._metadata.get(name, {})})
        return result

    def get_engine_metadata(self, name: str) -> Dict[str, Any]:
        """Return metadata for a vision engine.

        Args:
            name: Engine name.

        Returns:
            Its metadata mapping, or an empty mapping if the name is unknown.
        """
        return self._metadata.get(name, {})

    def register_decorator(
        self,
        name: str,
        phase: str = "custom",
        description: str = "",
    ):
        """Decorator for registering vision distortion functions.

        Args:
            name: Name under which to register the decorated callable.
            phase: Phase label stored in engine metadata. Defaults to
                ``"custom"``.
            description: Human-readable description stored in metadata.

        Returns:
            A decorator that registers and returns the original callable.

        Raises:
            TypeError: When the decorated value is not callable, as raised by
                :meth:`register`.
        """

        def decorator(fn: VisionDistortionFn) -> VisionDistortionFn:
            self.register(
                name,
                fn,
                metadata={
                    "phase": phase,
                    "description": description,
                    "source": "custom",
                },
            )
            return fn

        return decorator

    @property
    def engine_names(self) -> List[str]:
        """Return all registered vision engine names in alphabetical order."""
        return sorted(self._engines.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._engines

    def __len__(self) -> int:
        return len(self._engines)


_default_vision_registry: Optional[VisionDistortionRegistry] = None


def get_vision_registry() -> VisionDistortionRegistry:
    """Get the global vision distortion registry (lazy singleton)."""
    global _default_vision_registry
    if _default_vision_registry is None:
        _default_vision_registry = VisionDistortionRegistry()
    return _default_vision_registry
