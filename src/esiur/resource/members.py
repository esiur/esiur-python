"""Declaring what a resource class exports (the Python counterpart of esiur-ts ``@Export``).

::

    class Greeter(Resource):
        visits = Property(t.i32, default=0)           # a notifying property
        label = Property(t.string, default="hello")
        ping = Event(t.string)                        # a subscribable event
        tick = Event(t.string, auto_delivered=True)   # pushed to every attached peer

        @function(t.string, [t.string])
        def greet(self, name):                        # an exported function (sync or async)
            self.visits += 1
            self.ping.emit(f"greeted {name}")
            return f"Hi {name}"

Members are indexed in definition order (base classes first), which is what peers address them
by, so reorder or remove them only together with their clients. The declared types describe the
members to peers; values are written as they are, the way esiur-ts writes them.
"""

from __future__ import annotations

import ast
import inspect
import logging
import types
import typing
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Generic, TypeVar, cast, overload

from esiur.data import TensorDeclarationError, Tru, t
from esiur.data.quantized import validate_quantized_value
from esiur.data.tensor import describe_tensor_mismatch

if TYPE_CHECKING:
    from .resource import Resource

logger = logging.getLogger("esiur.resource")

_T = TypeVar("_T")

_NOT_GIVEN: Any = object()


class Property(Generic[_T]):
    """A property that tells its resource's :class:`~esiur.resource.Instance` when it changes,
    so attached peers are notified. Assign to it like any attribute.

    ``region_writable=True`` lets a client change a part of a tensor property by sending that
    part (``EpResource.set_region``). A region write goes around the setter, so it is off unless
    the property says so. The marker is local to the node and not part of the type definition:
    a client finds out by the refusal. A resource that wants a say defines
    ``on_region_writing(self, name, region, sender)``, which runs before the elements are
    written; an exception it raises refuses the write with its message."""

    def __init__(
        self,
        type: Tru | None = None,
        *,
        default: _T = _NOT_GIVEN,
        default_factory: Callable[[], _T] | None = None,
        read_only: bool = False,
        historical: bool = False,
        description: str | None = None,
        name: str | None = None,
        region_writable: bool = False,
    ) -> None:
        if historical:
            raise NotImplementedError("Historical members are not supported yet.")
        if default is not _NOT_GIVEN and default_factory is not None:
            raise ValueError("Give a default or a default_factory, not both.")
        self.type = type if type is not None else t.dynamic
        self.read_only = read_only
        #: Whether a client may write a part of this (tensor) property.
        self.region_writable = region_writable
        self.description = description
        self.name = name or ""
        self._default = default
        self._default_factory = default_factory
        self.attribute = ""

    def __set_name__(self, owner: type, name: str) -> None:
        self.attribute = name
        self.name = self.name or name
        if self.region_writable and self.read_only:
            raise TypeError(
                f"Property `{owner.__name__}.{name}` is read-only and cannot be region writable."
            )

    def initial(self) -> _T:
        if self._default_factory is not None:
            return self._default_factory()
        return None if self._default is _NOT_GIVEN else self._default  # type: ignore[return-value]

    @overload
    def __get__(self, obj: None, owner: type) -> Property[_T]: ...
    @overload
    def __get__(self, obj: object, owner: type) -> _T: ...
    def __get__(self, obj: object | None, owner: type) -> Property[_T] | _T:
        if obj is None:
            return self
        values = obj.__dict__
        if self.attribute not in values:
            values[self.attribute] = self.initial()
        return values[self.attribute]  # type: ignore[no-any-return]

    def __set__(self, obj: object, value: _T) -> None:
        mismatch = describe_tensor_mismatch(self.type, value)
        if mismatch is not None:
            raise TensorDeclarationError(f"Property `{self.name}` {mismatch}")
        # A QuantizedTensor is checked by its own rules, whatever the declaration, before it is
        # stored (docs/tensor-quantized.md, "Validation").
        validate_quantized_value(value)
        obj.__dict__[self.attribute] = value
        instance = getattr(obj, "instance", None)
        if instance is not None:
            instance.modified(self, value)


class EventSource:
    """The object an :class:`Event` attribute evaluates to on a resource."""

    def __init__(self, resource: Resource, event: Event) -> None:
        self._resource = resource
        self._event = event
        self._listeners: list[Callable[[Any], Any]] = []

    def listen(self, listener: Callable[[Any], Any]) -> None:
        """Call ``listener(value)`` whenever the event is raised in this process."""
        self._listeners.append(listener)

    def unlisten(self, listener: Callable[[Any], Any]) -> None:
        if listener in self._listeners:
            self._listeners.remove(listener)

    def emit(self, value: Any = None) -> None:
        """Raise the event: local listeners run, then attached peers that want it are told."""
        mismatch = describe_tensor_mismatch(self._event.type, value)
        if mismatch is not None:
            raise TensorDeclarationError(f"Event `{self._event.name}` {mismatch}")
        validate_quantized_value(value)
        for listener in list(self._listeners):
            try:
                result = listener(value)
                if inspect.isawaitable(result):
                    _ensure_future(result)
            except Exception:
                logger.exception("A listener of %s.%s failed", type(self._resource).__name__,
                                 self._event.name)
        instance = self._resource.instance
        if instance is not None:
            instance.event_occurred(self._event, value)


def _ensure_future(awaitable: Any) -> None:
    import asyncio

    asyncio.ensure_future(awaitable)


class Event:
    """An exported event. Raise it with ``self.<name>.emit(value)``."""

    def __init__(
        self,
        type: Tru | None = None,
        *,
        auto_delivered: bool = False,
        historical: bool = False,
        description: str | None = None,
        argument_name: str | None = None,
        name: str | None = None,
    ) -> None:
        if historical:
            raise NotImplementedError("Historical members are not supported yet.")
        self.type = type if type is not None else t.void
        self.auto_delivered = auto_delivered
        self.description = description
        self.argument_name = argument_name
        self.name = name or ""
        self.attribute = ""

    def __set_name__(self, owner: type, name: str) -> None:
        self.attribute = name
        self.name = self.name or name

    @overload
    def __get__(self, obj: None, owner: type) -> Event: ...
    @overload
    def __get__(self, obj: object, owner: type) -> EventSource: ...
    def __get__(self, obj: object | None, owner: type) -> Event | EventSource:
        if obj is None:
            return self
        source = obj.__dict__.get(self.attribute)
        if not isinstance(source, EventSource):
            source = obj.__dict__[self.attribute] = EventSource(cast("Resource", obj), self)
        return source


class Function:
    """An exported function: what ``@function`` turns a method into. Calling it on a resource
    object still just calls the method."""

    def __init__(
        self,
        implementation: Callable[..., Any],
        returns: Tru | None,
        args: list[Tru] | None,
        *,
        static: bool,
        read_only: bool,
        idempotent: bool,
        description: str | None,
        name: str | None,
        maximum_bytes: Mapping[str, int] | None = None,
    ) -> None:
        self.implementation = implementation
        self.returns = returns if returns is not None else t.dynamic
        self.static = static
        self.read_only = read_only
        self.idempotent = idempotent
        self.description = description
        self.name = name or implementation.__name__
        self.attribute = implementation.__name__

        parameters = list(inspect.signature(implementation).parameters.values())
        if not static:
            if not parameters:
                raise TypeError(f"'{self.name}' must take 'self' (or be exported static=True).")
            parameters = parameters[1:]
        if any(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD, p.KEYWORD_ONLY) for p in parameters):
            raise TypeError(f"'{self.name}': exported functions take positional parameters only.")
        self.parameters = parameters
        self.argument_types: list[Tru]
        if args is None:
            self.argument_types = [t.dynamic] * len(parameters)
        elif len(args) != len(parameters):
            raise TypeError(
                f"'{self.name}' declares {len(args)} argument types but takes "
                f"{len(parameters)} parameters."
            )
        else:
            self.argument_types = list(args)
        #: Per parameter, whether it takes a leased tensor as its ``TensorLease`` handle instead
        #: of the loaded tensor (docs/tensor-arguments.md, "Node", step 6): a parameter annotated
        #: ``TensorLease``. Its declared type (``t.tensor(...)``) is what the head is checked
        #: against. Local to the node: the type definition still says ``Tensor``.
        self.lease_parameters: tuple[bool, ...] = _lease_parameters(implementation, parameters)
        #: Per parameter name, the most bytes a leased tensor of it may hold; a larger head is
        #: refused before any read (docs/tensor-arguments.md, "Node", step 3). Local to the node.
        self.maximum_bytes: dict[str, int] = dict(maximum_bytes or {})
        names = {parameter.name for parameter in parameters}
        for key, bound in self.maximum_bytes.items():
            if key not in names:
                raise TypeError(f"'{self.name}' has no parameter '{key}' to bound.")
            if isinstance(bound, bool) or not isinstance(bound, int) or bound < 0:
                raise TypeError(f"'{self.name}': the bound of '{key}' is a number of bytes.")

    def __set_name__(self, owner: type, name: str) -> None:
        self.attribute = name

    @overload
    def __get__(self, obj: None, owner: type) -> Function: ...
    @overload
    def __get__(self, obj: object, owner: type) -> Callable[..., Any]: ...
    def __get__(self, obj: object | None, owner: type) -> Function | Callable[..., Any]:
        if obj is None:
            return self
        if self.static:
            return self.implementation
        return types.MethodType(self.implementation, obj)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover - class-level use
        return self.implementation(*args, **kwargs)


@overload
def function(returns: Callable[..., Any], /) -> Function: ...
@overload
def function(
    returns: Tru | None = None,
    args: list[Tru] | None = None,
    *,
    static: bool = False,
    read_only: bool = False,
    idempotent: bool = False,
    description: str | None = None,
    name: str | None = None,
    maximum_bytes: Mapping[str, int] | None = None,
) -> Callable[[Callable[..., Any]], Function]: ...
def function(
    returns: Any = None,
    args: list[Tru] | None = None,
    *,
    static: bool = False,
    read_only: bool = False,
    idempotent: bool = False,
    description: str | None = None,
    name: str | None = None,
    maximum_bytes: Mapping[str, int] | None = None,
) -> Any:
    """Export a method (sync or ``async``). Used bare, or with the return type and the argument
    types: ``@function(t.string, [t.string])``. ``static=True`` exports a function that belongs to
    the type, not to a resource (it takes no ``self``).

    A tensor argument above the limits arrives leased (docs/tensor-arguments.md). A parameter
    annotated :class:`~esiur.net.TensorLease` receives the handle, and reads what it wants of it
    while the call runs; every other parameter receives the loaded tensor. ``maximum_bytes``
    bounds, by parameter name, the bytes a leased tensor of that parameter may hold."""
    if callable(returns) and not isinstance(returns, Tru):
        return Function(
            returns, None, None, static=False, read_only=False, idempotent=False,
            description=None, name=None,
        )

    def decorate(implementation: Callable[..., Any]) -> Function:
        return Function(
            implementation, returns, args, static=static, read_only=read_only,
            idempotent=idempotent, description=description, name=name,
            maximum_bytes=maximum_bytes,
        )

    return decorate


def _lease_parameters(
    implementation: Callable[..., Any], parameters: list[inspect.Parameter]
) -> tuple[bool, ...]:
    """Per parameter, whether it is annotated ``TensorLease``. Postponed annotations are
    resolved when they can be; one that names something the module does not define at run time
    (``TensorLease`` imported under ``TYPE_CHECKING``) is read as text."""
    try:
        hints = typing.get_type_hints(implementation, include_extras=True)
    except (NameError, AttributeError, TypeError, SyntaxError):  # read as text instead
        hints = {}
    return tuple(
        _is_lease_annotation(hints.get(parameter.name, parameter.annotation))
        for parameter in parameters
    )


def _is_lease_annotation(annotation: Any) -> bool:
    """Whether a parameter is annotated ``TensorLease``: the class itself, or a union that holds
    it (``TensorLease | None``, ``Optional[TensorLease]``, ``Union[TensorLease, None]``), or
    either inside ``Annotated[..., ...]``; as objects or, with postponed annotations, as text
    (``typing.Optional[...]`` and the like included)."""
    if annotation is inspect.Parameter.empty or annotation is None:
        return False
    if isinstance(annotation, str):
        return _is_lease_text(annotation)
    if isinstance(annotation, typing.ForwardRef):
        return _is_lease_text(annotation.__forward_arg__)
    if isinstance(annotation, type):
        return annotation.__name__ == "TensorLease" and annotation.__module__.startswith("esiur.")
    origin = typing.get_origin(annotation)
    arguments = typing.get_args(annotation)
    if origin is typing.Annotated:
        return bool(arguments) and _is_lease_annotation(arguments[0])
    if origin is typing.Union or origin is types.UnionType:
        return any(_is_lease_annotation(argument) for argument in arguments)
    return False


def _is_lease_text(text: str) -> bool:
    try:
        expression = ast.parse(text.strip(), mode="eval").body
    except SyntaxError:
        return False
    return _is_lease_expression(expression)


def _is_lease_expression(node: ast.expr) -> bool:
    if isinstance(node, ast.Name):
        return node.id == "TensorLease"
    if isinstance(node, ast.Attribute):
        return node.attr == "TensorLease"
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return _is_lease_text(node.value)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _is_lease_expression(node.left) or _is_lease_expression(node.right)
    if isinstance(node, ast.Subscript):
        wrapper = node.value
        name = (
            wrapper.id
            if isinstance(wrapper, ast.Name)
            else wrapper.attr
            if isinstance(wrapper, ast.Attribute)
            else None
        )
        arguments = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        if name == "Annotated":
            return bool(arguments) and _is_lease_expression(arguments[0])
        if name in ("Optional", "Union"):
            return any(_is_lease_expression(argument) for argument in arguments)
    return False
