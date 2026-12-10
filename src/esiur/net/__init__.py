"""The EP network protocol."""

from .configuration import ParserConfiguration
from .connection import EpConnection
from .endpoint import ESIUR_DEFAULT_PORT, normalize_endpoint
from .ep_resource import EpResource, PropertyModification, TensorState
from .hosting import HostedSession
from .invocation import InvocationContext, current_call
from .leases import ConnectionLeases, LeaseAdmission, LeaseCopies, TensorLease
from .packets import EpFeature
from .server import EpServer

__all__ = [
    "ESIUR_DEFAULT_PORT",
    "ConnectionLeases",
    "EpConnection",
    "EpFeature",
    "EpResource",
    "EpServer",
    "HostedSession",
    "InvocationContext",
    "LeaseAdmission",
    "LeaseCopies",
    "ParserConfiguration",
    "PropertyModification",
    "TensorLease",
    "TensorState",
    "current_call",
    "normalize_endpoint",
]
