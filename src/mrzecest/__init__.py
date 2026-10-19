import logging

# This ensures that library usage never falls back on Python's default
# "no handlers found" behavior when a calling application/script hasn't
# configured logging itself. Applications should call
# mrzecest.logging_config.configure_logging(...) to attach real handlers.
logging.getLogger(__name__).addHandler(logging.NullHandler())

try:
    from mrzecest._version import version as __version__
except ImportError:  # pragma: no cover
    __version__ = "unknown"
