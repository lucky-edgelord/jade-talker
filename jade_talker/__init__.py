"""jade-talker: real-time audio-driven talking head of one person (FeatherTalk-based, int8 LiteRT /
PyTorch GPU). See SPEC.md."""

from .talker import Session, Talker

__all__ = ["Talker", "Session"]
__version__ = "0.1.0"
