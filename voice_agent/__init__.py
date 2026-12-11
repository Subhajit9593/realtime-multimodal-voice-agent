"""Real-time multimodal voice agent: webcam + microphone in, streamed speech out.

Pipeline: VAD -> streaming ASR -> VLM -> streaming TTS, wired together through an
asyncio event bus (see :mod:`voice_agent.core.bus`).
"""

__version__ = "0.1.0"
