"""Zero-adware Windows ReadProcessMemory live Nidhogg.exe inspector and parity verification tools."""
from .mem_reader import NidhoggMemoryReader, LiveGameSnapshot, LivePlayerSnapshot, LiveWeaponSnapshot

__all__ = ["NidhoggMemoryReader", "LiveGameSnapshot", "LivePlayerSnapshot", "LiveWeaponSnapshot"]
