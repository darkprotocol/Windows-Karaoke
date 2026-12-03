"""Verarbeitungsschritte pro Song.

Die Modell-Schritte liegen hinter den schlanken Schnittstellen in
`interfaces.py`. Die echten Implementierungen (Demucs, faster-whisper, llama.cpp)
importieren ihre schweren Pakete erst beim Aufruf, damit dieses Paket auch
ohne sie importierbar bleibt (Tests, andere Systeme).
"""
