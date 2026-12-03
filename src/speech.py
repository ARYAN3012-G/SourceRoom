import threading
from functools import lru_cache

LOCK = threading.Lock()


@lru_cache(maxsize=1)
def model():
    from faster_whisper import WhisperModel
    return WhisperModel('base', device='cpu', compute_type='int8')


def transcribe_audio(file, language='auto'):
    with LOCK:
        segments, info = model().transcribe(file, language=None if language == 'auto' else language,
                                            vad_filter=True, beam_size=1)
        if info.duration > 120:
            raise ValueError('Audio limit: two minutes.')
        return {'text': ' '.join(s.text.strip() for s in segments), 'language': info.language}
