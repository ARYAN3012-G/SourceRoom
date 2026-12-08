"""Gemini free-tier limits: clear messages, a backup model, and admin visibility."""
import pytest

from src import llm

DAILY = Exception("429 RESOURCE_EXHAUSTED. Quota exceeded for metric generate_content_free_tier_requests, "
                  "quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier. 'retryDelay': '41s'")
MINUTE = Exception("429 RESOURCE_EXHAUSTED. quotaId: GenerateRequestsPerMinutePerProjectPerModel-FreeTier. "
                   "Please retry in 17.5s.")


@pytest.fixture(autouse=True)
def fresh_quota(monkeypatch):
    from dataclasses import replace
    monkeypatch.setattr(llm, 'settings', replace(llm.settings, provider='gemini', gemini_model='main-model',
                                                 gemini_fallback_model='backup-model'))
    monkeypatch.setattr(llm, 'RETRY_DELAYS', (0, 0))
    llm.QUOTA.update(day='', last_hit=0.0, last_kind='', last_model='')
    yield


def fake_provider(monkeypatch, failures):
    """failures: model -> exception raised for that model (others answer)."""
    calls = []

    def once(prompt, system, images, model=None):
        calls.append(model)
        if model in failures:
            raise failures[model]
        yield f'answer from {model}'
    monkeypatch.setattr(llm, '_stream_once', once)
    return calls


def test_quota_errors_are_classified_and_explained():
    assert llm.quota_kind(DAILY) == 'daily' and llm.quota_kind(MINUTE) == 'minute'
    assert llm.quota_kind(Exception('503 UNAVAILABLE')) == ''
    assert llm.retry_seconds(MINUTE) == 18 and llm.retry_seconds(DAILY) == 41
    assert "Today's free AI limit is used up. It resets in about" in llm.safe_error(DAILY)
    assert llm.safe_error(MINUTE) == 'The AI is busy right now (free per-minute limit). Try again in 18 seconds.'
    assert 'quotaId' not in llm.safe_error(DAILY)  # no raw provider text reaches users


def test_daily_quota_switches_to_the_backup_model_and_stays_there(monkeypatch):
    calls = fake_provider(monkeypatch, {'main-model': DAILY})
    assert llm.complete('hi') == 'answer from backup-model'
    assert calls == ['main-model', 'backup-model']  # no pointless retries of a daily quota
    assert llm.complete('again') == 'answer from backup-model' and calls[2:] == ['backup-model']
    status = llm.quota_status()
    assert status['state'] == 'fallback' and status['fallback_calls_today'] == 2
    assert status['last_quota_kind'] == 'daily' and status['resets_in_seconds'] > 0


def test_both_models_out_of_quota_gives_a_clear_message(monkeypatch):
    fake_provider(monkeypatch, {'main-model': DAILY, 'backup-model': DAILY})
    with pytest.raises(Exception) as error:
        llm.complete('hi')
    assert llm.safe_error(error.value).startswith("Today's free AI limit is used up")
    assert llm.quota_status()['state'] == 'exhausted'


def test_per_minute_limit_retries_then_uses_the_backup(monkeypatch):
    calls = fake_provider(monkeypatch, {'main-model': MINUTE})
    assert llm.complete('hi') == 'answer from backup-model'
    assert calls == ['main-model'] * 3 + ['backup-model']
    assert llm.quota_status()['state'] == 'busy'  # the main model is not marked as used up for the day
    calls.clear()
    fake_provider(monkeypatch, {})
    assert llm.complete('later') == 'answer from main-model'


def test_without_a_backup_model_the_error_is_raised(monkeypatch):
    from dataclasses import replace
    monkeypatch.setattr(llm, 'settings', replace(llm.settings, gemini_fallback_model=''))
    calls = fake_provider(monkeypatch, {'main-model': DAILY})
    with pytest.raises(Exception, match='RESOURCE_EXHAUSTED'):
        llm.complete('hi')
    assert calls == ['main-model'] and llm.quota_status()['state'] == 'exhausted'


def test_sourcerooms_own_daily_limit_says_when_it_resets(tmp_path):
    from src.storage import Store
    store = Store(tmp_path, url='')
    store.model_call(1)
    with pytest.raises(ValueError, match=r"daily AI limit \(1 requests\) is used up. It resets at 00:00 UTC, in about \d+ h \d+ min"):
        store.model_call(1)
