import time

from brains.expert import ExpertCaller
from memory import MemoryStore
from memory.decider import decide_and_write_memory_turns
from runtime.background import BackgroundScheduler, MemoryTurn


class FakeCoordinator:
    def __init__(self) -> None:
        self.user_interacting = False
        self.chat_active = False
        self.last_turn_end = 0.0


def _scheduler(coord=None) -> BackgroundScheduler:
    return BackgroundScheduler(idle_sec=5, batch_turns=3, max_delay_sec=60,
                               coordinator=coord, start_thread=False)


def test_background_work_waits_for_idle_and_never_runs_mid_turn():
    coord = FakeCoordinator()
    sched = _scheduler(coord)
    ran = []
    sched.submit("u", turn_id="t1", memory_turn=MemoryTurn("hi", "hey", "local"),
                 memory_runner=lambda turns: ran.append(len(turns)))
    t = time.time()
    coord.last_turn_end = t

    assert sched.run_ready(now=t + 1) == 0            # user may still reply
    coord.user_interacting = True
    assert sched.run_ready(now=t + 10) == 0           # mid-turn: never
    coord.user_interacting = False
    assert sched.run_ready(now=t + 10) == 1
    assert ran == [1]


def test_turns_are_batched_and_only_the_latest_summary_runs():
    sched = _scheduler(FakeCoordinator())
    batches, summaries = [], []
    for i in range(3):
        sched.submit("u", turn_id=f"t{i}", memory_turn=MemoryTurn(f"msg {i}", "ok", "local"),
                     memory_runner=batches.append, summary_job=lambda i=i: summaries.append(i))

    # A full batch runs at the next gap even before the idle timer.
    assert sched.run_ready(now=time.time()) == 1
    assert [t.user_text for t in batches[0]] == ["msg 0", "msg 1", "msg 2"]
    assert summaries == [2]


def test_old_work_runs_between_turns_even_in_a_busy_conversation():
    coord = FakeCoordinator()
    sched = _scheduler(coord)
    ran = []
    sched.submit("u", turn_id="t1", summary_job=lambda: ran.append(1))
    later = time.time() + 61
    coord.last_turn_end = later - 1                   # another turn just ended

    assert sched.run_ready(now=later) == 1
    assert ran == [1]


def test_flush_runs_everything_now():
    sched = _scheduler(FakeCoordinator())
    ran = []
    sched.submit("a", turn_id="1", summary_job=lambda: ran.append("a"))
    sched.submit("b", turn_id="2", summary_job=lambda: ran.append("b"))
    sched.flush(timeout=5)
    assert sorted(ran) == ["a", "b"]
    assert sched.pending_turns("a") == 0


class _QuotaError(Exception):
    status_code = 429


def test_expert_falls_back_to_local_and_stops_retrying_an_empty_account():
    calls = []

    def cloud(_prompt):
        calls.append("cloud")
        raise _QuotaError("You have no credits remaining")

    def local(_prompt):
        calls.append("local")
        return "42"

    expert = ExpertCaller(backend="auto", cloud_ask=cloud, cloud_label="gpt-x",
                          local_ask=local, local_label="qwen (thinking)")
    assert expert.ask("q") == ("42", "qwen (thinking)")
    assert expert.ask("q") == ("42", "qwen (thinking)")
    assert calls == ["cloud", "local", "local"]


def test_expert_local_only_and_hourly_cap():
    expert = ExpertCaller(backend="auto", cloud_ask=lambda p: "cloud", cloud_label="c",
                          local_ask=lambda p: "local", local_label="l", max_per_hour=2)
    assert expert.ask("q", local_only=True) == ("local", "l")
    assert expert.ask("q") == ("cloud", "c")
    assert not expert.available()


def test_memory_decider_sees_every_batched_turn(tmp_path):
    store = MemoryStore(str(tmp_path / "rin_memory.db"))
    seen = {}

    def decider(convo, _prompt):
        seen["convo"] = convo
        return ('{"should_write": true, "items": [{"type": "profile", "key": "dog_name", '
                '"value": "Ellie", "confidence": 0.9, "ttl_days": 3650, "evidence": "my dog is named Ellie"}]}')

    meta = decide_and_write_memory_turns(
        store=store, user_id="u1",
        turns=[("I just got a dog", "Aww!"), ("my dog is named Ellie", "Cute name!")],
        decider_call=decider, decider_source="local", allow_store_assistant_commitments=False,
    )

    assert "I just got a dog" in seen["convo"] and "my dog is named Ellie" in seen["convo"]
    assert meta["wrote"] == 1
    assert store.peek("u1", "profile", "dog_name")["status"] == "confirmed"
