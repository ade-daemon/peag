"""How peag-auto's router judges requests, beyond the scored cases in test_routing.py."""
import pytest

from task_intelligence import assess, level_for


def user(text):
    return {"role": "user", "content": text}


def assistant(text):
    return {"role": "assistant", "content": text}


# Everyday words that also name hard things must not make an everyday request look hard
@pytest.mark.parametrize("prompt, highest", [
    ("Write a second version of this paragraph", 3),
    ("Write a 10-line poem about autumn", 3),
    ("What is a compiler?", 3),
    ("What does PBFT stand for?", 3),
    ("What is a vulnerability?", 3),
    ("Explain income inequality to a teenager", 3),
    ("Who lives in the White House?", 2),
    ("How do I ask my boss for a raise?", 3),
    ("Give me tips on running a lean startup", 3),
    ("I got 3 messages from the bank, what should I do?", 3),
    ("Help me write a research paper outline on climate change", 4),
    ("Tell me about the fashion runway shows in Paris", 3),
    ("Can you wait a second?", 2),
    ("Name three famous handshakes in history", 2),
])
def test_everyday_requests_arent_sent_too_high(prompt, highest):
    level, why = assess(prompt)
    assert level <= highest, why


@pytest.mark.parametrize("prompt, lowest", [
    ("Design a chat service for 5 million users across three regions", 6),
    ("Our API gets 40,000 requests a second at peak. How should we cache it?", 6),
    ("Write a thread-safe connection pool in Java", 5),
    ("Implement a tokenizer and parser for JSON in C", 5),
    ("Write a function that merges overlapping intervals, and tests for it", 4),
    ("Traceback (most recent call last): ValueError: invalid literal for int() with base 10: 'abc'", 4),
    ("Write the complete implementation of a distributed key-value store in Go, with a full test suite", 7),
])
def test_hard_requests_arent_sent_too_low(prompt, lowest):
    level, why = assess(prompt)
    assert level >= lowest, why


def test_small_talk_and_tiny_jobs_go_to_the_smallest_model():
    for prompt in ["hi", "thanks a lot!", "ok", "Say hi", "What's 7 + 5?", "Make this uppercase: done"]:
        assert assess(prompt)[0] == 1, prompt


def test_the_text_a_request_works_on_doesnt_count_as_what_it_asks():
    # "write an essay" here is the text to classify, not the request
    assert assess('Is this sentence a question? "Could you write an essay about the war for tomorrow"')[0] <= 2
    assert assess('Extract the email address from: "Email me at a@b.co"')[0] == 2


def test_a_longer_text_to_work_on_needs_a_bigger_model():
    article = " ".join(["The council met on Tuesday to discuss the new library budget."] * 15)
    assert assess(f"Summarise this:\n{article}")[0] >= 4


@pytest.mark.parametrize("asked, lowest", [(300, 3), (600, 4), (1500, 5), (4000, 7)])
def test_the_length_asked_for_counts(asked, lowest):
    assert assess(f"Write a {asked}-word article about tea")[0] >= lowest


# ── Conversations ─────────────────────────────────────────────────────────────

HARD_QUESTION = "Design a globally distributed database with strong consistency"


def test_thanks_after_a_hard_answer_needs_only_the_smallest_model():
    assert level_for([user(HARD_QUESTION), assistant("Use a consensus group per shard..."), user("thanks!")]) == 1


def test_a_short_follow_up_is_as_hard_as_what_it_follows():
    assert level_for([user(HARD_QUESTION), assistant("Use a consensus group per shard..."),
                      user("what happens when a region goes down?")]) == 6


def test_asking_whether_the_answer_is_right_is_as_hard_as_the_question():
    assert level_for([user(HARD_QUESTION), assistant("Use a consensus group per shard..."),
                      user("are you sure?")]) == 6


def test_a_shorter_version_doesnt_need_the_model_that_wrote_the_long_one():
    assert level_for([user(HARD_QUESTION), assistant("Use a consensus group per shard..."),
                      user("summarise that in two sentences")]) <= 3


def test_saying_yes_to_an_offer_is_as_hard_as_what_was_offered():
    conversation = [user("My Go service leaks memory under load, and pprof shows goroutines piling up"),
                    assistant("It looks like goroutines block on a channel nobody reads. Shall I show a fix?")]
    assert level_for(conversation + [user("yes please")]) >= 4
    assert level_for([user("Hi"), assistant("Hello! How can I help?"), user("ok")]) == 1


def test_changing_code_in_the_conversation_needs_a_model_that_can_read_it():
    conversation = [user("Write a SQL query for each customer's total spend"),
                    assistant("SELECT customer_id, SUM(total) FROM orders GROUP BY customer_id;"),
                    user("only for this year")]
    assert level_for(conversation) >= 4


def test_a_new_question_in_a_conversation_is_judged_on_its_own():
    assert level_for([user("Hi!"), assistant("Hello!"), user("Prove that there are infinitely many primes")]) >= 5
    long_question = "Now, separately: " + "what is the capital of Peru and also " * 4 + "of Chile?"
    assert level_for([user(HARD_QUESTION), assistant("..."), user(long_question)]) < 6


def test_content_given_in_parts_is_read():
    message = {"role": "user", "content": [{"type": "text", "text": "Write a thread-safe queue in Rust"},
                                           {"type": "image_url", "image_url": {"url": "data:..."}}]}
    assert level_for([message]) >= 5


def test_agents_get_at_least_a_model_that_follows_instructions():
    assert level_for([user("hi")], is_agent=True) == 2
    assert level_for([user(HARD_QUESTION)], is_agent=True) == 6


def test_a_request_without_a_question_goes_low():
    assert level_for([]) == 2
    assert level_for([{"role": "system", "content": "You are helpful."}]) == 2
    assert level_for([user("")]) == 1
