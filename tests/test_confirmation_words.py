"""A staged action (delete a file, forget a memory) runs only on a plain go-ahead."""
import pytest

from runtime.text_utils import is_affirmation, is_negation


@pytest.mark.parametrize("text", ["yes", "Yes.", "yeah go ahead", "ok", "Sure, do it", "yes please delete it", "confirm",
                                  "that is correct", "go ahead"])
def test_plain_go_aheads_confirm(text):
    assert is_affirmation(text)


@pytest.mark.parametrize("text", [
    "are you sure that is the right file?", "ok but what does it contain first", "is that correct?",
    "what is a sure way to do it", "okay so how does that work", "sure, wait, which file was it again",
    "yes, do not worry, go ahead", "do not confirm", "no", "",
    "ok I think that sounds about right and you can go ahead and do the whole thing now please",
])
def test_questions_hedges_and_refusals_never_confirm(text):
    assert not is_affirmation(text)


def test_refusal_is_still_recognised():
    assert is_negation("no thanks") and is_negation("never mind") and not is_negation("yes")
